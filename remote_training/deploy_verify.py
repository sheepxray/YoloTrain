#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""部署形态验证：独立进程启动 Collaboration（真实端口）、YoloTrain GPU 训练端（真实 HTTP 端口）、
以及通用远程训练节点服务（出站长轮询），验证新流程：
「管理端安全配对 → 训练端出站长连接注册 → 管理端直接下发任务（本地标注数据集 / 上传 ZIP）
 → 远程模拟训练 → 进度回传 → 管理端可见 → 断开吊销」。
运行：python remote_training/deploy_verify.py
"""
from __future__ import annotations

import base64
import http.cookiejar
import io
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _find_collab_root() -> Path:
    """定位 yolo_collab 目录：YoloTrain 仓库可能与它并排存放，也可用 YOLO_COLLAB_ROOT 指定。"""
    candidates = []
    env_root = os.environ.get("YOLO_COLLAB_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    candidates += [ROOT.parent / "yolo_collab", ROOT / "yolo_collab"]
    for cand in candidates:
        if (cand / "app.py").is_file():
            return cand
    raise FileNotFoundError("未找到 yolo_collab/app.py，请设置 YOLO_COLLAB_ROOT")


COLLAB_ROOT = _find_collab_root()
PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def jcall(opener, method, url, payload=None, headers=None, raw=None):
    hdrs = dict(headers or {})
    data = raw
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with opener.open(req, timeout=40) as resp:
            body = resp.read()
            return resp.status, (json.loads(body.decode("utf-8")) if body else {})
    except urllib.error.HTTPError as exc:
        body = exc.read()
        try:
            return exc.code, json.loads(body.decode("utf-8")) if body else {}
        except Exception:
            return exc.code, {"raw": body.decode("utf-8", "replace")}


def multipart(fields: dict, files: dict):
    boundary = "----yolo-deploy-" + secrets.token_hex(8)
    chunks = []
    for key, value in fields.items():
        chunks.append(
            (f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n').encode("utf-8")
        )
    for key, (filename, content, ctype) in files.items():
        chunks.append(
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"; filename="{filename}"\r\n'
                f"Content-Type: {ctype}\r\n\r\n"
            ).encode("utf-8") + content + b"\r\n"
        )
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def make_dataset_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("data.yaml", "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: object\n")
        for split, count in (("train", 2), ("val", 1)):
            for i in range(count):
                zf.writestr(f"images/{split}/{split}_{i}.png", PNG_1PX)
                zf.writestr(f"labels/{split}/{split}_{i}.txt", "0 0.5 0.5 0.2 0.2\n")
    return buf.getvalue()


def wait_http(url, timeout=40, what=""):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                return resp.status, resp.read().decode("utf-8", "replace")
        except Exception as exc:
            last = exc
            time.sleep(0.3)
    raise AssertionError("等待 %s 就绪超时: %s (%s)" % (url, what, last))


def check(cond, label):
    if not cond:
        raise AssertionError("FAILED: " + label)
    print("  [ok]", label)


def wait_admin_job(opener, base, job_id, timeout=90):
    seen, detail, last = [], None, None
    deadline = time.time() + timeout
    while time.time() < deadline:
        st, d = jcall(opener, "GET", base + "/api/admin/remote/jobs/" + job_id)
        if st == 200 and d.get("job"):
            detail = d
            sig = (d["job"]["status"], d["job"]["progress"], d["job"]["epoch"])
            if not seen or seen[-1] != sig:
                seen.append(sig)
            if d["job"]["status"] in ("done", "error", "cancelled", "lost"):
                return detail, seen
        last = (st, d)
        time.sleep(0.25)
    raise AssertionError(f"任务 {job_id} 超时未结束: seen={seen} last={last}")


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="yolo_remote_deploy_"))
    procs = []
    logs = []
    try:
        collab_port, yolo_port, worker_port = free_port(), free_port(), free_port()
        collab_dir = tmp / "collab_data"
        yolo_dir = tmp / "yolo_data"
        worker_dir = tmp / "worker_work"
        (yolo_dir / "uploads").mkdir(parents=True, exist_ok=True)
        (yolo_dir / "labels").mkdir(parents=True, exist_ok=True)
        for name in ("a.png", "b.png"):
            (yolo_dir / "uploads" / name).write_bytes(PNG_1PX)
            (yolo_dir / "labels" / (Path(name).stem + ".txt")).write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

        def log(name):
            fh = open(tmp / name, "wb")
            logs.append(fh)
            return fh

        # ---------- 1. 启动 Collaboration（独立进程、真实端口、Waitress 优先） ----------
        print("== 1. 启动 Collaboration 服务进程 ==")
        launcher = (
            "import sys\n"
            "sys.path.insert(0, %r)\n"
            "from app import create_app\n"
            "app = create_app()\n"
            "try:\n"
            "    from waitress import serve\n"
            "    print('[collab] waitress', flush=True)\n"
            "    serve(app, host='127.0.0.1', port=%d, threads=16)\n"
            "except Exception as e:\n"
            "    print('[collab] fallback', e, flush=True)\n"
            "    app.run(host='127.0.0.1', port=%d, threaded=True, debug=False, use_reloader=False)\n"
        ) % (str(COLLAB_ROOT), collab_port, collab_port)
        env = dict(os.environ, PYTHONIOENCODING="utf-8", YOLO_DATA_DIR=str(collab_dir))
        env.pop("YOLO_ANNOTATE_ONLY", None)
        collab_proc = subprocess.Popen([sys.executable, "-c", launcher], cwd=str(ROOT), env=env,
                                       stdout=log("collab.log"), stderr=subprocess.STDOUT)
        procs.append(collab_proc)
        base = f"http://127.0.0.1:{collab_port}"
        st, html = wait_http(base + "/", what="Collaboration")
        check(st == 200 and 'id="remoteTab"' in html and 'id="rmJobForm"' in html,
              "Collaboration 首页可访问并含“远程训练”独立页签与下发任务表单")
        _, js = wait_http(base + "/static/app.js", what="Collaboration app.js")
        check("api/admin/remote/overview" in js and "api/admin/remote/jobs" in js and "renderRemoteWorkerOptions" in js,
              "管理端前端脚本已加载远程训练接口与新节点筛选逻辑")
        _, css = wait_http(base + "/static/style.css", what="Collaboration style.css")
        check(len(css) > 1000 and "rm-job-grid" in css, "管理端样式资源可访问并含下发任务表单样式")

        # 管理员初始密码（隔离数据目录生成）
        pw_file = collab_dir / "ADMIN_INITIAL_PASSWORD.txt"
        deadline = time.time() + 10
        while not pw_file.exists() and time.time() < deadline:
            time.sleep(0.2)
        pw_text = pw_file.read_text(encoding="utf-8")
        admin_pw = next(line.split(":", 1)[1].strip() for line in pw_text.splitlines() if line.startswith("password:"))
        admin = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        st, body = jcall(admin, "POST", base + "/api/login", {"username": "admin", "password": admin_pw})
        check(st == 200 and body.get("csrf"), "管理员使用初始密码登录成功")
        admin_csrf = body["csrf"]

        # ---------- 2. 启动通用远程训练节点服务（出站长轮询注册） ----------
        print("== 2. 启动通用远程训练节点服务进程 ==")
        st, body = jcall(admin, "POST", base + "/api/admin/remote/pairings",
                         {"purpose": "worker", "label": "deploy-node", "ttl_minutes": 10},
                         headers={"X-CSRF-Token": admin_csrf})
        check(st == 201 and body.get("code"), "管理端生成节点配对码")
        worker_code = body["code"]
        worker_proc = subprocess.Popen(
            [sys.executable, "-m", "remote_training.server", "--server", base, "--pair-code", worker_code,
             "--name", "deploy-node", "--work-dir", str(worker_dir), "--port", str(worker_port),
             "--simulate", "--sim-seconds", "1"],
            cwd=str(ROOT), env=dict(os.environ, PYTHONIOENCODING="utf-8"),
            stdout=log("worker.log"), stderr=subprocess.STDOUT,
        )
        procs.append(worker_proc)
        # /healthz 在进程启动后即返回，注册是异步完成的：轮询直到 registered 为真（或超时）
        health = {}
        health_deadline = time.time() + 30
        while time.time() < health_deadline:
            try:
                _, health_raw = wait_http(f"http://127.0.0.1:{worker_port}/healthz", timeout=3, what="worker /healthz")
                health = json.loads(health_raw)
                if health.get("registered"):
                    break
            except Exception:
                pass
            if worker_proc.poll() is not None:
                break
            time.sleep(0.3)
        check(health.get("ok") and health.get("registered"), "节点服务注册成功（出站长轮询在线）")
        check(bool(health.get("worker_id")), "节点服务健康检查返回节点 ID")

        # ---------- 3. 启动 YoloTrain GPU 训练端进程并通过接口连接 ----------
        print("== 3. 启动 YoloTrain GPU 训练端进程并连接 ==")
        yenv = dict(os.environ, PYTHONIOENCODING="utf-8", YOLO_WEB_DATA=str(yolo_dir),
                    YOLO_WEB_HOST="127.0.0.1", YOLO_WEB_PORT=str(yolo_port),
                    YOLO_REMOTE_SIMULATE="1", YOLO_REMOTE_SIM_SECONDS="1")
        yenv.pop("YOLO_ANNOTATE_ONLY", None)
        yolo_proc = subprocess.Popen([sys.executable, str(ROOT / "app.py")], cwd=str(ROOT),
                                     env=yenv, stdout=log("yolo.log"), stderr=subprocess.STDOUT)
        procs.append(yolo_proc)
        ybase = f"http://127.0.0.1:{yolo_port}"
        st, yhtml = wait_http(ybase + "/", what="YoloTrain")
        check(st == 200 and 'id="remoteBtn"' in yhtml and 'id="remoteModal"' in yhtml, "YoloTrain 首页含“连接远程训练”按钮与配对弹窗")
        check("GPU 训练端" in yhtml and 'id="rmExportDatasetBtn"' in yhtml and 'id="rmSubmitBtn"' not in yhtml,
              "YoloTrain 远程训练弹窗为训练端形态（节点信息 + 导出数据集）")
        _, yjs = wait_http(ybase + "/static/app.js", what="YoloTrain app.js")
        check("/api/remote/connect" in yjs and "/api/remote/dataset.zip" in yjs and "/api/remote/train" not in yjs,
              "YoloTrain 前端脚本含连接与导出数据集逻辑，无旧远程下发表单逻辑")

        st, body = jcall(admin, "POST", base + "/api/admin/remote/pairings",
                         {"purpose": "worker", "label": "deploy-yolotrain", "ttl_minutes": 10},
                         headers={"X-CSRF-Token": admin_csrf})
        check(st == 201 and body.get("code"), "为 YoloTrain 训练端生成 worker 配对码")
        yolo_code = body["code"]
        op = urllib.request.build_opener()
        st, status = jcall(op, "POST", ybase + "/api/remote/connect",
                           {"server": base, "code": yolo_code, "name": "部署验证 YoloTrain GPU"})
        check(st == 200 and status.get("connected") is True and status.get("server_ok") is True
              and status.get("mode") == "worker" and status.get("thread_alive") is True,
              "YoloTrain 通过 HTTP 接口以训练节点身份连接成功（出站长连接）")
        check(str(status.get("worker_id", "")).startswith("wk_"), "YoloTrain 训练节点返回 worker_id")
        yolo_state = yolo_dir / "remote_worker" / "worker_state.json"
        check(yolo_state.exists() and "yrt_w_" in yolo_state.read_text(encoding="utf-8"),
              "YoloTrain 凭证保存在本机 data/remote_worker/worker_state.json")
        yolo_worker_id = status["worker_id"]

        st, ov = jcall(admin, "GET", base + "/api/admin/remote/overview")
        check(st == 200 and ov["stats"]["workers_online"] == 2 and ov["stats"]["stations_online"] == 0
              and ov.get("stations") == [], "管理端显示 2 在线训练节点 / 0 标注站（无伪标注站）")
        deploy_worker = next((w for w in ov["workers"] if w["name"] == "deploy-node"), None)
        yolo_worker = next((w for w in ov["workers"] if w["name"] == "部署验证 YoloTrain GPU"), None)
        check(deploy_worker is not None and yolo_worker is not None, "管理端节点列表可见两类训练节点")
        check(yolo_worker["capabilities"].get("local_dataset") is True
              and deploy_worker["capabilities"].get("local_dataset") is not True,
              "仅 YoloTrain 训练端注册 local_dataset 能力")

        # ---------- 4a. 本地标注数据集任务（派给 YoloTrain 训练端） → 进度回传 ----------
        print("== 4. 管理端下发任务并等待远程训练完成 ==")
        raw, ctype = multipart({
            "worker_id": yolo_worker_id,
            "params": json.dumps({"dataset_source": "local", "epochs": 2, "imgsz": 320, "batch": 2,
                                  "val_ratio": 0.5, "device": "cpu", "model": "yolo26n.pt"}),
        }, {})
        st, sub = jcall(admin, "POST", base + "/api/admin/remote/jobs", raw=raw,
                        headers={"X-CSRF-Token": admin_csrf, "Content-Type": ctype})
        check(st == 201 and sub.get("ok") and sub["job"]["id"].startswith("rt_"), "管理端下发本地标注数据集任务成功")
        job1 = sub["job"]["id"]
        detail, seen = wait_admin_job(admin, base, job1)
        j1 = detail["job"]
        check(j1["status"] == "done", "本地数据集任务完成（status=%s msg=%s）" % (j1["status"], j1.get("message")))
        check(j1["epoch"] == 2 and j1["epochs"] == 2 and j1["progress"] >= 100, "进度回传完整（epoch 2/2，100%）")
        check(any(s[0] in ("dispatched", "running") for s in seen) and any(s[0] == "running" for s in seen),
              "观测到派发与训练中状态: %s" % seen)
        check((j1.get("result") or {}).get("simulated") is True and bool(j1.get("metrics")), "模拟训练结果与指标已回传")
        check(j1.get("worker_name") == "部署验证 YoloTrain GPU", "任务记录执行节点为 YoloTrain 训练端")

        # ---------- 4b. 上传数据集 ZIP 任务（派给通用训练节点） ----------
        raw, ctype = multipart({
            "worker_id": deploy_worker["id"],
            "params": json.dumps({"dataset_source": "upload", "epochs": 1, "imgsz": 320, "batch": 4,
                                  "val_ratio": 0.2, "device": "cpu", "model": "yolo26n.pt"}),
        }, {"dataset": ("deploy_toy.zip", make_dataset_zip(), "application/zip")})
        st, sub2 = jcall(admin, "POST", base + "/api/admin/remote/jobs", raw=raw,
                         headers={"X-CSRF-Token": admin_csrf, "Content-Type": ctype})
        check(st == 201 and sub2.get("ok") and sub2["job"]["id"].startswith("rt_"), "管理端上传数据集 zip 并下发任务成功")
        job2 = sub2["job"]["id"]
        detail2, seen2 = wait_admin_job(admin, base, job2)
        j2 = detail2["job"]
        check(j2["status"] == "done" and j2["progress"] >= 100 and j2["epoch"] == 1,
              "上传数据集任务由通用训练节点完成（epoch 1/1，100%）")
        check((j2.get("result") or {}).get("simulated") is True and j2.get("worker_name") == "deploy-node",
              "上传模式结果/指标已回传并记录执行节点 deploy-node")

        # ---------- 5. 管理端总览 / YoloTrain 本机状态 ----------
        st, ov = jcall(admin, "GET", base + "/api/admin/remote/overview")
        check(st == 200 and ov["stats"]["jobs_done"] >= 2 and ov["stats"]["workers_online"] == 2
              and ov["stats"]["stations_online"] == 0, "管理端总览统计正确（2 在线节点 / 0 标注站 / jobs_done>=2）")
        check(any(j["id"] == job1 and j["status"] == "done" for j in ov["jobs"])
              and any(j["id"] == job2 and j["status"] == "done" for j in ov["jobs"]), "管理端任务列表可见两条已完成任务")
        st, ystatus = jcall(op, "GET", ybase + "/api/remote/status")
        check(st == 200 and ystatus.get("connected") is True
              and any(jb["id"] == job1 and jb.get("percent", 0) >= 100 for jb in ystatus.get("jobs", [])),
              "YoloTrain 本机状态可见已完成任务与 100% 进度")

        # ---------- 6. 断开连接 ----------
        st, disc = jcall(op, "POST", ybase + "/api/remote/disconnect", {})
        check(st == 200 and disc.get("revoked") is True
              and disc.get("status", {}).get("connected") is False, "YoloTrain 断开连接并吊销凭证")
        check(not yolo_state.exists(), "YoloTrain 本地 worker_state.json 已清除")
        st, _ = jcall(op, "POST", base + "/api/remote/worker/revoke", {}, headers={"Authorization": "Bearer x"})
        check(st in (401, 403), "伪造凭证吊销请求被拒")
        st, ov = jcall(admin, "GET", base + "/api/admin/remote/overview")
        check(st == 200 and ov["stats"]["workers_online"] == 1, "断开后管理端仅剩 1 个在线训练节点")
        print("\nDEPLOY VERIFY PASSED")
        return 0
    finally:
        for p in procs:
            if p.poll() is None:
                try:
                    p.terminate()
                    p.wait(timeout=5)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
        for fh in logs:
            try:
                fh.close()
            except Exception:
                pass
        if os.environ.get("DEPLOY_VERIFY_KEEP") != "1":
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print("kept:", tmp)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssertionError as exc:
        print(str(exc))
        sys.exit(1)
