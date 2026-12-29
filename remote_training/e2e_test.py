#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""YoloTrain 训练端 + Collaboration 远程训练端到端测试（隔离临时目录 + 真实 HTTP + worker 子进程 + 模拟训练）。

新流程覆盖：
  1. 管理端安全配对：未登录 / 缺 CSRF / 伪造 Bearer / 配对码用途隔离（station 码不能给 worker 用）；
  2. remote_training.server 子进程用一次性配对码出站长连接注册，/healthz 可观测；
  3. YoloTrain 网页端“连接远程训练”以训练节点（worker）身份配对，凭证只存本地 worker_state.json，
     重复连接被拒、令牌不能越权访问管理端接口；
  4. Collaboration 管理端直接下发任务：本地标注数据集模式（派给 remote_training.server 节点）与
     上传数据集 ZIP 模式（派给 YoloTrain 内置训练节点），进度/epoch/指标回传、事件流与页面文件；
  5. 断开连接吊销凭证、本地配置清除、旧令牌失效。
运行：python remote_training/e2e_test.py
"""
from __future__ import annotations

import base64
import http.cookiejar
import importlib.util
import io
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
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
# 直接以脚本运行本文件时 sys.path[0] 是 remote_training/ 目录，里面的 remote_training.py（旧模块）
# 会遮蔽仓库根部的 remote_training 包（namespace package），导致 YoloTrain/remote_bridge.py 导入失败。
# 统一移除脚本自身目录并把仓库根放到最前，使 `python remote_training/e2e_test.py` 与 `python -m` 行为一致。
_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != _SCRIPT_DIR]
sys.path.insert(0, str(ROOT))
ADMIN_PW = "E2eAdmin#12345"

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
    boundary = "----yolo-e2e-" + secrets.token_hex(8)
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
        for split, count in (("train", 3), ("val", 1)):
            for i in range(count):
                zf.writestr(f"images/{split}/{split}_{i}.png", PNG_1PX)
                zf.writestr(f"labels/{split}/{split}_{i}.txt", "0 0.5 0.5 0.2 0.2\n")
    return buf.getvalue()


def check(cond, label):
    if not cond:
        raise AssertionError("FAILED: " + label)
    print("  [ok]", label)


def wait_admin_job(opener, base, job_id, timeout=100):
    seen, detail, last = [], None, None
    deadline = time.time() + timeout
    while time.time() < deadline:
        st, data = jcall(opener, "GET", f"{base}/api/admin/remote/jobs/{job_id}")
        if st == 200 and data.get("job"):
            detail = data
            job = data["job"]
            state = (job.get("status"), job.get("progress"), job.get("epoch"))
            if not seen or seen[-1] != state:
                seen.append(state)
            if job.get("status") in ("done", "error", "cancelled", "lost"):
                return detail, seen
        last = (st, data)
        time.sleep(0.25)
    raise AssertionError(f"job {job_id} 超时未结束: seen={seen} last={last}")


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="yolo_remote_e2e_"))
    worker_proc = None
    worker_log = None
    srv = None
    try:
        # ---------- 载入 Collaboration 应用并启动真实 HTTP 服务 ----------
        sys.path.insert(0, str(COLLAB_ROOT))
        spec = importlib.util.spec_from_file_location("collab_app_e2e", COLLAB_ROOT / "app.py")
        collab_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(collab_mod)

        collab_data = tmp / "collab_data"
        collab_app = collab_mod.create_app(data_dir=collab_data, admin_password=ADMIN_PW, secret_key="e2e" * 20)
        collab_port = free_port()
        from werkzeug.serving import make_server
        srv = make_server("127.0.0.1", collab_port, collab_app, threaded=True)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{collab_port}"
        print("Collaboration:", base)
        # yolo_collab/remote_training.py 与仓库根部 remote_training 包同名：Collaboration 应用已加载完毕，
        # 这里清掉同名模块缓存并把仓库根放回 sys.path 首位，供 YoloTrain/remote_bridge.py 导入 remote_training.worker。
        sys.modules.pop("remote_training", None)
        for _name in [n for n in list(sys.modules) if n.startswith("remote_training.")]:
            sys.modules.pop(_name, None)
        if str(ROOT) in sys.path:
            sys.path.remove(str(ROOT))
        sys.path.insert(0, str(ROOT))

        # ---------- 载入 YoloTrain（隔离数据目录，开启模拟训练） ----------
        os.environ["YOLO_WEB_DATA"] = str(tmp / "yolo_data")
        os.environ["YOLO_REMOTE_SIMULATE"] = "1"
        os.environ["YOLO_REMOTE_SIM_SECONDS"] = "1.0"
        spec2 = importlib.util.spec_from_file_location("yolo_app_e2e", ROOT / "app.py")
        yolo_mod = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(yolo_mod)
        (yolo_mod.DATA / "uploads").mkdir(parents=True, exist_ok=True)
        (yolo_mod.DATA / "labels").mkdir(parents=True, exist_ok=True)
        for name in ("a.png", "b.png"):
            (yolo_mod.DATA / "uploads" / name).write_bytes(PNG_1PX)
            (yolo_mod.DATA / "labels" / (Path(name).stem + ".txt")).write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        yc = yolo_mod.app.test_client()

        # ---------- 管理端登录 + 配对码 ----------
        print("== 1. 管理端安全配对 ==")
        admin_opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        st, body = jcall(admin_opener, "GET", base + "/api/admin/remote/overview")
        check(st == 401, "未登录访问管理端远程训练总览被拒 (401)")
        st, body = jcall(admin_opener, "POST", base + "/api/login", {"username": "admin", "password": ADMIN_PW})
        check(st == 200 and body.get("authenticated"), "管理员登录成功")
        csrf = body["csrf"]
        st, _ = jcall(admin_opener, "POST", base + "/api/admin/remote/pairings", {"purpose": "worker", "label": "e2e"})
        check(st == 403, "缺少 CSRF 令牌的配对码请求被拒 (403)")
        st, _ = jcall(urllib.request.build_opener(), "GET", base + "/api/admin/remote/overview",
                      headers={"Authorization": "Bearer yrt_w_fake_token_1234567890"})
        check(st == 401, "伪造 Bearer 不能访问管理端接口 (401)")

        st, body = jcall(admin_opener, "POST", base + "/api/admin/remote/pairings",
                         {"purpose": "worker", "label": "e2e-node", "ttl_minutes": 10}, headers={"X-CSRF-Token": csrf})
        check(st == 201 and body.get("code"), "生成 worker 一次性配对码")
        worker_code = body["code"]
        st, body = jcall(admin_opener, "POST", base + "/api/admin/remote/pairings",
                         {"purpose": "station", "label": "wrong-purpose", "ttl_minutes": 10},
                         headers={"X-CSRF-Token": csrf})
        check(st == 201 and body.get("code"), "生成 station 配对码（用于验证用途隔离）")
        station_code = body["code"]

        # ---------- 启动 remote_training.server worker 子进程 ----------
        print("== 2. remote_training 训练节点服务出站长连接注册 ==")
        worker_port = free_port()
        worker_work = tmp / "worker_work"
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        worker_log = open(tmp / "worker.log", "wb")
        worker_proc = subprocess.Popen(
            [sys.executable, "-m", "remote_training.server", "--server", base, "--pair-code", worker_code,
             "--name", "e2e-node", "--work-dir", str(worker_work), "--port", str(worker_port),
             "--simulate", "--sim-seconds", "2"],
            cwd=str(ROOT), env=env, stdout=worker_log, stderr=subprocess.STDOUT,
        )
        health = None
        deadline = time.time() + 25
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{worker_port}/healthz", timeout=2) as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                if health.get("registered"):
                    break
            except Exception:
                pass
            if worker_proc.poll() is not None:
                worker_log.flush()
                out = (tmp / "worker.log").read_text(encoding="utf-8", errors="replace")
                raise AssertionError("worker 进程提前退出: %s\n%s" % (worker_proc.returncode, out))
            time.sleep(0.3)
        check(bool(health and health.get("registered")), "训练节点服务已注册并保持出站长轮询")
        check(bool(health.get("ok")) and bool(health.get("worker_id")), "worker /healthz 返回节点 ID")
        wstate = json.loads((worker_work / "worker_state.json").read_text(encoding="utf-8"))
        check(str(wstate.get("token", "")).startswith("yrt_w_"), "训练节点凭证保存在本地 worker_state.json")

        st, ov = jcall(admin_opener, "GET", base + "/api/admin/remote/overview")
        check(st == 200 and ov["stats"]["workers_online"] == 1, "管理端显示 1 个在线训练节点")
        check(any(w.get("name") == "e2e-node" and w.get("online") for w in ov["workers"]), "节点列表包含在线节点 e2e-node")
        check(ov["stats"]["stations_online"] == 0 and ov["stations"] == [],
              "管理端直接下发任务不会产生伪“标注站”（stations 为空）")

        # ---------- YoloTrain 网页端连接远程训练 ----------
        print("== 3. YoloTrain 训练端配对连接 ==")
        st, body = yc.get("/api/remote/status").status_code, yc.get("/api/remote/status").get_json()
        check(st == 200 and body.get("connected") is False and body.get("mode") == "worker", "YoloTrain 初始未连接且模式为 worker")

        r = yc.post("/api/remote/connect", json={"server": base + "/", "code": "AAAA-AAAA", "name": "e2e GPU"})
        check(r.status_code >= 400 and r.get_json().get("error"), "YoloTrain 用错误配对码连接失败")
        r = yc.post("/api/remote/connect", json={"server": base + "/", "code": station_code, "name": "e2e GPU"})
        check(r.status_code == 400 and r.get_json().get("error"), "YoloTrain 用 station 用途配对码连接被拒（用途隔离）")

        st, body = jcall(admin_opener, "POST", base + "/api/admin/remote/pairings",
                         {"purpose": "worker", "label": "e2e-yolotrain-gpu", "ttl_minutes": 10},
                         headers={"X-CSRF-Token": csrf})
        check(st == 201 and body.get("code"), "为 YoloTrain 训练端生成 worker 配对码")
        yolo_code = body["code"]
        r = yc.post("/api/remote/connect", json={"server": base + "/", "code": yolo_code, "name": "e2e YoloTrain GPU"})
        j = r.get_json()
        check(r.status_code == 200 and j.get("connected") is True and j.get("server_ok") is True and j.get("mode") == "worker",
              "YoloTrain 配对连接成功（出站长连接）")
        check(j.get("thread_alive") is True and str(j.get("worker_id", "")).startswith("wk_"), "训练节点线程存活并返回 worker_id")
        check("yrt_w_" not in r.get_data(as_text=True), "状态接口不回显设备令牌")
        check(j.get("name") == "e2e YoloTrain GPU" and j.get("simulate") is True, "连接返回节点名称并启用模拟训练")
        r = yc.post("/api/remote/connect", json={"server": base, "code": yolo_code, "name": "再次使用"})
        check(r.status_code == 400, "已连接时重复 connect 被拒")
        cfg = yolo_mod.DATA / "remote_worker" / "worker_state.json"
        check(cfg.exists() and "yrt_w_" in cfg.read_text(encoding="utf-8"), "YoloTrain 凭证保存在 data/remote_worker/worker_state.json")
        yolo_token = json.loads(cfg.read_text(encoding="utf-8"))["token"]
        st, body = yc.get("/api/remote/status").status_code, yc.get("/api/remote/status").get_json()
        check(st == 200 and body.get("connected") is True, "YoloTrain 状态显示已连接")

        # 权限隔离
        st, _ = jcall(urllib.request.build_opener(), "GET", base + "/api/admin/remote/overview",
                      headers={"Authorization": "Bearer " + yolo_token})
        check(st in (401, 403), "YoloTrain 节点令牌不能访问管理端接口")
        st, _ = jcall(urllib.request.build_opener(), "GET", base + "/api/admin/remote/overview",
                      headers={"Authorization": "Bearer " + wstate["token"]})
        check(st in (401, 403), "独立 worker 令牌不能访问管理端接口")
        st, _ = jcall(urllib.request.build_opener(), "GET", base + "/api/remote/station/overview",
                      headers={"Authorization": "Bearer " + yolo_token})
        check(st in (401, 403), "worker 令牌不能调用 station 接口")

        st, ov = jcall(admin_opener, "GET", base + "/api/admin/remote/overview")
        check(st == 200 and ov["stats"]["workers_online"] == 2 and ov["stats"]["stations_online"] == 0,
              "管理端显示 2 在线训练节点 / 0 标注站")
        yolo_worker = next((w for w in ov["workers"] if w.get("name") == "e2e YoloTrain GPU"), None)
        check(yolo_worker is not None and yolo_worker.get("online") is True, "管理端可见 YoloTrain 训练节点")
        worker_id_sub = next(w["id"] for w in ov["workers"] if w.get("name") == "e2e-node")
        sub_worker = next(w for w in ov["workers"] if w["id"] == worker_id_sub)
        check(yolo_worker["capabilities"].get("local_dataset") is True, "YoloTrain 节点注册 capabilities.local_dataset=true")
        check(sub_worker["capabilities"].get("local_dataset") is not True, "通用 remote_training 节点不带 local_dataset 能力")

        # ---------- 任务下发 / 领取 / 进度回传 ----------
        print("== 4. 管理端任务下发 → 远程训练 → 进度回传 ==")
        st, _ = jcall(admin_opener, "POST", base + "/api/admin/remote/jobs", {"params": json.dumps({"epochs": 1})})
        check(st in (403, 400), "缺少 CSRF 的下发任务请求被拒")
        st, _ = jcall(admin_opener, "POST", base + "/api/admin/remote/jobs", payload={"epochs": 0},
                      headers={"X-CSRF-Token": csrf})
        check(st in (400, 415), "非表单/非法参数的 JSON 下发请求被拒")

        bad, h = multipart({"worker_id": worker_id_sub, "params": json.dumps({"epochs": 0, "dataset_source": "local"})}, {})
        st, body = jcall(admin_opener, "POST", base + "/api/admin/remote/jobs", raw=bad,
                         headers={"X-CSRF-Token": csrf, "Content-Type": h})
        check(st == 400 and "epochs" in body.get("error", ""), "非法训练参数 epochs=0 被拒 (400)")

        no_worker, h = multipart({"params": json.dumps({"epochs": 1, "dataset_source": "local"})}, {})
        st, body = jcall(admin_opener, "POST", base + "/api/admin/remote/jobs", raw=no_worker,
                         headers={"X-CSRF-Token": csrf, "Content-Type": h})
        check(st == 400 and "训练节点" in body.get("error", ""), "本地数据集模式必须指定训练节点 (400)")

        no_file, h = multipart({"worker_id": yolo_worker["id"], "params": json.dumps({"epochs": 1, "dataset_source": "upload"})}, {})
        st, body = jcall(admin_opener, "POST", base + "/api/admin/remote/jobs", raw=no_file,
                         headers={"X-CSRF-Token": csrf, "Content-Type": h})
        check(st == 400 and "zip" in body.get("error", "").lower(), "上传模式缺少数据集 zip 被拒 (400)")

        unsupported, h = multipart({
            "worker_id": worker_id_sub,
            "params": json.dumps({"dataset_source": "local", "epochs": 1}),
        }, {})
        st, body = jcall(admin_opener, "POST", base + "/api/admin/remote/jobs", raw=unsupported,
                         headers={"X-CSRF-Token": csrf, "Content-Type": h})
        check(st == 400 and "本机标注数据集" in body.get("error", ""), "本地数据集模式拒绝派给不支持该能力的通用训练节点 (400)")

        # --- 4a. 本地标注数据集模式：派给 YoloTrain 内置训练节点（读取其本机标注数据） ---
        fields = {
            "worker_id": yolo_worker["id"],
            "params": json.dumps({"dataset_source": "local", "epochs": 2, "imgsz": 320, "batch": 4,
                                  "val_ratio": 0.25, "device": "cpu", "model": "yolo26n.pt"}),
        }
        raw, ctype = multipart(fields, {})
        st, body = jcall(admin_opener, "POST", base + "/api/admin/remote/jobs", raw=raw,
                         headers={"X-CSRF-Token": csrf, "Content-Type": ctype})
        check(st == 201 and body.get("ok") and body["job"]["id"].startswith("rt_"), "管理端下发本地数据集任务成功")
        job1 = body["job"]["id"]
        detail1, seen1 = wait_admin_job(admin_opener, base, job1)
        j1 = detail1["job"]
        check(j1["status"] == "done", "本地数据集任务由训练节点完成 (status=%s msg=%s)" % (j1["status"], j1.get("message")))
        check(any(s[0] in ("dispatched", "running") for s in seen1), "观测到中间进度状态: %s" % seen1)
        check(j1["epoch"] == 2 and j1["epochs"] == 2, "epoch 回传正确 (2/2)")
        check(j1["progress"] >= 100, "进度回传达到 100")
        check((j1.get("result") or {}).get("simulated") is True, "模拟训练结果包含 simulated 标记")
        check(bool(j1.get("metrics")), "指标已回传")
        check(j1.get("worker_name") == "e2e YoloTrain GPU", "任务记录了执行节点 e2e YoloTrain GPU")
        events1 = [e.get("kind") for e in detail1.get("events", [])]
        check("created" in events1 and "dispatched" in events1 and events1 and events1[-1] == "done",
              "任务事件流含创建/派发/完成: %s" % events1)

        # --- 4b. 上传数据集 ZIP 模式：派给独立 remote_training.server 节点 ---
        fields = {
            "worker_id": worker_id_sub,
            "params": json.dumps({"dataset_source": "upload", "epochs": 1, "imgsz": 320, "batch": 4,
                                  "val_ratio": 0.2, "device": "cpu", "model": "yolo26n.pt"}),
        }
        raw, ctype = multipart(fields, {"dataset": ("toy.zip", make_dataset_zip(), "application/zip")})
        st, body = jcall(admin_opener, "POST", base + "/api/admin/remote/jobs", raw=raw,
                         headers={"X-CSRF-Token": csrf, "Content-Type": ctype})
        check(st == 201 and body.get("ok") and body["job"]["id"].startswith("rt_"), "管理端上传数据集 zip 并下发任务成功")
        check(body["job"].get("dataset_size", 0) > 0 and len(body["job"].get("dataset_sha256", "")) == 64,
              "上传数据集记录大小与 sha256")
        job2 = body["job"]["id"]
        detail2, seen2 = wait_admin_job(admin_opener, base, job2)
        j2 = detail2["job"]
        check(j2["status"] == "done", "上传数据集任务由独立训练节点完成 (status=%s msg=%s)" % (j2["status"], j2.get("message")))
        check(j2["epoch"] == 1 and j2["epochs"] == 1 and j2["progress"] >= 100, "上传模式 epoch/进度回传正确")
        check((j2.get("result") or {}).get("simulated") is True and bool(j2.get("metrics")), "上传模式结果与指标已回传")
        check(j2.get("worker_name") == "e2e-node", "任务记录了执行节点 e2e-node")
        events2 = [e.get("kind") for e in detail2.get("events", [])]
        check("dispatched" in events2 and events2 and events2[-1] == "done", "上传模式事件流含派发/完成: %s" % events2)

        # YoloTrain 状态里能看到自己执行的任务
        st, body = yc.get("/api/remote/status").status_code, yc.get("/api/remote/status").get_json()
        check(st == 200 and any(jb["id"] == job1 for jb in body.get("jobs", [])), "YoloTrain 状态列表含本机已完成任务")
        stat2 = next(jb for jb in body["jobs"] if jb["id"] == job1)
        check(stat2.get("percent", 0) >= 100 and stat2.get("status") in ("done", "completed"), "YoloTrain 本地进度文件记录 100% 完成")

        # 管理端总览与页面
        st, ov = jcall(admin_opener, "GET", base + "/api/admin/remote/overview")
        check(st == 200 and ov["stats"]["jobs_done"] >= 2, "管理端统计 jobs_done >= 2")
        rj = next((x for x in ov["jobs"] if x["id"] == job1), None)
        check(rj is not None and rj["status"] == "done", "管理端任务列表含本地数据集任务")
        st, html = 0, ""
        try:
            with urllib.request.urlopen(base + "/", timeout=10) as resp:
                st, html = resp.status, resp.read().decode("utf-8", "replace")
        except Exception as exc:
            html = str(exc)
        check(st == 200 and 'id="remoteTab"' in html and 'id="remoteView"' in html and 'id="rmJobForm"' in html,
              "管理端页面包含独立“远程训练”页签、页面与下发任务表单")

        yt_html = yc.get("/").get_data(as_text=True)
        check("GPU 训练端" in yt_html and 'id="rmExportDatasetBtn"' in yt_html and 'id="rmSubmitBtn"' not in yt_html,
              "YoloTrain 远程训练弹窗已切换为训练端（节点信息 + 导出数据集，无旧下发表单）")

        # YoloTrain 导出标注数据集 zip
        r = yc.get("/api/remote/dataset.zip")
        check(r.status_code == 200 and r.headers.get("X-Dataset-Train") and r.headers.get("X-Dataset-Val"),
              "YoloTrain 可导出已标注数据集 zip")
        with zipfile.ZipFile(io.BytesIO(r.data)) as zf:
            names = set(zf.namelist())
        check("data.yaml" in names and any(n.startswith("images/") for n in names) and any(n.startswith("labels/") for n in names),
              "导出 zip 结构含 data.yaml / images / labels")

        # 独立 worker 令牌给不存在任务回传状态 -> 404
        st, _ = jcall(urllib.request.build_opener(), "POST", base + "/api/remote/worker/jobs/rt_0000000000000000/status",
                      {"status": "running"}, headers={"Authorization": "Bearer " + wstate["token"]})
        check(st == 404, "worker 不能给不存在的任务回传状态 (404)")

        # ---------- 断开连接 ----------
        print("== 5. 断开连接 ==")
        r = yc.post("/api/remote/disconnect", json={})
        j = r.get_json()
        check(r.status_code == 200 and j.get("revoked") is True and j.get("status", {}).get("connected") is False,
              "断开连接并吊销 YoloTrain 节点凭证")
        check(not cfg.exists(), "本地 worker_state.json 已清除")
        st, _ = jcall(urllib.request.build_opener(), "GET", base + "/api/remote/worker/poll?wait=0",
                      headers={"Authorization": "Bearer " + yolo_token})
        check(st == 401, "断开后旧 worker 令牌失效 (401)")
        st, ov = jcall(admin_opener, "GET", base + "/api/admin/remote/overview")
        check(st == 200 and ov["stats"]["workers_online"] == 1, "断开后管理端仅剩 1 个在线训练节点")
        st = yc.get("/api/remote/dataset.zip").status_code
        check(st == 200, "断开后本地导出数据集仍可用（不影响本地标注功能）")

        print("\nALL E2E CHECKS PASSED")
        return 0
    finally:
        if worker_proc is not None and worker_proc.poll() is None:
            worker_proc.terminate()
            try:
                worker_proc.wait(timeout=5)
            except Exception:
                worker_proc.kill()
        if worker_log is not None:
            try:
                worker_log.close()
            except Exception:
                pass
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssertionError as exc:
        print(str(exc))
        sys.exit(1)
