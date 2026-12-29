#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""远程训练取消 / 错误自动收尾的真实进程测试。

验证三件事：
1. 管理端取消后，训练端在一个取消检查周期内强杀训练进程树（递归子进程也退出），
   任务以 cancelled 落库，随后派发的下一任务能正常完成；
2. 训练子进程异常退出（非零退出码）时，任务自动以 error 落库，残留子进程被强杀，
   队列中的后续任务不被阻塞、能被同一节点继续领取；
3. 训练器写出 progress.state=error 时，worker 立即结束进程树并回传 error。

用法：
    python remote_training/cancel_error_test.py
    python -X utf8 remote_training/cancel_error_test.py
"""
from __future__ import annotations

import base64
import http.cookiejar
import importlib.util
import io
import json
import os
import secrets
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
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_COLLAB_ROOT", str(COLLAB_ROOT))

ADMIN_PW = "Cancel-error-admin-71"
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
    boundary = "----yolo-cancel-" + secrets.token_hex(8)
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


def check(cond, label):
    if not cond:
        raise AssertionError("FAILED: " + label)
    print("  [ok]", label)


def wait_job(opener, base, job_id, timeout=60, until=lambda j: j.get("status") in ("done", "error", "cancelled", "lost")):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        st, data = jcall(opener, "GET", f"{base}/api/admin/remote/jobs/{job_id}")
        if st == 200 and data.get("job"):
            last = data["job"]
            if until(last):
                return data
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} 等待超时: last={last}")


def submit(opener, base, csrf, dataset_zip: bytes, worker_id: str, epochs: int = 2):
    fields = {"worker_id": worker_id, "params": json.dumps({"epochs": epochs, "dataset_source": "upload",
                                                           "model": "yolo26n.pt", "imgsz": 160, "batch": 1})}
    body, ctype = multipart(fields, {"dataset": ("cancel.zip", dataset_zip, "application/zip")})
    st, data = jcall(opener, "POST", base + "/api/admin/remote/jobs", raw=body,
                     headers={"X-CSRF-Token": csrf, "Content-Type": ctype})
    if not (st == 201 and data.get("job", {}).get("id")):
        raise AssertionError(f"下发任务失败 st={st} body={data}")
    return data["job"]["id"]


def pid_alive(pid: int) -> bool:
    """不依赖 psutil 判断进程是否仍存活（Windows / POSIX 通用）。"""
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True, timeout=15)
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as fh:
            return fh.read().split(") ", 1)[1].split()[0] not in ("Z", "X")
    except OSError:
        return True


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="yolo_remote_cancel_"))
    srv = None
    worker_proc = None
    try:
        # ---------- Collaboration 真实 HTTP 服务 ----------
        sys.path.insert(0, str(COLLAB_ROOT))
        spec = importlib.util.spec_from_file_location("collab_app_cancel", COLLAB_ROOT / "app.py")
        collab_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(collab_mod)
        collab_app = collab_mod.create_app(data_dir=tmp / "collab_data", admin_password=ADMIN_PW, secret_key="c" * 32)
        collab_port = free_port()
        from werkzeug.serving import make_server
        srv = make_server("127.0.0.1", collab_port, collab_app, threaded=True)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{collab_port}"

        # Collaboration 的 remote_training 模块与 YoloTrain 包同名，先加载完应用再切回仓库根
        sys.modules.pop("remote_training", None)
        for name in [n for n in list(sys.modules) if n.startswith("remote_training.")]:
            sys.modules.pop(name, None)
        if str(COLLAB_ROOT) in sys.path:
            sys.path.remove(str(COLLAB_ROOT))

        from remote_training.worker import RemoteWorker

        # ---------- 管理端登录 + 训练节点配对 ----------
        admin = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        st, body = jcall(admin, "POST", base + "/api/login", {"username": "admin", "password": ADMIN_PW})
        check(st == 200 and body.get("authenticated"), "管理员登录成功")
        csrf = body["csrf"]
        st, body = jcall(admin, "POST", base + "/api/admin/remote/pairings",
                         {"purpose": "worker", "label": "cancel-node", "ttl_minutes": 10},
                         headers={"X-CSRF-Token": csrf})
        check(st == 201 and body.get("code"), "生成训练节点一次性配对码")

        # ---------- 假训练器：可控时长 / 递归子进程 / 崩溃 / 报错 ----------
        controller = tmp / "controller.txt"
        child_pid_file = tmp / "child_pid.txt"
        trainer = tmp / "fake_trainer.py"
        trainer.write_text(
            "import argparse, json, os, subprocess, sys, time\n"
            "from pathlib import Path\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--data'); ap.add_argument('--epochs', type=int); ap.add_argument('--imgsz');\n"
            "ap.add_argument('--batch'); ap.add_argument('--device'); ap.add_argument('--model');\n"
            "ap.add_argument('--job-dir'); ap.add_argument('--name'); ap.add_argument('--auto-best', action='store_true')\n"
            "ap.add_argument('--patience', type=int, default=0)\n"
            "ap.add_argument('--weights-dir', default=''); ap.add_argument('--simulate', action='store_true')\n"
            "ap.add_argument('--sim-seconds', type=float, default=6.0)\n"
            "args, _ = ap.parse_known_args()\n"
            "mode = Path(os.environ['CANCEL_TEST_CONTROLLER']).read_text(encoding='utf-8').strip()\n"
            "job = Path(args.job_dir); job.mkdir(parents=True, exist_ok=True)\n"
            "prog = job / 'progress.json'\n"
            "def report(**kw):\n"
            "    tmp = prog.with_suffix('.tmp'); tmp.write_text(json.dumps(kw), encoding='utf-8'); os.replace(tmp, prog)\n"
            "report(state='running', percent=5, epoch=0, epochs=args.epochs, message='fake starting')\n"
            "if mode == 'sleep':\n"
            "    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
            "    Path(os.environ['CANCEL_TEST_CHILD_PID']).write_text(str(child.pid), encoding='utf-8')\n"
            "    for ep in range(1, args.epochs + 1):\n"
            "        time.sleep(1.0)\n"
            "        report(state='running', percent=round(ep * 100.0 / args.epochs, 1), epoch=ep, epochs=args.epochs, message='fake epoch')\n"
            "    report(state='done', percent=100, epoch=args.epochs, epochs=args.epochs, message='fake done',\n"
            "           result={'simulated': True, 'best_weights': '', 'epochs': args.epochs}, metrics={'mAP': 0.5})\n"
            "elif mode == 'crash':\n"
            "    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
            "    Path(os.environ['CANCEL_TEST_CHILD_PID']).write_text(str(child.pid), encoding='utf-8')\n"
            "    time.sleep(1.2)\n"
            "    print('simulated training crash', flush=True)\n"
            "    sys.exit(3)\n"
            "elif mode == 'report_error':\n"
            "    time.sleep(0.5)\n"
            "    report(state='error', message='fake trainer reported error')\n"
            "    time.sleep(600)\n",
            encoding="utf-8",
        )

        worker_dir = tmp / "worker"
        child_pid_file = tmp / "child_pid.txt"
        os.environ["CANCEL_TEST_CONTROLLER"] = str(controller)
        os.environ["CANCEL_TEST_CHILD_PID"] = str(child_pid_file)
        controller.write_text("sleep", encoding="utf-8")

        worker = RemoteWorker(server=base, name="cancel-test-node", work_dir=worker_dir,
                              pair_code=body["code"], python=sys.executable, trainer_script=trainer,
                              poll_wait=1.0, heartbeat_interval=2.0, simulate=True, sim_seconds=5.0)
        worker.cancel_check_interval = 0.5
        worker.register()
        worker.thread = threading.Thread(target=worker.run_forever, daemon=True)
        worker.thread.start()
        check(worker.registered and worker.token.startswith("yrt_w_"), "训练节点出站注册成功")

        st, ov = jcall(admin, "GET", base + "/api/admin/remote/overview")
        worker_id = next(w["id"] for w in ov["workers"] if w.get("name") == "cancel-test-node")
        dataset = make_dataset_zip()

        # ---------- 1. 取消：强杀进程树 + 后续任务可执行 ----------
        print("== 1. 管理端取消 ==")
        job1 = submit(admin, base, csrf, dataset, worker_id, epochs=30)
        child_pid_file.unlink(missing_ok=True)
        wait_job(admin, base, job1, until=lambda j: j.get("status") == "running")
        deadline = time.time() + 15
        while time.time() < deadline and not child_pid_file.is_file():
            time.sleep(0.1)
        check(child_pid_file.is_file(), "训练器已启动并拉起子进程（模拟 DataLoader）")
        child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
        worker_pids = [p.pid for p in __import__("psutil").Process().children(recursive=True)]
        trainer_pid = None
        for pid in worker_pids:
            try:
                cmd = " ".join(__import__("psutil").Process(pid).cmdline())
            except Exception:
                continue
            if "fake_trainer.py" in cmd and job1 in cmd:
                trainer_pid = pid
        check(trainer_pid is not None, "定位到正在运行的训练子进程")

        t0 = time.time()
        st, body = jcall(admin, "POST", f"{base}/api/admin/remote/jobs/{job1}/cancel", headers={"X-CSRF-Token": csrf})
        check(st == 200, "管理端取消请求被接受")
        detail = wait_job(admin, base, job1, timeout=20)
        elapsed = time.time() - t0
        check(detail["job"]["status"] == "cancelled", "取消后任务以 cancelled 落库")
        check(elapsed < 6.0, f"取消在 {elapsed:.2f}s 内完成（含取消检查与进程清理）")
        check(not pid_alive(trainer_pid), "训练子进程已被强杀")
        check(not pid_alive(child_pid), "训练器递归子进程也被强杀（进程树清理）")
        check(any(e.get("kind") == "cancelled" for e in detail.get("events", [])), "任务事件流记录 cancelled")

        job2 = submit(admin, base, csrf, dataset, worker_id, epochs=2)
        detail2 = wait_job(admin, base, job2, timeout=30)
        check(detail2["job"]["status"] == "done", "取消后下发的下一个任务正常完成（不被阻塞）")

        # ---------- 2. 训练进程异常退出 ----------
        print("== 2. 训练进程异常退出 ==")
        controller.write_text("crash", encoding="utf-8")
        child_pid_file.unlink(missing_ok=True)
        job3 = submit(admin, base, csrf, dataset, worker_id, epochs=5)
        detail3 = wait_job(admin, base, job3, timeout=30)
        check(detail3["job"]["status"] == "error", "训练进程崩溃后任务自动以 error 落库")
        check("退出码 3" in (detail3["job"].get("error") or ""), "错误信息包含退出码")
        check(child_pid_file.is_file(), "崩溃前已记录递归子进程")
        crash_child = int(child_pid_file.read_text(encoding="utf-8").strip())
        time.sleep(0.5)
        check(not pid_alive(crash_child), "训练进程崩溃后残留子进程被强杀")

        controller.write_text("sleep", encoding="utf-8")
        job4 = submit(admin, base, csrf, dataset, worker_id, epochs=1)
        detail4 = wait_job(admin, base, job4, timeout=30)
        check(detail4["job"]["status"] == "done", "异常任务之后队列中的任务仍能正常派发完成")

        # ---------- 3. 训练器主动写 progress.error ----------
        print("== 3. 训练器回传 error ==")
        controller.write_text("report_error", encoding="utf-8")
        job5 = submit(admin, base, csrf, dataset, worker_id, epochs=5)
        detail5 = wait_job(admin, base, job5, timeout=30)
        check(detail5["job"]["status"] == "error", "训练器 progress.state=error 时任务落 error")
        check("fake trainer reported error" in (detail5["job"].get("error") or ""), "错误信息透传训练器消息")
        # 仍占用进程的训练器在写完 error 后应被 worker 立即强杀
        time.sleep(1.0)
        alive = []
        for p in __import__("psutil").Process().children(recursive=True):
            try:
                cmd = " ".join(p.cmdline())
            except Exception:
                continue
            if "fake_trainer.py" in cmd and job5 in cmd:
                alive.append(p.pid)
        check(not alive, "写完 error 后仍存活的训练进程被结束")

        print("REMOTE CANCEL/ERROR TEST PASSED")
        return 0
    finally:
        try:
            os.environ.pop("CANCEL_TEST_CONTROLLER", None)
            os.environ.pop("CANCEL_TEST_CHILD_PID", None)
        except Exception:
            pass
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
        if worker_proc is not None:
            try:
                worker_proc.kill()
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
