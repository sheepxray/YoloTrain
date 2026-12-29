# -*- coding: utf-8 -*-
"""远程训练节点服务入口。

在一个进程里同时运行：
  - RemoteWorker 后台线程：向 YOLO Collaboration 出站长轮询并执行训练任务；
  - 本地健康检查 HTTP 服务（默认 127.0.0.1:7870）：GET /healthz 返回注册/连接/当前任务/计数。

用法：
    python -m remote_training.server --server https://relaydsh.sadcgame.top/collaboration \
        --pair-code XXXX-XXXX-XXXX --name "GPU-训练机-1" --work-dir remote_training/work
加 --simulate 可在没有 GPU/数据集的情况下联调整条链路。
"""
from __future__ import annotations

import argparse
import os
import socket
import threading
import time
from pathlib import Path

from flask import Flask, jsonify

from .worker import DEFAULT_SERVER, VERSION, RemoteWorker


class WorkerRuntime:
    def __init__(self, worker: RemoteWorker):
        self.worker = worker
        self.thread: threading.Thread | None = None
        self.exit_code: int | None = None

    def start(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            return

        def target():
            try:
                self.exit_code = self.worker.run_forever()
            except Exception as exc:  # pragma: no cover - 兜底记录
                self.worker.last_error = str(exc)
                self.exit_code = 1

        self.thread = threading.Thread(target=target, name="remote-worker", daemon=True)
        self.thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self.worker.stop()
        if self.thread is not None:
            self.thread.join(timeout=timeout)


def create_app(worker: RemoteWorker | None = None, runtime: WorkerRuntime | None = None) -> Flask:
    app = Flask(__name__)

    @app.get("/healthz")
    def healthz():
        w = worker
        rt = runtime
        alive = bool(rt and rt.thread and rt.thread.is_alive())
        return jsonify({
            "ok": bool(w and w.registered and alive),
            "version": VERSION,
            "name": w.name if w else "",
            "server": w.server if w else "",
            "worker_id": w.worker_id if w else "",
            "registered": bool(w and w.registered),
            "loop_alive": alive,
            "exit_code": rt.exit_code if rt else None,
            "current_job": w.current_job if w else "",
            "jobs_done": w.jobs_done if w else 0,
            "jobs_error": w.jobs_error if w else 0,
            "last_poll_at": w.last_poll_at if w else 0,
            "last_error": w.last_error if w else "",
        })

    return app


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="YOLO 远程训练节点服务")
    ap.add_argument("--server", default=os.environ.get("YOLO_REMOTE_SERVER", DEFAULT_SERVER))
    ap.add_argument("--pair-code", default=os.environ.get("YOLO_REMOTE_PAIR_CODE", ""))
    ap.add_argument("--name", default=os.environ.get("YOLO_REMOTE_WORKER_NAME", "") or socket.gethostname())
    ap.add_argument("--work-dir", default=os.environ.get("YOLO_REMOTE_WORK_DIR", str(Path(__file__).resolve().parent / "work")))
    ap.add_argument("--host", default=os.environ.get("YOLO_REMOTE_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("YOLO_REMOTE_PORT", "7870")))
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--sim-seconds", type=float, default=6.0)
    ap.add_argument("--weights-dir", default=os.environ.get("YOLO_REMOTE_WEIGHTS_DIR", ""))
    args = ap.parse_args(argv)

    worker = RemoteWorker(
        server=args.server, name=args.name, work_dir=Path(args.work_dir), pair_code=args.pair_code,
        simulate=args.simulate, sim_seconds=args.sim_seconds, weights_dir=args.weights_dir,
    )
    runtime = WorkerRuntime(worker)
    app = create_app(worker, runtime)
    runtime.start()
    try:
        try:
            from waitress import serve
            serve(app, host=args.host, port=args.port, threads=4)
        except ImportError:
            app.run(host=args.host, port=args.port, threaded=True, debug=False, use_reloader=False)
    except KeyboardInterrupt:
        pass
    finally:
        runtime.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
