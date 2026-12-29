#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""YoloTrain ↔ YOLO Collaboration 远程训练桥（GPU 训练节点 / worker 模式）。

YoloTrain 本机作为远程 GPU 训练端：
  - 在网页弹窗填写 Collaboration 地址 + 管理端「远程训练」页生成的「训练节点」一次性配对码；
  - 出站长连接 POST /api/remote/worker/register 换取独立 Bearer 凭证（只保存在本机
    data/remote_worker/worker_state.json，权限 0600，服务端只存摘要）；
  - 后台线程通过 GET /api/remote/worker/poll 长轮询领取管理端下发的任务，下载数据集（或使用本机
    已标注图片即时构建的数据集），启动 remote_trainer.py 训练并持续回传进度/指标/结果；
  - 断开连接时调用 POST /api/remote/worker/revoke 吊销凭证并停止轮询。

仅使用标准库 + 仓库内的 remote_training.worker（RemoteWorker / ApiClient）。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import sys
import threading
import time
import urllib.error
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
# 优先使用仓库内自带的 remote_training/ 包；同时保留旧布局（与 YoloTrain 同级）兼容。
for _path in (ROOT, BASE):
    if str(_path) in sys.path:
        sys.path.remove(str(_path))
    sys.path.insert(0, str(_path))

try:
    from remote_training.worker import (  # type: ignore
        JOB_ID_RE,
        ApiClient,
        AuthError,
        RemoteCallError,
        RemoteWorker,
    )
except Exception as exc:  # pragma: no cover - 部署缺文件时给出可读提示
    raise ImportError(
        "YoloTrain 远程训练需要仓库内的 remote_training 模块（remote_training/worker.py 与 remote_trainer.py），"
        "请确认 YoloTrain 仓库内存在 remote_training 目录（或与 YoloTrain 位于同一目录下）：" + str(exc)
    )

VERSION = "2.0.0"


class RemoteBridgeError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status


def _normalize_server(server: str) -> str:
    base = (server or "").strip().rstrip("/")
    if not base:
        raise RemoteBridgeError("请填写 Collaboration 服务器地址")
    if not re.match(r"^https?://[^\s/]+", base):
        raise RemoteBridgeError("服务器地址需以 http:// 或 https:// 开头")
    # 训练流量默认走 SakuraFrp TCP 隧道（ChromeBook 127.0.0.1:7871 -> dx.frp-run.com:17871）；
    # 历史上保存过 relaydsh / collab 旧入口的客户端自动迁到新入口。
    m = re.match(r"^https?://(?:relaydsh|collab)\.sadcgame\.top(?::\d+)?(/.*)?$", base, re.IGNORECASE)
    if m:
        base = "https://dx.frp-run.com:17871" + (m.group(1) or "/collaboration")
    if len(base) > 300:
        raise RemoteBridgeError("服务器地址过长")
    return base


def _friendly_net_error(exc: Exception) -> str:
    reason = getattr(exc, "reason", exc)
    text = str(reason)
    hint = ""
    if isinstance(reason, (FileNotFoundError, ConnectionError)) or "EOF occurred" in text or "timed out" in text or "refused" in text.lower():
        hint = "；请确认服务器地址可从本机访问（默认入口 https://dx.frp-run.com:17871/collaboration）"
    return "无法连接协作服务：" + text + hint


class YoloTrainWorker(RemoteWorker):
    """在通用 RemoteWorker 基础上支持 dataset_source=local：

    管理端下发任务时若选择「使用训练端本地数据集」，节点不下载 zip，而是调用 YoloTrain 的
    build_dataset() 把本机已标注图片切分到该任务专属目录（不占用全局 data/dataset），再训练。
    """

    def __init__(self, *args, dataset_builder=None, build_lock=None, **kwargs):
        super().__init__(*args, **kwargs)
        # 只有 YoloTrain 训练端能读取本机标注数据，注册时把这项能力带给 Collaboration 管理端。
        self.extra_capabilities = {"local_dataset": True, "auto_best": True}
        self.dataset_builder = dataset_builder
        self.build_lock = build_lock or threading.Lock()

    def handle_job(self, job: dict) -> None:
        params = job.get("params") or {}
        if str(params.get("dataset_source") or "upload") != "local":
            return super().handle_job(job)
        job_id = str(job.get("id") or "")
        if not JOB_ID_RE.match(job_id):
            self._log(f"忽略非法任务 ID：{job_id[:40]}")
            return
        epochs = int(params.get("epochs") or job.get("epochs") or 1)
        self.current_job = job_id
        self._log(
            f"领取本机数据集任务 {job_id}：model={params.get('model')} epochs={epochs} "
            f"imgsz={params.get('imgsz')} batch={params.get('batch')} device={params.get('device')}"
        )
        job_dir = self.work_dir / "jobs" / job_id
        dataset_dir = job_dir / "dataset"
        try:
            if job_dir.exists():
                shutil.rmtree(job_dir, ignore_errors=True)
            job_dir.mkdir(parents=True, exist_ok=True)
            if self.dataset_builder is None:
                raise RemoteCallError("当前节点不支持使用训练端本地数据集，请改上传数据集 zip")
            try:
                val_ratio = float(params.get("val_ratio") or 0.15)
            except Exception:
                val_ratio = 0.15
            with self.build_lock:
                res = self.dataset_builder(val_ratio=val_ratio, dest=dataset_dir)
            if isinstance(res, dict) and "error" in res:
                raise RemoteCallError(str(res["error"]))
            self._log(f"已用本机标注构建数据集：train {res.get('train')} 张 / val {res.get('val')} 张")
            self._run_training(job_id, job_dir, dataset_dir / "data.yaml", params, epochs)
        except AuthError:
            raise
        except RemoteCallError as exc:
            self._fail_job(job_id, str(exc))
        except Exception as exc:
            self._fail_job(job_id, f"节点内部错误：{exc}")
        finally:
            self.current_job = ""
            try:
                shutil.rmtree(dataset_dir, ignore_errors=True)
            except OSError:
                pass


class RemoteBridge:
    """YoloTrain 侧的远程训练节点管理：注册、后台长轮询线程、状态与最近任务。"""

    def __init__(self, work_dir: Path, dataset_builder=None, build_lock=None,
                 simulate: bool = False, sim_seconds: float = 6.0):
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.work_dir / "worker_state.json"
        self.dataset_builder = dataset_builder
        self.build_lock = build_lock or threading.Lock()
        self.simulate = bool(simulate)
        self.sim_seconds = float(sim_seconds)
        self._lock = threading.RLock()
        self._worker = None
        self._thread = None
        self._last_error = ""
        self._connected_at = ""
        self._auto_resume()

    # ------------------------------------------------------------ 本地状态
    def _read_state(self) -> dict:
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("server") and data.get("token"):
                return data
        except Exception:
            pass
        return {}

    def _worker_count(self) -> int:
        thread = self._thread
        return 1 if (thread is not None and thread.is_alive()) else 0

    def _make_worker(self, server: str, name: str, pair_code: str = "") -> YoloTrainWorker:
        return YoloTrainWorker(
            server=server,
            name=name,
            work_dir=self.work_dir,
            pair_code=pair_code,
            simulate=self.simulate,
            sim_seconds=self.sim_seconds,
            poll_wait=15.0,
            heartbeat_interval=5.0,
            dataset_builder=self.dataset_builder,
            build_lock=self.build_lock,
        )

    def _spawn(self, worker: YoloTrainWorker) -> None:
        thread = threading.Thread(target=self._run_worker, args=(worker,), daemon=True, name="yolo-remote-worker")
        self._thread = thread
        thread.start()

    def _run_worker(self, worker: YoloTrainWorker) -> None:
        rc = 0
        try:
            rc = worker.run_forever()
        except Exception as exc:  # 防御性兜底：轮询线程异常退出时让状态可见
            worker.last_error = str(exc) or worker.last_error
        with self._lock:
            if self._worker is worker:
                self._worker = None
                self._thread = None
                if rc == 2 or not worker.token:
                    self._last_error = worker.last_error or "训练节点凭证已失效，请重新配对连接"
                else:
                    self._last_error = worker.last_error or ""

    def _auto_resume(self) -> None:
        state = self._read_state()
        if not state:
            return
        try:
            server = _normalize_server(str(state.get("server") or ""))
            name = str(state.get("name") or socket.gethostname())
            worker = self._make_worker(server, name)
            worker.worker_id = str(state.get("worker_id") or "")
            worker.token = str(state.get("token") or "")
            worker.client.token = worker.token
            self._worker = worker
            self._connected_at = ""
            self._spawn(worker)
        except Exception as exc:
            self._last_error = f"恢复上次连接失败：{exc}"

    # ------------------------------------------------------------ 对外操作
    def connect(self, server: str, code: str, name: str) -> dict:
        with self._lock:
            if self._worker is not None and self._worker.token:
                raise RemoteBridgeError("已连接远程训练服务，如需更换服务器或重新配对请先断开连接", 400)
            base = _normalize_server(server)
            normalized = re.sub(r"[^A-Z0-9]", "", str(code or "").strip().upper())
            if not normalized:
                raise RemoteBridgeError("请填写配对码（在 Collaboration 管理端「远程训练」页生成「训练节点」配对码）")
            node_name = (name or "").strip()[:64] or (socket.gethostname() + " 训练节点")[:64]
            # 清理可能残留的失效凭证，避免 Worker 初始化时误加载旧 token
            try:
                self.state_file.unlink(missing_ok=True)
            except OSError:
                pass
            worker = self._make_worker(base, node_name, normalized)
            try:
                worker.register()
            except AuthError as exc:
                message = str(exc) or "配对码无效、已使用或已过期"
                raise RemoteBridgeError(message, 400)
            except RemoteCallError as exc:
                raise RemoteBridgeError(str(exc), 400)
            except (urllib.error.URLError, OSError, TimeoutError, socket.timeout) as exc:
                raise RemoteBridgeError(_friendly_net_error(exc), 502)
            except ValueError as exc:
                raise RemoteBridgeError(str(exc), 400)
            except Exception as exc:
                raise RemoteBridgeError("连接失败：" + (str(exc) or repr(exc)), 502)
            self._last_error = ""
            self._connected_at = time.strftime("%Y-%m-%dT%H:%M:%S")
            self._worker = worker
            self._spawn(worker)
            return self.status()

    def disconnect(self) -> dict:
        with self._lock:
            worker = self._worker
            if worker is None:
                try:
                    self.state_file.unlink(missing_ok=True)
                except OSError:
                    pass
                return {"ok": True, "was_connected": False, "revoked": False, "revoke_error": ""}
            self._worker = None
            self._thread = None
            self._last_error = ""
            token = worker.token
            server = worker.server
            try:
                worker.stop()
            except Exception:
                pass
            revoked = False
            revoke_error = ""
            if token and server:
                try:
                    client = ApiClient(server)
                    client.token = token
                    client._request("POST", "/api/remote/worker/revoke", {}, timeout=10)
                    revoked = True
                except Exception as exc:
                    revoke_error = str(exc)
            try:
                worker._clear_state()
            except Exception:
                pass
            try:
                self.state_file.unlink(missing_ok=True)
            except OSError:
                pass
            return {"ok": True, "was_connected": True, "revoked": revoked, "revoke_error": revoke_error}

    # ------------------------------------------------------------ 状态与最近任务
    def _progress_of(self, job_dir: Path) -> dict:
        job_id = job_dir.name
        prog = {}
        try:
            raw = (job_dir / "progress.json").read_text(encoding="utf-8")
            if raw.strip():
                prog = json.loads(raw)
        except Exception:
            prog = {}
        state = str(prog.get("state") or ("running" if job_dir.exists() else "idle"))
        try:
            percent = max(0.0, min(100.0, float(prog.get("percent") or 0)))
        except Exception:
            percent = 0.0
        try:
            epoch = int(prog.get("epoch") or 0)
        except Exception:
            epoch = 0
        try:
            epochs = int(prog.get("epochs") or 0)
        except Exception:
            epochs = 0
        try:
            ts = (job_dir / "progress.json").stat().st_mtime
        except OSError:
            ts = job_dir.stat().st_mtime
        return {
            "id": job_id,
            "status": state,
            "percent": round(percent, 2),
            "epoch": epoch,
            "epochs": epochs,
            "message": str(prog.get("message") or ""),
            "error": str(prog.get("message") or "") if state == "error" else "",
            "metrics": prog.get("metrics") or None,
            "result": prog.get("result") or None,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)),
        }

    def recent_jobs(self, limit: int = 8) -> list:
        root = self.work_dir / "jobs"
        if not root.is_dir():
            return []
        dirs = []
        for p in root.iterdir():
            if p.is_dir() and JOB_ID_RE.match(p.name):
                try:
                    dirs.append((p.stat().st_mtime, p))
                except OSError:
                    pass
        dirs.sort(key=lambda item: item[0], reverse=True)
        current = ""
        with self._lock:
            if self._worker is not None:
                current = getattr(self._worker, "current_job", "") or ""
        if current:
            dirs.sort(key=lambda item: (item[1].name == current, item[0]), reverse=True)
        return [self._progress_of(p) for _, p in dirs[:limit]]

    def status(self) -> dict:
        with self._lock:
            worker = self._worker
            thread = self._thread
            last_error = self._last_error
        state = self._read_state()
        jobs = self.recent_jobs()
        running = None
        current_job = ""
        if worker is not None and worker.token:
            current_job = getattr(worker, "current_job", "") or ""
            if current_job:
                job_dir = self.work_dir / "jobs" / current_job
                if job_dir.is_dir():
                    running = self._progress_of(job_dir)
            return {
                "connected": True,
                "mode": "worker",
                "server": worker.server,
                "name": worker.name,
                "worker_id": worker.worker_id,
                "connected_at": self._connected_at or state.get("created_at") or "",
                "thread_alive": bool(thread is not None and thread.is_alive()),
                "server_ok": True,
                "simulate": self.simulate,
                "current_job": current_job,
                "running_job": running,
                "jobs": jobs,
                "last_error": getattr(worker, "last_error", "") or "",
                "error": "",
            }
        return {
            "connected": False,
            "mode": "worker",
            "server": state.get("server", ""),
            "name": state.get("name", ""),
            "worker_id": state.get("worker_id", ""),
            "connected_at": "",
            "thread_alive": False,
            "server_ok": False,
            "simulate": self.simulate,
            "current_job": "",
            "running_job": None,
            "jobs": jobs,
            "last_error": last_error,
            "error": last_error,
        }
