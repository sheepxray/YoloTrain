# -*- coding: utf-8 -*-
"""远程训练节点（worker）。

只发起出站 HTTP(S) 长连接：
  1. 用一次性配对码 POST /api/remote/worker/register 换取独立 Bearer 凭证（只保存摘要到服务端）；
  2. GET /api/remote/worker/poll?wait=15 长轮询领取训练任务；
  3. 下载数据集（校验 SHA-256 与大小、安全解压）、启动 remote_trainer 子进程；
  4. 训练期间 POST /api/remote/worker/jobs/<id>/status 回传进度，心跳中获取取消指令；
  5. 结束后回传 done/error/cancelled。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

try:  # 作为包导入（YoloTrain / 独立服务）
    from .resources import ResourceMonitor
except ImportError:  # 直接以脚本方式运行 remote_training/worker.py
    from resources import ResourceMonitor

VERSION = "1.0.0"
JOB_ID_RE = re.compile(r"^rt_[0-9a-f]{16}$")
DEFAULT_SERVER = "https://relaydsh.sadcgame.top/collaboration"
TRAINER_SCRIPT = Path(__file__).resolve().with_name("remote_trainer.py")
MAX_DOWNLOAD_BYTES = 4 * 1024 * 1024 * 1024


class AuthError(Exception):
    """凭证被吊销或无效。"""


class RemoteCallError(Exception):
    """服务端返回业务错误。"""


class ApiClient:
    def __init__(self, base_url: str):
        self.base_url = (base_url or "").strip().rstrip("/")
        if not re.match(r"^https?://", self.base_url):
            raise ValueError("服务器地址需以 http:// 或 https:// 开头")
        self.token = ""

    def _request(self, method: str, path: str, payload: dict | None = None, timeout: float = 30.0):
        url = self.base_url + path
        data = None
        headers = {"Accept": "application/json", "User-Agent": "yolo-remote-training/" + VERSION}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                return resp.status, json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception:
                body = {}
            message = body.get("error") or f"服务端返回 HTTP {exc.code}"
            if exc.code in (401, 403):
                raise AuthError(message)
            raise RemoteCallError(message)

    def register(self, pair_code: str, name: str, capabilities: dict | None = None) -> dict:
        body = {
            "code": pair_code,
            "name": name,
            "hostname": socket.gethostname(),
            "version": VERSION,
            "capabilities": capabilities if isinstance(capabilities, dict) else detect_capabilities(),
        }
        _, data = self._request("POST", "/api/remote/worker/register", body, timeout=30)
        return data

    def poll(self, wait: float) -> dict:
        _, data = self._request("GET", f"/api/remote/worker/poll?wait={int(wait)}", None, timeout=wait + 25)
        return data

    def heartbeat(self, job_id: str = "", resources: dict | None = None) -> dict:
        body = {"job_id": job_id}
        if isinstance(resources, dict):
            body["resources"] = resources
        _, data = self._request("POST", "/api/remote/worker/heartbeat", body, timeout=15)
        return data

    def post_status(self, job_id: str, payload: dict) -> dict:
        _, data = self._request("POST", f"/api/remote/worker/jobs/{job_id}/status", payload, timeout=30)
        return data

    def download_dataset(self, job_id: str, dest: Path, max_bytes: int = MAX_DOWNLOAD_BYTES) -> None:
        url = self.base_url + f"/api/remote/worker/jobs/{job_id}/dataset"
        headers = {"User-Agent": "yolo-remote-training/" + VERSION}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as fh:
                total = 0
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise RemoteCallError("数据集文件超过大小限制")
                    fh.write(chunk)
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise AuthError("凭证无效或已吊销")
            try:
                body = json.loads(exc.read().decode("utf-8") or "{}")
                message = body.get("error") or f"下载数据集失败（HTTP {exc.code}）"
            except Exception:
                message = f"下载数据集失败（HTTP {exc.code}）"
            raise RemoteCallError(message)


def detect_capabilities() -> dict:
    caps = {"platform": platform.system(), "python": platform.python_version(), "trainer": "ultralytics", "gpu": "", "cuda": False}
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            out = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=5)
            if out.returncode == 0 and out.stdout.strip():
                caps["gpu"] = out.stdout.strip().splitlines()[0].strip()[:80]
                caps["cuda"] = True
        except Exception:
            pass
    return caps


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename
            if not name or "\\" in name or "\x00" in name:
                raise RemoteCallError("数据集压缩包包含非法路径")
            target = (dest / name).resolve()
            if target != dest and dest not in target.parents:
                raise RemoteCallError("数据集压缩包包含越界路径")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)


def rewrite_data_yaml(dataset_dir: Path) -> Path:
    """把 data.yaml 中的 path 改写为本机解压目录，避免沿用标注站的本地路径。"""
    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.is_file():
        raise RemoteCallError("数据集缺少 data.yaml")
    text = yaml_path.read_text(encoding="utf-8")
    root = dataset_dir.resolve().as_posix()
    line = "path: " + root
    if re.search(r"(?m)^path\s*:", text):
        text = re.sub(r"(?m)^path\s*:.*$", lambda _m: line, text, count=1)
    else:
        text = line + "\n" + text
    yaml_path.write_text(text, encoding="utf-8")
    return yaml_path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def terminate_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=15)
        else:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


class RemoteWorker:
    def __init__(self, server: str, name: str, work_dir: Path, pair_code: str = "", simulate: bool = False,
                 sim_seconds: float = 6.0, poll_wait: float = 15.0, heartbeat_interval: float = 5.0,
                 python: str | None = None, weights_dir: str = "", trainer_script: Path | None = None,
                 on_event=None, resource_monitor: ResourceMonitor | None = None):
        self.client = ApiClient(server)
        self.server = self.client.base_url
        self.name = (name or socket.gethostname())[:64]
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.pair_code = (pair_code or "").strip()
        self.simulate = simulate
        self.sim_seconds = sim_seconds
        self.poll_wait = poll_wait
        self.heartbeat_interval = heartbeat_interval
        self.python = python or sys.executable
        self.weights_dir = weights_dir
        self.trainer_script = trainer_script or TRAINER_SCRIPT
        self.on_event = on_event
        # 资源监控采样器：心跳时附带 CPU / 内存 / GPU 显存快照
        self.resource_monitor = resource_monitor
        self.state_file = self.work_dir / "worker_state.json"
        self.worker_id = ""
        self.token = ""
        self.registered = False
        self.last_poll_at = 0.0
        self.last_error = ""
        self.current_job = ""
        self.jobs_done = 0
        self.jobs_error = 0
        # 子类可追加能力标记（如 YoloTrain 训练端的 local_dataset=True），注册时合并进 capabilities。
        self.extra_capabilities: dict = {}
        self._stop = threading.Event()
        self._load_state()

    # ------------------------------------------------------------ 状态持久化
    def _load_state(self) -> None:
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
        except Exception:
            return
        if data.get("server") == self.server and data.get("token"):
            self.worker_id = str(data.get("worker_id") or "")
            self.token = str(data.get("token") or "")
            self.client.token = self.token

    def _save_state(self) -> None:
        try:
            self.state_file.write_text(json.dumps({
                "server": self.server, "worker_id": self.worker_id, "token": self.token, "name": self.name,
            }, ensure_ascii=False), encoding="utf-8")
            try:
                os.chmod(self.state_file, 0o600)
            except OSError:
                pass
        except OSError as exc:
            self._log(f"保存节点凭证失败：{exc}")

    def _clear_state(self) -> None:
        self.worker_id = ""
        self.token = ""
        self.client.token = ""
        self.registered = False
        try:
            self.state_file.unlink(missing_ok=True)
        except OSError:
            pass

    def _log(self, message: str) -> None:
        line = time.strftime("%H:%M:%S") + " " + message
        print("[remote-worker] " + line, flush=True)
        if self.on_event:
            try:
                self.on_event(line)
            except Exception:
                pass

    # ------------------------------------------------------------ 注册
    def register(self) -> None:
        if not self.pair_code:
            raise AuthError("没有可用的节点凭证，且未提供配对码")
        capabilities = detect_capabilities()
        capabilities.update(self.extra_capabilities or {})
        data = self.client.register(self.pair_code, self.name, capabilities=capabilities)
        self.worker_id = data["worker_id"]
        self.token = data["token"]
        self.client.token = self.token
        self.registered = True
        self.pair_code = ""
        self._save_state()
        self._log(f"注册成功，节点 ID：{self.worker_id}")

    # ------------------------------------------------------------ 资源监控
    def collect_resources(self) -> dict | None:
        """采集本机资源快照；失败时返回 None（不影响心跳）。"""
        try:
            if self.resource_monitor is None:
                self.resource_monitor = ResourceMonitor()
            snapshot = self.resource_monitor.sample()
            return snapshot if isinstance(snapshot, dict) else None
        except Exception as exc:
            self.last_error = f"资源采样失败：{exc}"
            return None

    # ------------------------------------------------------------ 任务执行
    def _post_status(self, job_id: str, payload: dict) -> dict:
        return self.client.post_status(job_id, payload)

    def handle_job(self, job: dict) -> None:
        job_id = str(job.get("id") or "")
        if not JOB_ID_RE.match(job_id):
            self._log(f"忽略非法任务 ID：{job_id[:40]}")
            return
        params = job.get("params") or {}
        epochs = int(params.get("epochs") or job.get("epochs") or 1)
        self.current_job = job_id
        self._log(f"领取任务 {job_id}：model={params.get('model')} epochs={epochs} imgsz={params.get('imgsz')} batch={params.get('batch')} device={params.get('device')}")
        job_dir = self.work_dir / "jobs" / job_id
        dataset_dir = job_dir / "dataset"
        zip_path = job_dir / "dataset.zip"
        try:
            if job_dir.exists():
                shutil.rmtree(job_dir, ignore_errors=True)
            job_dir.mkdir(parents=True, exist_ok=True)
            self._download(job, job_id, zip_path)
            try:
                safe_extract_zip(zip_path, dataset_dir)
                data_yaml = rewrite_data_yaml(dataset_dir)
            except RemoteCallError:
                raise
            except Exception as exc:
                raise RemoteCallError(f"数据集解压失败：{exc}")
            self._run_training(job_id, job_dir, data_yaml, params, epochs)
        except AuthError:
            raise
        except RemoteCallError as exc:
            self._fail_job(job_id, str(exc))
        except Exception as exc:
            self._fail_job(job_id, f"节点内部错误：{exc}")
        finally:
            self.current_job = ""
            try:
                zip_path.unlink(missing_ok=True)
            except OSError:
                pass
            try:
                shutil.rmtree(dataset_dir, ignore_errors=True)
            except OSError:
                pass

    def _download(self, job: dict, job_id: str, zip_path: Path) -> None:
        try:
            self.client.download_dataset(job_id, zip_path)
        except RemoteCallError:
            raise
        except AuthError:
            raise
        except Exception as exc:
            raise RemoteCallError(f"数据集下载失败：{exc}")
        expected_size = int(job.get("dataset_size") or 0)
        if expected_size and zip_path.stat().st_size != expected_size:
            raise RemoteCallError("数据集大小校验失败")
        expected_sha = str(job.get("dataset_sha256") or "")
        if expected_sha and sha256_file(zip_path) != expected_sha:
            raise RemoteCallError("数据集 SHA-256 校验失败")

    def _fail_job(self, job_id: str, message: str) -> None:
        self.jobs_error += 1
        self.last_error = message
        self._log(f"任务 {job_id} 失败：{message}")
        try:
            self._post_status(job_id, {"status": "error", "error": message[:600]})
        except AuthError:
            raise
        except Exception as exc:
            self._log(f"回传失败状态未成功：{exc}")

    def _run_training(self, job_id: str, job_dir: Path, data_yaml: Path, params: dict, epochs: int) -> None:
        cmd = [
            self.python, str(self.trainer_script),
            "--data", str(data_yaml),
            "--epochs", str(epochs),
            "--imgsz", str(int(params.get("imgsz") or 640)),
            "--batch", str(int(params.get("batch") or 16)),
            "--device", str(params.get("device") or "0"),
            "--model", str(params.get("model") or "yolo26n.pt"),
            "--job-dir", str(job_dir),
            "--name", job_id,
        ]
        if self.weights_dir:
            cmd += ["--weights-dir", self.weights_dir]
        if self.simulate:
            cmd += ["--simulate", "--sim-seconds", str(self.sim_seconds)]
        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")
        log_file = open(job_dir / "train.log", "ab")
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        try:
            proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    env=env, creationflags=creationflags)
        except OSError as exc:
            log_file.close()
            raise RemoteCallError(f"无法启动训练子进程：{exc}")

        prog_path = job_dir / "progress.json"
        last_report = 0.0
        last_signature = None
        last_heartbeat = time.monotonic()
        terminal_sent = False
        try:
            # 初始状态
            resp = self._post_status(job_id, {"status": "running", "percent": 0, "epoch": 0, "epochs": epochs,
                                              "message": "节点已启动训练"})
            if resp.get("cancel_requested") or resp.get("already_terminal"):
                terminate_process(proc)
                if not resp.get("already_terminal"):
                    self._post_status(job_id, {"status": "cancelled", "message": "训练已取消"})
                return
            while True:
                if self._stop.is_set():
                    terminate_process(proc)
                    self._post_status(job_id, {"status": "cancelled", "message": "节点服务正在停止"})
                    terminal_sent = True
                    return
                time.sleep(0.3)
                now = time.monotonic()
                progress = None
                try:
                    raw = prog_path.read_text(encoding="utf-8")
                    if raw.strip():
                        progress = json.loads(raw)
                except Exception:
                    progress = None

                # 心跳与取消轮询
                if now - last_heartbeat >= self.heartbeat_interval:
                    last_heartbeat = now
                    try:
                        hb = self.client.heartbeat(job_id, self.collect_resources())
                    except AuthError:
                        raise
                    except Exception:
                        hb = {}
                    if hb.get("cancel_requested"):
                        terminate_process(proc)
                        self._post_status(job_id, {"status": "cancelled", "message": "已按请求取消训练"})
                        self._log(f"任务 {job_id} 已取消")
                        terminal_sent = True
                        return

                state = (progress or {}).get("state")
                if state in ("running", "done") or state in ("starting", "error"):
                    if state == "done":
                        result = progress.get("result") or {}
                        metrics = progress.get("metrics") or {}
                        resp = self._post_status(job_id, {"status": "done", "result": result, "metrics": metrics,
                                                          "message": progress.get("message") or "训练完成"})
                        if not resp.get("already_terminal"):
                            self.jobs_done += 1
                        self._log(f"任务 {job_id} 完成：{result.get('best_weights') or result.get('best') or ''}")
                        terminal_sent = True
                        return
                    if state == "error":
                        message = str(progress.get("message") or "训练失败")
                        self._post_status(job_id, {"status": "error", "error": message[:600]})
                        self.jobs_error += 1
                        self.last_error = message
                        self._log(f"任务 {job_id} 训练失败：{message}")
                        terminal_sent = True
                        return
                    percent = float(progress.get("percent") or 0)
                    epoch = int(progress.get("epoch") or 0)
                    total = int(progress.get("epochs") or epochs)
                    message = str(progress.get("message") or "")
                    signature = (epoch, message, round(percent, 1))
                    if signature != last_signature and now - last_report >= 0.2:
                        last_signature = signature
                        last_report = now
                        payload = {"status": "running", "percent": max(0.0, min(100.0, percent)), "epoch": epoch,
                                   "epochs": total, "message": message}
                        if progress.get("metrics"):
                            payload["metrics"] = {k: v for k, v in progress["metrics"].items() if isinstance(v, (int, float))}
                        resp = self._post_status(job_id, payload)
                        if resp.get("already_terminal"):
                            terminate_process(proc)
                            return
                        if resp.get("cancel_requested"):
                            terminate_process(proc)
                            self._post_status(job_id, {"status": "cancelled", "message": "已按请求取消训练"})
                            self._log(f"任务 {job_id} 已取消")
                            terminal_sent = True
                            return

                rc = proc.poll()
                if rc is not None:
                    # 进程已退出：再读一次进度，避免错过最后一刻写入的终态
                    try:
                        progress = json.loads(prog_path.read_text(encoding="utf-8"))
                    except Exception:
                        progress = progress or {}
                    state = progress.get("state")
                    if state == "done":
                        result = progress.get("result") or {}
                        self._post_status(job_id, {"status": "done", "result": result,
                                                   "metrics": progress.get("metrics") or {},
                                                   "message": progress.get("message") or "训练完成"})
                        self.jobs_done += 1
                        terminal_sent = True
                        return
                    message = str(progress.get("message") or "") if state == "error" else ""
                    if not message:
                        tail = ""
                        try:
                            with open(job_dir / "train.log", "rb") as fh:
                                fh.seek(0, os.SEEK_END)
                                size = fh.tell()
                                fh.seek(max(0, size - 1500))
                                tail = fh.read().decode("utf-8", "replace").strip()
                        except OSError:
                            tail = ""
                        message = f"训练进程异常退出（退出码 {rc}）" + (("：" + tail[-300:]) if tail else "")
                    self._post_status(job_id, {"status": "error", "error": message[:600]})
                    self.jobs_error += 1
                    self.last_error = message[:600]
                    self._log(f"任务 {job_id} 异常：{message[:200]}")
                    terminal_sent = True
                    return
        finally:
            try:
                log_file.close()
            except Exception:
                pass
            if not terminal_sent and proc.poll() is None:
                terminate_process(proc)

    # ------------------------------------------------------------ 主循环
    def stop(self) -> None:
        self._stop.set()

    def run_forever(self) -> int:
        backoff = 1.0
        self._log(f"启动，目标服务器：{self.server}")
        while not self._stop.is_set():
            try:
                if not self.client.token:
                    self.register()
                self.last_poll_at = time.time()
                data = self.client.poll(self.poll_wait)
                backoff = 1.0
                if data.get("type") == "job" and isinstance(data.get("job"), dict):
                    self.handle_job(data["job"])
                elif data.get("type") == "idle":
                    # 长轮询自身会刷新服务端心跳；再做一次轻量心跳确认凭证仍有效
                    try:
                        self.client.heartbeat("", self.collect_resources())
                    except AuthError:
                        raise
                    except Exception:
                        pass
                continue
            except AuthError as exc:
                self.last_error = str(exc)
                if self.client.token and not self.registered and self.pair_code:
                    pass
                self._log(f"凭证校验失败：{exc}")
                self._clear_state()
                return 2
            except RemoteCallError as exc:
                self.last_error = str(exc)
                self._log(f"服务端拒绝请求：{exc}")
                time.sleep(min(backoff, 10.0))
                backoff = min(backoff * 2, 10.0)
                try:
                    self.client.heartbeat("", self.collect_resources()) if self.client.token else None
                except AuthError:
                    self._clear_state()
                    return 2
                except Exception:
                    pass
            except Exception as exc:
                self.last_error = str(exc)
                self._log(f"连接异常：{exc}（{backoff:.0f}s 后重试）")
                time.sleep(backoff)
                backoff = min(backoff * 2, 10.0)
        return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="YOLO 远程训练节点（出站长轮询）")
    ap.add_argument("--server", default=os.environ.get("YOLO_REMOTE_SERVER", DEFAULT_SERVER), help="Collaboration 服务地址（含 /collaboration）")
    ap.add_argument("--pair-code", default=os.environ.get("YOLO_REMOTE_PAIR_CODE", ""), help="管理员生成的一次性节点配对码")
    ap.add_argument("--name", default=os.environ.get("YOLO_REMOTE_WORKER_NAME", "") or socket.gethostname(), help="节点显示名称")
    ap.add_argument("--work-dir", default=os.environ.get("YOLO_REMOTE_WORK_DIR", "remote_training/work"), help="节点工作目录（保存凭证、任务、权重）")
    ap.add_argument("--simulate", action="store_true", help="模拟训练进度（不启动真实 YOLO，用于联调）")
    ap.add_argument("--sim-seconds", type=float, default=6.0, help="模拟训练总时长（秒）")
    ap.add_argument("--poll-wait", type=float, default=15.0, help="长轮询挂起秒数（服务端上限 25）")
    ap.add_argument("--heartbeat-interval", type=float, default=5.0, help="训练中心跳间隔（秒）")
    ap.add_argument("--weights-dir", default="", help="本地模型权重目录（离线训练时放置 yolo26n.pt 等）")
    ap.add_argument("--once", action="store_true", help="仅注册并做一次 poll 检查后退出（部署自检）")
    args = ap.parse_args(argv)

    worker = RemoteWorker(
        server=args.server, name=args.name, work_dir=Path(args.work_dir), pair_code=args.pair_code,
        simulate=args.simulate, sim_seconds=args.sim_seconds, poll_wait=args.poll_wait,
        heartbeat_interval=args.heartbeat_interval, weights_dir=args.weights_dir,
    )
    if args.once:
        try:
            if not worker.client.token:
                worker.register()
            data = worker.client.poll(0)
            print(json.dumps({"ok": True, "worker_id": worker.worker_id, "poll": data}, ensure_ascii=False))
            return 0
        except AuthError as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
            return 2
        except (RemoteCallError, ValueError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
            return 1
    try:
        return worker.run_forever()
    except KeyboardInterrupt:
        worker.stop()
        return 0


if __name__ == "__main__":
    sys.exit(main())
