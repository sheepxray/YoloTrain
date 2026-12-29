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
import random
import re
import shutil
import signal
import socket
import ssl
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
    from .model_release import (
        DEFAULT_REPO,
        build_manifest,
        clean_error,
        model_asset,
        publish_model_release,
    )
except ImportError:  # 直接以脚本方式运行 remote_training/worker.py
    from resources import ResourceMonitor
    from model_release import (
        DEFAULT_REPO,
        build_manifest,
        clean_error,
        model_asset,
        publish_model_release,
    )

VERSION = "1.1.0"
JOB_ID_RE = re.compile(r"^rt_[0-9a-f]{16}$")
DEFAULT_SERVER = "https://dx.frp-run.com:17871/collaboration"
TRAINER_SCRIPT = Path(__file__).resolve().with_name("remote_trainer.py")
MAX_DOWNLOAD_BYTES = 4 * 1024 * 1024 * 1024
SAKURA_FRP_TLS_HOST_SUFFIXES = (".frp-run.com", ".frp-six.com")


def _ssl_context_for(base_url: str):
    """HTTPS 证书校验策略。

    SakuraFrp 的自动 HTTPS 使用节点动态生成的自签证书，因此只对 SakuraFrp 隧道域名
    放行自签证书；其他域名保持 Python 默认的严格证书校验。可通过
    ``YOLO_REMOTE_CA_FILE`` 指定可信 CA 证书，或用 ``YOLO_REMOTE_TLS_INSECURE=1``
    显式跳过任意域名的证书校验。
    """
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme != "https":
        return None
    cafile = (os.environ.get("YOLO_REMOTE_CA_FILE") or "").strip()
    if cafile:
        if not Path(cafile).is_file():
            raise ValueError("YOLO_REMOTE_CA_FILE 指向的证书文件不存在：" + cafile)
        return ssl.create_default_context(cafile=cafile)
    if (os.environ.get("YOLO_REMOTE_TLS_INSECURE") or "").strip().lower() in {"1", "true", "yes", "on"}:
        return ssl._create_unverified_context()
    host = (parsed.hostname or "").lower()
    if any(host.endswith(suffix) for suffix in SAKURA_FRP_TLS_HOST_SUFFIXES):
        # 仅跳过 SakuraFrp 自动 HTTPS 的自签证书校验，握手仍使用 TLS。
        return ssl._create_unverified_context()
    return None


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
        self.ssl_context = _ssl_context_for(self.base_url)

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
            with urllib.request.urlopen(req, timeout=timeout, context=self.ssl_context) as resp:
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

    def heartbeat(self, job_id: str = "", resources: dict | None = None,
                  capabilities: dict | None = None) -> dict:
        body = {"job_id": job_id}
        if isinstance(resources, dict):
            body["resources"] = resources
        if isinstance(capabilities, dict):
            body["capabilities"] = capabilities
        _, data = self._request("POST", "/api/remote/worker/heartbeat", body, timeout=15)
        return data

    def post_status(self, job_id: str, payload: dict) -> dict:
        _, data = self._request("POST", f"/api/remote/worker/jobs/{job_id}/status", payload, timeout=30)
        return data

    def cancel_check(self, job_id: str) -> dict:
        """轻量取消检查：训练循环里高频调用，检测到取消后立即强杀子进程。"""
        _, data = self._request("GET", f"/api/remote/worker/jobs/{job_id}/cancel-check", None, timeout=10)
        return data

    def download_dataset(self, job_id: str, dest: Path, max_bytes: int = MAX_DOWNLOAD_BYTES) -> None:
        url = self.base_url + f"/api/remote/worker/jobs/{job_id}/dataset"
        headers = {"User-Agent": "yolo-remote-training/" + VERSION}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=120, context=self.ssl_context) as resp, open(dest, "wb") as fh:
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

    def upload_model(self, job_id: str, path: Path, sha256: str, size: int,
                     max_bytes: int = 2 * 1024 * 1024 * 1024) -> dict:
        """训练端直传失败时，把已经生成的模型权重回传到 Collaboration 服务端。"""
        url = self.base_url + f"/api/remote/worker/jobs/{job_id}/model"
        headers = {
            "User-Agent": "yolo-remote-training/" + VERSION,
            "Content-Type": "application/octet-stream",
            "Content-Length": str(int(size)),
            "X-Model-Sha256": sha256,
            "X-Model-Size": str(int(size)),
        }
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        sent = 0
        with open(path, "rb") as fh:
            try:
                req = urllib.request.Request(url, data=fh, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=600, context=self.ssl_context) as resp:
                    raw = resp.read()
                    return json.loads(raw.decode("utf-8")) if raw else {}
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    raise AuthError("凭证无效或已吊销")
                try:
                    body = json.loads(exc.read().decode("utf-8") or "{}")
                    message = body.get("error") or f"上传模型失败（HTTP {exc.code}）"
                except Exception:
                    message = f"上传模型失败（HTTP {exc.code}）"
                raise RemoteCallError(message)
            except RemoteCallError:
                raise
            except Exception as exc:
                raise RemoteCallError(f"上传模型到 Collaboration 服务端失败：{exc}")


def detect_capabilities() -> dict:
    caps = {"platform": platform.system(), "python": platform.python_version(), "trainer": "ultralytics",
            "gpu": "", "cuda": False, "auto_best": True}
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


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _read_yolo_class_names(dataset_dir: Path, label_files: list[Path]) -> list[str]:
    classes: list[str] = []
    json_path = dataset_dir / "classes.json"
    if json_path.is_file():
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            raise RemoteCallError(f"classes.json 解析失败：{exc}")
        raw = payload.get("classes") if isinstance(payload, dict) else payload
        if isinstance(raw, list):
            classes = [str(item).strip() for item in raw]
    if not classes:
        txt_path = dataset_dir / "classes.txt"
        if txt_path.is_file():
            try:
                lines = txt_path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
            except OSError as exc:
                raise RemoteCallError(f"classes.txt 读取失败：{exc}")
            classes = [line.strip() for line in lines if line.strip()]
    max_id = -1
    for label_file in label_files:
        try:
            text = label_file.read_text(encoding="utf-8-sig", errors="replace")
        except OSError as exc:
            raise RemoteCallError(f"标签文件读取失败：{label_file.name}：{exc}")
        for line in text.splitlines():
            parts = line.split()
            if not parts:
                continue
            try:
                class_id = int(float(parts[0]))
            except ValueError:
                continue
            if class_id >= 0:
                max_id = max(max_id, class_id)
    if classes:
        classes = [name or f"class_{index}" for index, name in enumerate(classes)]
        if max_id >= len(classes):
            raise RemoteCallError(f"标签类别 id {max_id} 超出 classes 定义（共 {len(classes)} 类）")
    elif max_id >= 0:
        classes = [f"class_{index}" for index in range(max_id + 1)]
    else:
        raise RemoteCallError("数据集标签为空，无法生成 data.yaml")
    return classes


def _write_dataset_yaml(dataset_dir: Path, classes: list[str]) -> Path:
    yaml_path = dataset_dir / "data.yaml"
    lines = [
        "path: " + dataset_dir.resolve().as_posix(),
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    for index, name in enumerate(classes):
        lines.append(f"  {index}: " + "'" + str(name).replace("'", "''") + "'")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def synthesize_data_yaml(dataset_dir: Path, val_ratio: float = 0.15, seed: int = 42) -> Path:
    """标注站导出的包只有 images/ + labels/ 时，自动切分并生成 data.yaml。"""
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise RemoteCallError("数据集缺少 data.yaml，且缺少 images/ 或 labels/ 目录")
    train_images = images_dir / "train"
    val_images = images_dir / "val"
    split_layout = (
        train_images.is_dir()
        and val_images.is_dir()
        and any(p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES for p in train_images.iterdir())
        and any(p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES for p in val_images.iterdir())
    )
    label_files = sorted(p for p in labels_dir.rglob("*.txt") if p.is_file())
    classes = _read_yolo_class_names(dataset_dir, label_files)
    if split_layout:
        return _write_dataset_yaml(dataset_dir, classes)
    flat_images = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    pairs = []
    for image in flat_images:
        label = labels_dir / (image.stem + ".txt")
        if label.is_file():
            pairs.append((image, label))
    if len(pairs) < 2:
        raise RemoteCallError("数据集至少需要 2 张带标签的图片，才能自动切分训练集/验证集")
    random.Random(seed).shuffle(pairs)
    ratio = min(0.5, max(0.05, float(val_ratio or 0.15)))
    n_val = max(1, int(round(len(pairs) * ratio)))
    n_val = min(n_val, len(pairs) - 1)
    for split, items in (("val", pairs[:n_val]), ("train", pairs[n_val:])):
        image_out = images_dir / split
        label_out = labels_dir / split
        image_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)
        for image, label in items:
            shutil.move(str(image), str(image_out / image.name))
            shutil.move(str(label), str(label_out / label.name))
    return _write_dataset_yaml(dataset_dir, classes)


def prepare_data_yaml(dataset_dir: Path, val_ratio: float = 0.15) -> Path:
    if (dataset_dir / "data.yaml").is_file():
        return rewrite_data_yaml(dataset_dir)
    return synthesize_data_yaml(dataset_dir, val_ratio=val_ratio)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.TerminateJobObject.restype = wintypes.BOOL
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    _JobObjectExtendedLimitInformation = 9


# Windows 上用 Job Object 把训练器及其所有后代（DataLoader 等）绑定成一组：
# 即使训练器主进程已经崩溃退出，仍能一次性杀掉残留的后代进程。
_PROC_GUARDS: dict[int, object] = {}
_PROC_GUARDS_LOCK = threading.Lock()


def _attach_process_guard(proc: subprocess.Popen) -> None:
    if os.name != "nt":
        return
    try:
        handle = _kernel32.CreateJobObjectW(None, None)
        if not handle:
            return
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not _kernel32.SetInformationJobObject(
            handle, _JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)
        ):
            _kernel32.CloseHandle(handle)
            return
        proc_handle = int(getattr(proc, "_handle", 0) or 0)
        if not proc_handle or not _kernel32.AssignProcessToJobObject(handle, proc_handle):
            _kernel32.CloseHandle(handle)
            return
        with _PROC_GUARDS_LOCK:
            _PROC_GUARDS[id(proc)] = handle
    except Exception:
        pass


def terminate_process(proc: subprocess.Popen) -> None:
    """立即强制结束训练子进程及其整个进程树（直接强杀，不做优雅等待）。

    训练器（ultralytics）可能拉起 DataLoader / 子进程占用显存，必须按进程树清理，
    否则被取消或失败的任务会残留进程，影响后续任务派发与执行。
    """
    if proc is None:
        return
    if os.name == "nt":
        with _PROC_GUARDS_LOCK:
            guard = _PROC_GUARDS.pop(id(proc), None)
        if guard:
            try:
                # 结束 Job 中所有进程（含主进程退出后残留的后代），并关闭句柄
                _kernel32.TerminateJobObject(guard, 1)
            except Exception:
                pass
            try:
                _kernel32.CloseHandle(guard)
            except Exception:
                pass
        elif proc.poll() is None:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=10, creationflags=creationflags,
                )
            except Exception:
                pass
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=3)
        except Exception:
            pass
        return
    # POSIX：子进程以 start_new_session=True 启动，pgid == pid；直接 SIGKILL 整组
    # （即使主进程已退出，同进程组里的残留子进程仍会被清理）
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
    if proc.poll() is None:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=3)
    except Exception:
        pass


class RemoteWorker:
    def __init__(self, server: str, name: str, work_dir: Path, pair_code: str = "", simulate: bool = False,
                 sim_seconds: float = 6.0, poll_wait: float = 15.0, heartbeat_interval: float = 5.0,
                 python: str | None = None, weights_dir: str = "", trainer_script: Path | None = None,
                 on_event=None, resource_monitor: ResourceMonitor | None = None,
                 github_repo: str = DEFAULT_REPO, github_gh: str = "", github_token_file: str = ""):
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
        # 训练完成后模型发布：先由本机直传 GitHub Release，失败再回传 Collaboration 服务端兜底
        self.github_repo = (
            github_repo or os.environ.get("YOLO_MODEL_RELEASE_REPO") or DEFAULT_REPO
        ).strip() or DEFAULT_REPO
        self.github_gh = (github_gh or os.environ.get("YOLO_GITHUB_GH") or "").strip()
        self.github_token_file = (
            github_token_file or os.environ.get("YOLO_GITHUB_TOKEN_FILE") or ""
        ).strip()
        # 资源监控采样器：心跳时附带 CPU / 内存 / GPU 显存快照
        self.resource_monitor = resource_monitor
        self.state_file = self.work_dir / "worker_state.json"
        self.worker_id = ""
        self.token = ""
        self.registered = False
        self.last_poll_at = 0.0
        self.last_error = ""
        self._connection_error = ""
        self.current_job = ""
        self.jobs_done = 0
        self.jobs_error = 0
        # 子类可追加能力标记（如 YoloTrain 训练端的 local_dataset=True），注册时合并进 capabilities。
        self.extra_capabilities: dict = {}
        self._stop = threading.Event()
        self._proc_lock = threading.Lock()
        self._active_proc: subprocess.Popen | None = None
        self.cancel_check_interval = 1.0
        self._cached_capabilities: dict | None = None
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
    def _capabilities(self) -> dict:
        if self._cached_capabilities is None:
            caps = detect_capabilities()
            caps.update(self.extra_capabilities or {})
            self._cached_capabilities = caps
        return self._cached_capabilities

    def _heartbeat(self, job_id: str = "") -> dict:
        return self.client.heartbeat(job_id, self.collect_resources(), self._capabilities())

    def register(self) -> None:
        if not self.pair_code:
            raise AuthError("没有可用的节点凭证，且未提供配对码")
        data = self.client.register(self.pair_code, self.name, capabilities=self._capabilities())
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

    def _cancel_check(self, job_id: str) -> dict:
        return self.client.cancel_check(job_id)

    def _set_active_proc(self, proc: subprocess.Popen | None) -> None:
        with self._proc_lock:
            self._active_proc = proc

    def kill_active_process(self) -> None:
        """立即强杀当前正在执行的训练子进程（取消 / 断开连接 / 出错时调用）。"""
        with self._proc_lock:
            proc = self._active_proc
        if proc is not None:
            terminate_process(proc)

    def handle_job(self, job: dict) -> None:
        job_id = str(job.get("id") or "")
        if not JOB_ID_RE.match(job_id):
            self._log(f"忽略非法任务 ID：{job_id[:40]}")
            return
        params = job.get("params") or {}
        epochs = int(params.get("epochs") or job.get("epochs") or 1)
        self.current_job = job_id
        self._log(f"领取任务 {job_id}：model={params.get('model')} epochs={epochs} imgsz={params.get('imgsz')} batch={params.get('batch')} device={params.get('device')} auto_best={bool(params.get('auto_best'))}")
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
                data_yaml = prepare_data_yaml(dataset_dir, val_ratio=float(params.get("val_ratio") or 0.15))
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

    # ------------------------------------------------------------ 训练模型发布
    def _gh_executable(self) -> str:
        if self.github_gh:
            return self.github_gh
        found = shutil.which("gh")
        if found:
            return found
        for candidate in (r"C:\Program Files\GitHub CLI\gh.exe", r"C:\Program Files (x86)\GitHub CLI\gh.exe"):
            if Path(candidate).is_file():
                return candidate
        return "gh"

    def _finalize_model(self, job_id: str, job_dir: Path, progress: dict,
                        params: dict, epochs: int) -> tuple[dict, dict]:
        """训练成功后保存模型：先把权重回传 Collaboration 服务端，再由服务端按
        「FRP → Home 发布节点」优先发布，失败时由服务端直传 GitHub 兜底。

        本方法只负责回传权重，并把 ``model_release.status`` 置为 ``server_received``；
        服务端随后更新同一任务的结果。训练本身仍按 done 收尾。
        """
        result = dict(progress.get("result") or {})
        metrics = progress.get("metrics") or {}
        weights = str(result.get("best_weights") or result.get("last_weights") or result.get("best") or "")
        release = {"status": "skipped", "route": "none", "repository": self.github_repo}
        if self.simulate:
            release["reason"] = "模拟训练不生成真实权重文件，跳过模型发布"
            result["model_release"] = release
            return result, metrics
        if not weights or not Path(weights).is_file():
            release["status"] = "failed"
            release["error"] = "训练结果缺少可发布的权重文件"
            result["model_release"] = release
            self._log(f"任务 {job_id} 模型发布跳过：未找到权重文件 {weights or '(空)'}")
            return result, metrics

        asset_name = model_asset(job_id)
        package_dir = job_dir / "release"
        package = package_dir / asset_name
        try:
            package_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(weights, package)
        except OSError as exc:
            release["status"] = "failed"
            release["error"] = "整理模型发布文件失败：" + clean_error(exc)
            result["model_release"] = release
            return result, metrics

        metadata = {
            "best_epoch": result.get("best_epoch"),
            "epochs": result.get("epochs"),
            "requested_epochs": result.get("requested_epochs"),
            "early_stopped": result.get("early_stopped"),
            "auto_best": result.get("auto_best"),
            "best_fitness": result.get("best_fitness"),
            "patience": result.get("patience"),
            "metrics": metrics,
            "params": params,
            "worker_name": self.name,
            "model": result.get("model"),
            "imgsz": result.get("imgsz"),
        }
        try:
            manifest = build_manifest(job_id, package, metadata, self.github_repo)
        except Exception as exc:
            release["status"] = "failed"
            release["error"] = "生成模型发布清单失败：" + clean_error(exc)
            result["model_release"] = release
            return result, metrics
        base_release = {
            "repository": manifest["repository"],
            "tag": manifest["tag"],
            "asset_name": manifest["asset_name"],
            "size": manifest["size"],
            "sha256": manifest["sha256"],
        }

        # 唯一上传目标：Collaboration 服务端（ChromeBook）。大文件优先经 FRP 到 Home 发布，
        # FRP 失败时服务端再直传 GitHub；训练端不直接访问 GitHub 上传。
        direct_error = ""
        try:
            try:
                self._post_status(job_id, {
                    "status": "running", "percent": 100.0,
                    "epoch": int(result.get("epochs") or epochs), "epochs": int(max(epochs, result.get("epochs") or epochs)),
                    "message": "训练完成，正在把模型权重回传到 Collaboration 服务端…",
                })
            except AuthError:
                raise
            except Exception:
                pass
            self.client.upload_model(job_id, package, manifest["sha256"], manifest["size"])
            release = dict(base_release)
            release.update({
                "status": "server_received",
                "route": "server",
                "worker_direct_error": direct_error,
            })
            result["model_release"] = release
            self._log(f"任务 {job_id} 模型权重已回传 Collaboration 服务端，等待服务端按 FRP→直传顺序发布")
        except AuthError:
            raise
        except Exception as exc:
            upload_error = clean_error(exc)
            release = dict(base_release)
            release.update({
                "status": "failed",
                "route": "none",
                "worker_direct_error": direct_error,
                "server_upload_error": upload_error,
                "error": "模型权重回传 Collaboration 服务端失败：" + upload_error,
            })
            result["model_release"] = release
            self._log(f"任务 {job_id} 模型回传服务端失败：{upload_error}")
        return result, metrics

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
        if params.get("auto_best") is True:
            cmd += ["--auto-best"]
            try:
                patience = int(params.get("auto_patience") or 0)
            except Exception:
                patience = 0
            if patience > 0:
                cmd += ["--patience", str(patience)]
        if self.simulate:
            cmd += ["--simulate", "--sim-seconds", str(self.sim_seconds)]
        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")
        log_file = open(job_dir / "train.log", "ab")
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        try:
            popen_kwargs = dict(stdout=log_file, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
            if os.name == "nt":
                popen_kwargs["creationflags"] = creationflags
            else:
                # POSIX：独立会话/进程组，取消时用 SIGKILL 清理整棵训练进程树
                popen_kwargs["start_new_session"] = True
            proc = subprocess.Popen(cmd, **popen_kwargs)
        except OSError as exc:
            log_file.close()
            raise RemoteCallError(f"无法启动训练子进程：{exc}")
        _attach_process_guard(proc)
        self._set_active_proc(proc)

        prog_path = job_dir / "progress.json"
        last_report = 0.0
        last_signature = None
        last_heartbeat = time.monotonic()
        last_cancel_check = time.monotonic()
        terminal_sent = False
        try:
            # 初始状态
            resp = self._post_status(job_id, {"status": "running", "percent": 0, "epoch": 0, "epochs": epochs,
                                              "message": "节点已启动训练"})
            if resp.get("cancel_requested") or resp.get("already_terminal"):
                terminate_process(proc)
                if not resp.get("already_terminal"):
                    self._post_status(job_id, {"status": "cancelled", "message": "训练已取消"})
                terminal_sent = True
                return
            while True:
                if self._stop.is_set():
                    terminate_process(proc)
                    self._post_status(job_id, {"status": "cancelled", "message": "节点服务正在停止"})
                    terminal_sent = True
                    return
                time.sleep(0.2)
                now = time.monotonic()
                # 取消轮询：独立于心跳，约 1 秒内感知管理端取消并强杀训练进程
                if now - last_cancel_check >= self.cancel_check_interval:
                    last_cancel_check = now
                    try:
                        cc = self._cancel_check(job_id)
                    except AuthError:
                        raise
                    except Exception:
                        cc = {}
                    if cc.get("cancel_requested"):
                        terminate_process(proc)
                        self._post_status(job_id, {"status": "cancelled", "message": "已按请求取消训练"})
                        self._log(f"任务 {job_id} 已取消")
                        terminal_sent = True
                        return
                    if cc.get("already_terminal"):
                        terminate_process(proc)
                        self._log(f"任务 {job_id} 已在服务端结束，已强杀本地训练进程")
                        terminal_sent = True
                        return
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
                        hb = self._heartbeat(job_id)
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
                        result, metrics = self._finalize_model(job_id, job_dir, progress, params, epochs)
                        resp = self._post_status(job_id, {"status": "done", "result": result, "metrics": metrics,
                                                          "message": progress.get("message") or "训练完成"})
                        if not resp.get("already_terminal"):
                            self.jobs_done += 1
                        self._log(f"任务 {job_id} 完成：{result.get('best_weights') or result.get('best') or ''}")
                        terminal_sent = True
                        return
                    if state == "error":
                        message = str(progress.get("message") or "训练失败")
                        terminate_process(proc)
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
                            terminal_sent = True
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
                        result, done_metrics = self._finalize_model(job_id, job_dir, progress, params, epochs)
                        self._post_status(job_id, {"status": "done", "result": result,
                                                   "metrics": done_metrics,
                                                   "message": progress.get("message") or "训练完成"})
                        self.jobs_done += 1
                        terminal_sent = True
                        return
                    # 异常退出或 progress=error：确保残留的子进程树被直接清理
                    terminate_process(proc)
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
            self._set_active_proc(None)
            try:
                log_file.close()
            except Exception:
                pass
            if proc.poll() is None and terminal_sent:
                # 训练器已经写出终态，给它极短的自然退出窗口，超时直接强杀
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            # 收尾：强杀残留的训练进程树（含主进程已退出后遗留的子进程）
            terminate_process(proc)

    # ------------------------------------------------------------ 主循环
    def stop(self) -> None:
        self._stop.set()
        self.kill_active_process()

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
                if self._connection_error:
                    # 短暂网络/502 恢复后不要继续把旧错误展示为当前状态
                    if self.last_error == self._connection_error:
                        self.last_error = ""
                    self._connection_error = ""
                if data.get("type") == "job" and isinstance(data.get("job"), dict):
                    self.handle_job(data["job"])
                elif data.get("type") == "idle":
                    # 长轮询自身会刷新服务端心跳；再做一次轻量心跳确认凭证仍有效
                    try:
                        self._heartbeat("")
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
                self._connection_error = str(exc)
                self.last_error = self._connection_error
                self._log(f"服务端拒绝请求：{exc}")
                time.sleep(min(backoff, 10.0))
                backoff = min(backoff * 2, 10.0)
                try:
                    self._heartbeat("") if self.client.token else None
                except AuthError:
                    self._clear_state()
                    return 2
                except Exception:
                    pass
            except Exception as exc:
                self._connection_error = str(exc)
                self.last_error = self._connection_error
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
    ap.add_argument("--github-repo", default=os.environ.get("YOLO_MODEL_RELEASE_REPO", DEFAULT_REPO), help="模型发布目标 GitHub 仓库（owner/repo）")
    ap.add_argument("--github-gh", default=os.environ.get("YOLO_GITHUB_GH", ""), help="gh 可执行文件路径（默认自动探测）")
    ap.add_argument("--github-token-file", default=os.environ.get("YOLO_GITHUB_TOKEN_FILE", ""), help="可选：包含 GitHub token 的凭证文件路径")
    ap.add_argument("--once", action="store_true", help="仅注册并做一次 poll 检查后退出（部署自检）")
    args = ap.parse_args(argv)

    worker = RemoteWorker(
        server=args.server, name=args.name, work_dir=Path(args.work_dir), pair_code=args.pair_code,
        simulate=args.simulate, sim_seconds=args.sim_seconds, poll_wait=args.poll_wait,
        heartbeat_interval=args.heartbeat_interval, weights_dir=args.weights_dir,
        github_repo=args.github_repo, github_gh=args.github_gh, github_token_file=args.github_token_file,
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
