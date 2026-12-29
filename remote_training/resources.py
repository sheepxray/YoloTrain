# -*- coding: utf-8 -*-
"""训练节点主机资源采样（CPU 占用 / 内存占用 / GPU 显存占用）。

只做只读采集，供 RemoteWorker 随心跳上报给 Collaboration 服务：
  - CPU / 内存优先 psutil；缺失时回退到 Windows ctypes（GetSystemTimes /
    GlobalMemoryStatusEx）或 Linux /proc/stat、/proc/meminfo；
  - GPU 显存优先 nvidia-smi，没有 nvidia-smi 时再尝试 torch.cuda（pynvml 同理由 torch 覆盖不到时忽略）。

任何一项采集失败都返回 percent=None / available=False，不会抛出异常影响 worker 主循环。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _num(value, low: float, high: float):
    """把输入转成 [low, high] 区间内的有限数字；非法输入返回 None。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return max(low, min(high, number))


def _pct(used: float, total: float):
    if total is None or total <= 0 or used is None:
        return None
    return round(max(0.0, min(100.0, used / total * 100.0)), 1)


class ResourceMonitor:
    """线程安全的资源采样器；每次 sample() 返回可直接 JSON 序列化的快照。"""

    def __init__(self, gpu_ttl: float = 3.0):
        self._lock = threading.Lock()
        self._psutil = None
        try:
            import psutil  # type: ignore
            self._psutil = psutil
            # 第一次调用只用于建立 CPU 占用基线（无阻塞）
            psutil.cpu_percent(interval=None)
        except Exception:
            self._psutil = None
        self._cpu_prev = None
        if self._psutil is None:
            self._cpu_prev = self._read_cpu_times()
        self._gpu_exe = shutil.which("nvidia-smi")
        self._gpu_ttl = max(0.0, float(gpu_ttl or 0.0))
        self._gpu_cache = None
        self._gpu_cached_at = 0.0

    # ------------------------------------------------------------ 对外入口
    def sample(self) -> dict:
        with self._lock:
            return {
                "cpu": self._sample_cpu(),
                "memory": self._sample_memory(),
                "gpu": self._sample_gpu(),
                "collected_at": round(time.time(), 3),
            }

    # ------------------------------------------------------------ CPU
    def _read_cpu_times(self):
        """返回 (idle, total)；total-idle 为忙碌时间。不可用返回 None。"""
        if os.name == "nt":
            try:
                import ctypes
                from ctypes import wintypes

                class FILETIME(ctypes.Structure):
                    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

                idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
                kernel32 = ctypes.windll.kernel32
                if not kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
                    return None

                def ft(value):
                    return (value.dwHighDateTime << 32) | value.dwLowDateTime

                # kernel 时间包含 idle 时间
                return ft(idle), ft(kernel) + ft(user)
            except Exception:
                return None
        try:
            with open("/proc/stat", "r", encoding="utf-8") as fh:
                parts = fh.readline().split()
            if not parts or parts[0] != "cpu":
                return None
            values = [int(x) for x in parts[1:]]
            if len(values) < 4:
                return None
            idle = values[3] + (values[4] if len(values) > 4 else 0)
            return idle, sum(values)
        except Exception:
            return None

    def _sample_cpu(self) -> dict:
        cores = os.cpu_count() or None
        if self._psutil is not None:
            try:
                percent = _num(self._psutil.cpu_percent(interval=None), 0.0, 100.0)
                return {"percent": round(percent, 1) if percent is not None else None, "cores": cores}
            except Exception:
                pass
        current = self._read_cpu_times()
        percent = None
        if current is not None and self._cpu_prev is not None:
            d_idle = current[0] - self._cpu_prev[0]
            d_total = current[1] - self._cpu_prev[1]
            if d_total > 0:
                percent = round(max(0.0, min(100.0, (1.0 - d_idle / d_total) * 100.0)), 1)
        self._cpu_prev = current
        return {"percent": percent, "cores": cores}

    # ------------------------------------------------------------ 内存
    def _sample_memory(self) -> dict:
        if self._psutil is not None:
            try:
                vm = self._psutil.virtual_memory()
                total = float(vm.total)
                used = float(getattr(vm, "used", total - float(vm.available)))
                percent = _num(getattr(vm, "percent", None), 0.0, 100.0)
                if percent is None:
                    percent = _pct(used, total)
                return {"used": round(used), "total": round(total), "percent": round(percent, 1) if percent is not None else None}
            except Exception:
                pass
        if os.name == "nt":
            try:
                import ctypes
                from ctypes import wintypes

                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", wintypes.DWORD),
                        ("dwMemoryLoad", wintypes.DWORD),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                stat = MEMORYSTATUSEX()
                stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                    total = float(stat.ullTotalPhys)
                    used = total - float(stat.ullAvailPhys)
                    return {"used": round(used), "total": round(total), "percent": _pct(used, total)}
            except Exception:
                pass
        try:
            info = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    key, _, rest = line.partition(":")
                    info[key.strip()] = rest.strip()
            total_kb = float(info.get("MemTotal", "0 kB").split()[0])
            avail_kb = float(info.get("MemAvailable", info.get("MemFree", "0 kB")).split()[0])
            total = total_kb * 1024.0
            used = max(0.0, total - avail_kb * 1024.0)
            if total > 0:
                return {"used": round(used), "total": round(total), "percent": _pct(used, total)}
        except Exception:
            pass
        return {"used": None, "total": None, "percent": None}

    # ------------------------------------------------------------ GPU 显存
    def _sample_gpu(self) -> dict:
        now = time.monotonic()
        if self._gpu_cache is not None and now - self._gpu_cached_at < self._gpu_ttl:
            return self._gpu_cache
        result = self._query_nvidia_smi()
        if result is None:
            result = self._query_torch()
        self._gpu_cache = result
        self._gpu_cached_at = now
        return result

    def _query_nvidia_smi(self):
        if not self._gpu_exe:
            return None
        cmd = [
            self._gpu_exe,
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=4,
                creationflags=_CREATE_NO_WINDOW,
            )
        except Exception as exc:
            return {"available": False, "source": "nvidia-smi", "devices": [], "error": str(exc)[:120]}
        if proc.returncode != 0:
            message = (proc.stderr or proc.stdout or "nvidia-smi 执行失败").strip()
            return {"available": False, "source": "nvidia-smi", "devices": [], "error": message[:120]}
        devices = []
        for line in (proc.stdout or "").splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 5:
                continue
            used_mb = _num(parts[-3], 0.0, 1e9)
            total_mb = _num(parts[-2], 0.0, 1e9)
            if used_mb is None or total_mb is None:
                continue
            util = _num(parts[-1], 0.0, 100.0)
            index = _num(parts[0], 0.0, 64.0)
            total = total_mb * 1048576.0
            used = min(used_mb * 1048576.0, total) if total > 0 else used_mb * 1048576.0
            devices.append({
                "index": int(index) if index is not None else len(devices),
                "name": ", ".join(parts[1:-3])[:80],
                "used": round(used),
                "total": round(total),
                "percent": _pct(used, total),
                "utilization": round(util, 1) if util is not None else None,
            })
        return {"available": bool(devices), "source": "nvidia-smi", "devices": devices}

    def _query_torch(self) -> dict:
        try:
            import torch  # type: ignore

            if not torch.cuda.is_available():
                return {"available": False, "source": "torch", "devices": []}
            devices = []
            for index in range(torch.cuda.device_count()):
                try:
                    free, total = torch.cuda.mem_get_info(index)
                    name = torch.cuda.get_device_name(index)
                except Exception:
                    continue
                used = max(0.0, float(total) - float(free))
                devices.append({
                    "index": index,
                    "name": str(name)[:80],
                    "used": round(used),
                    "total": round(float(total)),
                    "percent": _pct(used, float(total)),
                    "utilization": None,
                })
            return {"available": bool(devices), "source": "torch", "devices": devices}
        except Exception:
            return {"available": False, "source": "none", "devices": []}
