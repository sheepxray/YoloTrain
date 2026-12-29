# -*- coding: utf-8 -*-
"""训练模型发布：纯标准库实现，训练节点 / Collaboration 服务端 / FRP 接收器共用。

发布目标固定为 YOLO 模型权重所在仓库的 GitHub Releases：
- 标签：``model-<job_id>``
- 资产：``yolo_model_<job_id>.pt``
- Release 正文带 ``<!-- yolo-model-job:<job_id> -->`` 标记，用于幂等重试与归属校验。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_REPO = "sheepxray/YoloTrain"
JOB_ID_RE = re.compile(r"^rt_[0-9a-f]{16}$")
REPO_RE = re.compile(r"^[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+$")
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
MAX_MODEL_BYTES = 2 * 1024 * 1024 * 1024
RELEASE_JSON_FIELDS = "url,isDraft,isPrerelease,assets,body,name,publishedAt"


class ModelPublishError(Exception):
    retryable = True


class RetryableModelError(ModelPublishError):
    retryable = True


class PermanentModelError(ModelPublishError):
    retryable = False


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clean_error(exc_or_proc, limit: int = 600) -> str:
    if isinstance(exc_or_proc, subprocess.CompletedProcess):
        text = (exc_or_proc.stderr or exc_or_proc.stdout or b"")
        if isinstance(text, bytes):
            text = text.decode("utf-8", "replace")
    else:
        text = str(exc_or_proc)
    text = re.sub(r"(?i)(gh[oprsu]_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+)", "[redacted]", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def model_tag(job_id: str) -> str:
    if not JOB_ID_RE.fullmatch(str(job_id or "")):
        raise ValueError("任务编号格式无效")
    return "model-" + job_id


def model_asset(job_id: str) -> str:
    if not JOB_ID_RE.fullmatch(str(job_id or "")):
        raise ValueError("任务编号格式无效")
    return "yolo_model_%s.pt" % job_id


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _safe_metadata(metadata) -> dict:
    if not isinstance(metadata, dict):
        return {}
    allowed = (
        "best_epoch", "epochs", "requested_epochs", "early_stopped", "auto_best",
        "best_fitness", "patience", "metrics", "params", "worker_name", "model", "imgsz",
    )
    clean = {}
    for key in allowed:
        if key not in metadata:
            continue
        value = metadata[key]
        if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
            continue
        clean[key] = value
    try:
        text = json.dumps(clean, ensure_ascii=False, default=str)
        if len(text) > 5000:
            clean = {k: clean[k] for k in ("best_epoch", "epochs", "requested_epochs", "early_stopped", "auto_best", "model", "imgsz") if k in clean}
    except Exception:
        clean = {}
    return clean


def build_manifest(job_id: str, package: Path, metadata: dict | None = None,
                   repository: str = DEFAULT_REPO) -> dict:
    if not REPO_RE.fullmatch(str(repository or "")):
        raise PermanentModelError("目标仓库格式无效")
    package = Path(package)
    if package.name != model_asset(job_id):
        raise PermanentModelError("模型文件名与任务编号不一致")
    if not package.is_file():
        raise RetryableModelError("尚未找到模型权重文件")
    size = package.stat().st_size
    if size <= 0 or size > MAX_MODEL_BYTES:
        raise PermanentModelError("模型权重文件大小异常")
    now = utc_now()
    return {
        "kind": "yolo-model",
        "job_id": job_id,
        "repository": repository,
        "tag": model_tag(job_id),
        "asset_name": model_asset(job_id),
        "title": "YOLO 训练模型 · " + job_id,
        "size": size,
        "sha256": sha256_file(package),
        "created_at": now,
        "metadata": _safe_metadata(metadata),
    }


def validate_model_manifest(manifest, repository: str = DEFAULT_REPO) -> None:
    if not isinstance(manifest, dict):
        raise PermanentModelError("模型发布清单格式无效")
    job_id = manifest.get("job_id")
    if not isinstance(job_id, str) or not JOB_ID_RE.fullmatch(job_id):
        raise PermanentModelError("模型发布清单任务编号无效")
    if manifest.get("repository") != repository:
        raise PermanentModelError("模型发布清单的目标仓库与发布器配置不一致")
    if manifest.get("tag") != model_tag(job_id) or manifest.get("asset_name") != model_asset(job_id):
        raise PermanentModelError("任务编号、Release 标签与模型文件名不一致")
    sha = manifest.get("sha256")
    if not isinstance(sha, str) or not SHA256_RE.fullmatch(sha):
        raise PermanentModelError("模型发布清单 SHA-256 无效")
    size = manifest.get("size")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0 or size > MAX_MODEL_BYTES:
        raise PermanentModelError("模型发布清单文件大小无效")
    created = manifest.get("created_at")
    if not isinstance(created, str):
        raise PermanentModelError("模型发布清单时间无效")
    try:
        datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError:
        raise PermanentModelError("模型发布清单时间格式无效") from None


def release_marker(job_id: str) -> str:
    return "<!-- yolo-model-job:%s -->" % job_id


def release_ours(release: dict, job_id: str) -> bool:
    return release_marker(job_id) in str((release or {}).get("body") or "")


def asset_ok(release: dict, asset: str, size: int) -> bool:
    for item in (release or {}).get("assets") or []:
        if not isinstance(item, dict):
            continue
        if item.get("name") == asset and int(item.get("size") or 0) == size:
            state = str(item.get("state") or "uploaded").lower()
            return state == "uploaded"
    return False


def release_notes(manifest: dict) -> str:
    meta = manifest.get("metadata") if isinstance(manifest.get("metadata"), dict) else {}
    lines = [
        "## YOLO 训练模型", "",
        "由远程训练节点训练产出，并按「训练端直传 → Collaboration 服务端直传 → FRP 线路」链路发布。", "",
        "- 任务编号：`%s`" % manifest["job_id"],
        "- 权重资产：`%s`" % manifest["asset_name"],
        "- 文件大小：%d 字节" % manifest["size"],
        "- SHA-256：`%s`" % manifest["sha256"],
    ]
    if meta.get("best_epoch") is not None:
        lines.append("- 最优轮次：第 %s 轮" % meta["best_epoch"])
    if meta.get("epochs") is not None:
        lines.append("- 实际训练轮数：%s" % meta["epochs"])
    if meta.get("auto_best"):
        lines.append("- 训练模式：一键训练到最佳（自动寻优 / 验证集早停）")
    metrics = meta.get("metrics")
    if isinstance(metrics, dict) and metrics:
        lines += ["", "### 训练指标", "", "```json", json.dumps(metrics, ensure_ascii=False, indent=2)[:3000], "```"]
    lines += ["", "发布时间（UTC）：%s" % manifest.get("created_at", ""), "", release_marker(manifest["job_id"])]
    return "\n".join(lines)


def make_gh_runner(gh_path: str = "gh", token_file: str = "", gh_config_dir: str = "",
                   timeout: float = 3600):
    def runner(args: list[str], run_timeout: float | None = None):
        env = os.environ.copy()
        env.setdefault("GH_PROMPT_DISABLED", "1")
        env.setdefault("NO_COLOR", "1")
        if token_file:
            try:
                token = Path(token_file).read_text(encoding="utf-8").strip()
            except OSError as exc:
                raise RetryableModelError("读取 GitHub 凭证失败：%s" % clean_error(exc)) from None
            if not token:
                raise RetryableModelError("GitHub 凭证文件为空")
            env["GH_TOKEN"] = token
        if gh_config_dir:
            env["GH_CONFIG_DIR"] = gh_config_dir
        try:
            return subprocess.run(
                [gh_path] + list(args), capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=run_timeout or timeout, env=env,
            )
        except subprocess.TimeoutExpired:
            raise RetryableModelError("gh 命令执行超时") from None
        except OSError as exc:
            raise PermanentModelError("无法执行 gh：%s" % clean_error(exc)) from None
    return runner


def classify_gh_failure(action: str, proc) -> ModelPublishError:
    message = clean_error(proc) or ("gh 退出码 %s" % getattr(proc, "returncode", "?"))
    low = message.lower()
    retry_markers = (
        "rate limit", "timeout", "timed out", "econnreset", "connection reset",
        "temporar", "could not resolve", "network", "502", "503", "504", "500",
        "server error", "bad gateway", "service unavailable",
    )
    permanent_markers = (
        "not logged into any github hosts", "authentication", "http 401", "http 403",
        "http 404", "not found", "permission", "forbidden", "bad credentials",
        "could not find repository", "repository not found", "resource not accessible",
    )
    text = action + "失败：" + message
    if any(m in low for m in retry_markers):
        return RetryableModelError(text)
    if any(m in low for m in permanent_markers):
        return PermanentModelError(text)
    return RetryableModelError(text)


def _view_release(runner, repository: str, tag: str, timeout: float) -> dict | None:
    proc = runner(["release", "view", tag, "--repo", repository, "--json", RELEASE_JSON_FIELDS], timeout)
    if proc.returncode != 0:
        low = ((proc.stderr or "") + " " + (proc.stdout or "")).lower()
        if "not found" in low or "could not find" in low or "no release" in low:
            return None
        raise classify_gh_failure("查询 Release ", proc)
    try:
        release = json.loads(proc.stdout or "{}")
    except Exception:
        raise RetryableModelError("解析 Release 信息失败") from None
    if not isinstance(release, dict):
        raise RetryableModelError("解析 Release 信息失败")
    return release


def _require_ok(proc, action: str) -> None:
    if proc.returncode != 0:
        raise classify_gh_failure(action, proc)


def publish_model_release(package: Path, manifest: dict, gh_path: str = "gh",
                          gh_runner=None, timeout: float = 3600, token_file: str = "",
                          gh_config_dir: str = "") -> dict:
    """将模型权重幂等发布到 GitHub Release，成功返回发布结果，失败抛出 ModelPublishError。"""
    repository = str(manifest.get("repository") or DEFAULT_REPO)
    validate_model_manifest(manifest, repository)
    package = Path(package)
    if not package.is_file() or package.name != manifest["asset_name"]:
        raise RetryableModelError("尚未找到待发布的模型权重文件")
    if package.stat().st_size != manifest["size"]:
        raise RetryableModelError("模型权重文件大小与清单不一致")
    if sha256_file(package) != manifest["sha256"]:
        raise RetryableModelError("模型权重文件 SHA-256 校验失败")
    runner = gh_runner or make_gh_runner(gh_path, token_file, gh_config_dir, timeout)
    job_id = manifest["job_id"]
    tag = manifest["tag"]
    asset = manifest["asset_name"]
    size = manifest["size"]
    release = _view_release(runner, repository, tag, timeout)
    if release is not None:
        if not release_ours(release, job_id):
            raise PermanentModelError("同名 Release 已存在且不是此任务创建的，已停止发布")
        if not release.get("isDraft") and asset_ok(release, asset, size):
            return _published_result(release, manifest)
    if release is None:
        proc = runner(["release", "create", tag, str(package), "--repo", repository,
                       "--title", manifest["title"], "--notes", release_notes(manifest)], timeout)
        _require_ok(proc, "创建并上传 GitHub Release ")
        release = _view_release(runner, repository, tag, timeout)
        if release is None:
            raise RetryableModelError("GitHub CLI 返回成功，但尚未查到新建的 Release")
        if not release_ours(release, job_id):
            raise PermanentModelError("新建 Release 的归属标记校验失败")
    if not asset_ok(release, asset, size):
        proc = runner(["release", "upload", tag, str(package), "--repo", repository, "--clobber"], timeout)
        _require_ok(proc, "上传 Release 模型资产 ")
        release = _view_release(runner, repository, tag, timeout)
    if release is None or not asset_ok(release, asset, size):
        raise RetryableModelError("GitHub 模型资产校验失败：远端文件名或大小与发布包不一致")
    if release.get("isDraft"):
        proc = runner(["release", "edit", tag, "--repo", repository, "--draft=false"], timeout)
        _require_ok(proc, "发布草稿 Release ")
        release = _view_release(runner, repository, tag, timeout)
    if release is None or not asset_ok(release, asset, size) or release.get("isDraft"):
        raise RetryableModelError("GitHub Release 尚未正式发布或模型资产校验失败")
    return _published_result(release, manifest)


def _published_result(release: dict, manifest: dict) -> dict:
    url = str((release or {}).get("url") or "")
    expected = "https://github.com/%s/releases/tag/" % manifest["repository"]
    if not url.startswith(expected):
        raise RetryableModelError("GitHub 返回的 Release 地址异常")
    return {
        "status": "published",
        "repository": manifest["repository"],
        "release_url": url,
        "tag": manifest["tag"],
        "asset_name": manifest["asset_name"],
        "size": manifest["size"],
        "sha256": manifest["sha256"],
        "published_at": str((release or {}).get("publishedAt") or utc_now()),
    }
