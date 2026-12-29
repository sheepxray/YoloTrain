#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
本地 YOLO11n 标注 + 训练网站  (Flask 后端)

- 图片上传  /api/upload
- 网页标注  /api/labels/<name>   （YOLO txt 格式，归一化 cx cy w h）
- 后台训练  /api/train           （子进程 train_worker.py，读 progress.json 显示进度）
- 导出 ONNX /api/export

运行：  python app.py   →  http://127.0.0.1:7860
"""
import io, json, os, random, re, shutil, subprocess, sys, threading, time, zipfile
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory, render_template, send_file

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
from remote_bridge import RemoteBridge, RemoteBridgeError

DATA = Path(os.environ.get("YOLO_WEB_DATA") or (BASE / "data")).expanduser().resolve()
UPLOADS = DATA / "uploads"
LABELS = DATA / "labels"
RUNS = DATA / "runs"
DATASET = DATA / "dataset"
CONFIG = DATA / "config.json"
META = DATA / "meta.json"

for p in (DATA, UPLOADS, LABELS, RUNS, DATASET):
    p.mkdir(parents=True, exist_ok=True)

ALLOWED = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

app = Flask(__name__, static_folder=str(BASE / "static"), template_folder=str(BASE / "templates"))
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024   # 1GB 上限（一次上传很多图）

_dataset_lock = threading.Lock()

# 标注-only 模式（给云端协作打标用；不做训练/导出）
ANNOTATE_ONLY = os.environ.get("YOLO_ANNOTATE_ONLY", "").strip().lower() in ("1", "true", "yes", "on")


# ============================================================
#  配置 / 元数据
# ============================================================
def load_cfg():
    if CONFIG.exists():
        try:
            c = json.loads(CONFIG.read_text(encoding="utf-8"))
            if isinstance(c.get("classes"), list) and c["classes"]:
                return c
        except Exception:
            pass
    return {"classes": ["red_piece", "white_piece"]}


def save_cfg(cfg):
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def load_meta():
    if META.exists():
        try:
            return json.loads(META.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_meta(m):
    META.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")


def img_size(path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.width, im.height
    except Exception:
        return 0, 0


# ============================================================
#  标注（YOLO txt）读写
# ============================================================
def label_path(name):
    return LABELS / (Path(name).stem + ".txt")


def read_boxes(name):
    lp = label_path(name)
    if not lp.exists():
        return None
    boxes = []
    try:
        for line in lp.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 5:
                boxes.append({"cls": int(float(parts[0])),
                              "cx": float(parts[1]), "cy": float(parts[2]),
                              "w": float(parts[3]), "h": float(parts[4])})
    except Exception:
        pass
    return boxes


def clamp01(v):
    return 0.0 if v < 0 else (1.0 if v > 1 else v)


def write_boxes(name, boxes):
    lines = []
    for b in boxes:
        try:
            cls = int(b.get("cls", 0))
            cx = clamp01(float(b["cx"])); cy = clamp01(float(b["cy"]))
            w = clamp01(float(b["w"])); h = clamp01(float(b["h"]))
            if w <= 0 or h <= 0:
                continue
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        except Exception:
            continue
    label_path(name).write_text("\n".join(lines), encoding="utf-8")


def list_images():
    out = []
    files = [f for f in UPLOADS.iterdir() if f.is_file() and f.suffix.lower() in ALLOWED]
    files.sort(key=lambda p: (p.stat().st_mtime, p.name))
    for f in files:
        lp = label_path(f.name)
        boxes = read_boxes(f.name) if lp.exists() else None
        out.append({"name": f.name, "labeled": lp.exists(), "boxes": len(boxes) if boxes else 0})
    return out


# ============================================================
#  GPU 信息（nvidia-smi，快；不带 torch）
# ============================================================
_gpu_cache = None


def gpu_info():
    global _gpu_cache
    if _gpu_cache is not None:
        return _gpu_cache
    info = {"available": False, "name": "", "mem": ""}
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=5)
        if r.returncode == 0 and r.stdout.strip():
            parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
            info = {"available": True, "name": parts[0], "mem": parts[1] if len(parts) > 1 else ""}
    except Exception:
        pass
    _gpu_cache = info
    return info


# ============================================================
#  训练状态（全局）
# ============================================================
_train = {"state": "idle", "job_dir": None, "proc": None}
_train_lock = threading.Lock()


def _read_json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return {}


def get_train_status():
    with _train_lock:
        state = _train["state"]
        job_dir = _train["job_dir"]
    # 服务重启后内存里没有当前任务 → 自动找回最近一次已结束的训练（只读展示 / 允许导出 ONNX）
    if state == "idle" and not job_dir:
        try:
            for d in sorted([p for p in RUNS.iterdir() if p.is_dir()], key=lambda p: p.name, reverse=True):
                pj = d / "progress.json"
                if pj.exists():
                    jj = _read_json(pj)
                    if jj.get("state") in ("done", "error", "stopped"):
                        job_dir = str(d)
                        state = jj.get("state")
                        break
        except Exception:
            pass
    prog = {}
    log = ""
    if job_dir:
        prog = _read_json(Path(job_dir) / "progress.json")
        lp = Path(job_dir) / "train.log"
        if lp.exists():
            try:
                log = lp.read_text(encoding="utf-8", errors="replace")[-8000:]
            except Exception:
                pass
    # 进度文件里状态更细（starting/running/done/error）
    pst = prog.get("state")
    if state == "running" and pst in ("done", "error"):
        state = pst
    return {"state": state, "job_dir": str(job_dir) if job_dir else None,
            "progress": prog, "log": log}


# ============================================================
#  构建训练数据集 (train/val 随机切分) + data.yaml
# ============================================================
def build_dataset(val_ratio=0.15, seed=42, dest=None):
    cfg = load_cfg()
    classes = cfg["classes"]
    out_dir = Path(dest) if dest is not None else DATASET
    out_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for f in sorted(UPLOADS.iterdir(), key=lambda p: p.name):
        if f.is_file() and f.suffix.lower() in ALLOWED and label_path(f.name).exists():
            items.append(f)
    if len(items) < 2:
        return {"error": "至少需要 2 张「已标注」的图片（1 张给训练、1 张给验证）"}
    rng = random.Random(seed)
    rng.shuffle(items)
    n_val = max(1, int(round(len(items) * val_ratio)))
    if n_val >= len(items):
        n_val = len(items) - 1
    val, train = items[:n_val], items[n_val:]

    for sub in ("images", "labels"):
        shutil.rmtree(out_dir / sub, ignore_errors=True)
    for split, arr in (("train", train), ("val", val)):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        for f in arr:
            shutil.copy2(f, out_dir / "images" / split / f.name)
            shutil.copy2(label_path(f.name), out_dir / "labels" / split / (f.stem + ".txt"))

    lines = [f"path: {out_dir.as_posix()}", "train: images/train", "val: images/val", "names:"]
    for i, c in enumerate(classes):
        cc = str(c).replace("'", "''")
        lines.append(f"  {i}: '{cc}'")
    (out_dir / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"ok": True, "train": len(train), "val": len(val), "names": classes}


# 远程训练桥：YoloTrain 作为远程 GPU 训练节点（worker）通过出站长轮询接入 Collaboration。
# 凭证仅保存在本机 data/remote_worker/worker_state.json（权限 0600）。
REMOTE_BRIDGE = RemoteBridge(
    DATA / "remote_worker",
    dataset_builder=build_dataset,
    build_lock=_dataset_lock,
    simulate=os.environ.get("YOLO_REMOTE_SIMULATE", "").strip().lower() in ("1", "true", "yes", "on"),
    sim_seconds=float(os.environ.get("YOLO_REMOTE_SIM_SECONDS", "6") or "6"),
)


# ============================================================
#  路由：页面
# ============================================================
@app.route("/")
def index():
    return render_template("index.html", annotate_only=ANNOTATE_ONLY)


@app.route("/api/state")
def api_state():
    return jsonify({"classes": load_cfg()["classes"], "images": list_images(),
                    "train": get_train_status(), "gpu": gpu_info(), "annotate_only": ANNOTATE_ONLY})


@app.route("/api/classes", methods=["POST"])
def api_classes():
    j = request.get_json(force=True, silent=True) or {}
    classes = [str(c).strip() for c in j.get("classes", []) if str(c).strip()]
    if not classes:
        return jsonify({"error": "至少保留一个类别"}), 400
    if len(classes) > 50:
        return jsonify({"error": "类别太多"}), 400
    save_cfg({"classes": classes})
    return jsonify({"ok": True, "classes": classes})


@app.route("/api/upload", methods=["POST"])
def api_upload():
    files = request.files.getlist("files")
    added, skipped = [], []
    meta = load_meta()
    for f in files:
        raw = f.filename or ""
        ext = Path(raw).suffix.lower()
        if ext not in ALLOWED:
            skipped.append(raw); continue
        base = Path(raw).stem
        base = re.sub(r'[\\/:*?"<>|\s]+', "_", base).strip("_") or "img"
        name = base + ext
        i = 1
        while (UPLOADS / name).exists():
            name = f"{base}_{i}{ext}"; i += 1
        dst = UPLOADS / name
        try:
            f.save(str(dst))
        except Exception:
            skipped.append(raw); continue
        w, h = img_size(dst)
        meta[name] = {"w": w, "h": h}
        added.append(name)
    save_meta(meta)
    return jsonify({"added": added, "skipped": skipped, "images": list_images()})


@app.route("/image/<path:name>")
def serve_image(name):
    return send_from_directory(str(UPLOADS), name)


@app.route("/api/labels/<path:name>", methods=["GET"])
def api_get_labels(name):
    if not (UPLOADS / name).exists():
        return jsonify({"error": "no such image"}), 404
    boxes = read_boxes(name)
    return jsonify({"name": name, "labeled": boxes is not None, "boxes": boxes or []})


@app.route("/api/labels/<path:name>", methods=["POST"])
def api_save_labels(name):
    if not (UPLOADS / name).exists():
        return jsonify({"error": "no such image"}), 404
    j = request.get_json(force=True, silent=True) or {}
    boxes = j.get("boxes", [])
    if not isinstance(boxes, list):
        return jsonify({"error": "boxes must be list"}), 400
    write_boxes(name, boxes)
    return jsonify({"ok": True, "labeled": True, "n": len(read_boxes(name) or [])})


@app.route("/api/labels/<path:name>", methods=["DELETE"])
def api_del_labels(name):
    lp = label_path(name)
    if lp.exists():
        lp.unlink()
    return jsonify({"ok": True})


@app.route("/api/image/<path:name>", methods=["DELETE"])
def api_del_image(name):
    try:
        (UPLOADS / name).unlink(missing_ok=True)
        label_path(name).unlink(missing_ok=True)
        meta = load_meta(); meta.pop(name, None); save_meta(meta)
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"ok": True, "images": list_images()})


@app.route("/api/clear", methods=["POST"])
def api_clear():
    """清空照片/标注（HTML 上的「🧹 清空全部照片和标注」按钮调用）。
    scope=all    删除全部照片 + 全部标注 (+ 训练集副本/图片尺寸缓存)
    scope=labels 只删除全部标注，保留照片
    训练进行中拒绝清空。
    """
    j = request.get_json(force=True, silent=True) or {}
    scope = str(j.get("scope", "all")).strip().lower()
    if scope not in ("all", "labels"):
        return jsonify({"error": "scope 只能是 all 或 labels"}), 400
    st = get_train_status()
    if st.get("state") in ("running", "starting"):
        return jsonify({"error": "正在训练中，请先点「停止」/等训练结束，再清空照片"}), 409
    n_img = 0
    n_lbl = 0
    try:
        if scope == "all":
            for f in list(UPLOADS.iterdir()):
                if f.is_file():
                    if f.suffix.lower() in ALLOWED:
                        n_img += 1
                    f.unlink()
        for f in list(LABELS.iterdir()):
            if f.is_file():
                if f.suffix.lower() == ".txt":
                    n_lbl += 1
                f.unlink()
        # 训练时生成的副本/缓存 → 删掉；下次训练会自动重建
        for sub in ("images", "labels"):
            shutil.rmtree(DATASET / sub, ignore_errors=True)
        if scope == "all":
            save_meta({})
    except Exception as e:
        return jsonify({"error": "清空失败: %s" % e}), 500
    return jsonify({"ok": True, "scope": scope, "deleted_images": n_img,
                    "deleted_labels": n_lbl, "images": list_images()})


# ============================================================
#  训练
# ============================================================
def _watch_train(proc, job_dir, logf):
    try:
        code = proc.wait()
    except Exception:
        code = -1
    try:
        logf.close()
    except Exception:
        pass
    prog = _read_json(Path(job_dir) / "progress.json")
    st = prog.get("state")
    with _train_lock:
        cur = _train["state"]
        if cur == "stopped":
            pass
        elif code == 0 and st == "done":
            _train["state"] = "done"
        elif st == "error":
            _train["state"] = "error"
        else:
            _train["state"] = "error"
            prog["state"] = "error"
            prog.setdefault("message", f"训练进程异常退出 (code={code})")
            try:
                (Path(job_dir) / "progress.json").write_text(json.dumps(prog, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass


@app.route("/api/train", methods=["POST"])
def api_train():
    if ANNOTATE_ONLY:
        return jsonify({"error": "这是标注模式服务器（只打标），训练请在本机训练站上进行"}), 403
    j = request.get_json(force=True, silent=True) or {}
    with _train_lock:
        if _train["state"] in ("running",):
            return jsonify({"error": "已有训练在跑，请等它结束或先点「停止」"}), 409
    try:
        epochs = int(j.get("epochs", 100))
        imgsz = int(j.get("imgsz", 640))
        batch = int(j.get("batch", 16))
        val_ratio = float(j.get("val_ratio", 0.15))
        device = str(j.get("device", "0")).strip() or "0"
        model = str(j.get("model", "yolo26n.pt")).strip() or "yolo26n.pt"
    except Exception as e:
        return jsonify({"error": f"参数错误: {e}"}), 400
    if epochs < 1 or epochs > 5000:
        return jsonify({"error": "epochs 需在 1~5000"}), 400
    if imgsz < 160 or imgsz > 1536:
        return jsonify({"error": "imgsz 需在 160~1536"}), 400
    if batch < 1 or batch > 256:
        return jsonify({"error": "batch 需在 1~256"}), 400

    res = build_dataset(val_ratio=val_ratio)
    if "error" in res:
        return jsonify(res), 400

    job_id = time.strftime("%Y%m%d_%H%M%S")
    job_dir = RUNS / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    init_prog = {"state": "starting", "epoch": 0, "epochs": epochs, "percent": 0,
                 "message": "启动中...", "train": res["train"], "val": res["val"],
                 "imgsz": imgsz, "classes": res["names"]}
    (job_dir / "progress.json").write_text(json.dumps(init_prog, ensure_ascii=False), encoding="utf-8")

    cmd = [sys.executable, str(BASE / "train_worker.py"),
           "--data", str(DATASET / "data.yaml"), "--epochs", str(epochs),
           "--imgsz", str(imgsz), "--batch", str(batch), "--device", device,
           "--model", model, "--job-dir", str(job_dir), "--name", "train_" + job_id]
    logf = open(job_dir / "train.log", "w", encoding="utf-8")
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    try:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=str(BASE), **kwargs)
    except Exception as e:
        logf.close()
        return jsonify({"error": f"无法启动训练: {e}"}), 500

    with _train_lock:
        _train.update({"state": "running", "job_dir": str(job_dir), "proc": proc})
    threading.Thread(target=_watch_train, args=(proc, job_dir, logf), daemon=True).start()
    return jsonify({"ok": True, "job_id": job_id, "train": res["train"], "val": res["val"]})


@app.route("/api/train/status")
def api_train_status():
    return jsonify(get_train_status())


@app.route("/api/train/stop", methods=["POST"])
def api_train_stop():
    with _train_lock:
        proc = _train["proc"]
        running = _train["state"] == "running"
        job_dir = _train["job_dir"]
    if not running or proc is None:
        return jsonify({"ok": False, "error": "当前没有训练在跑"})
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        else:
            proc.terminate()
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    with _train_lock:
        _train["state"] = "stopped"
    if job_dir:
        pj = Path(job_dir) / "progress.json"
        prog = _read_json(pj)
        prog["state"] = "stopped"; prog["message"] = "已手动停止"
        try:
            pj.write_text(json.dumps(prog, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    return jsonify({"ok": True})


@app.route("/api/export", methods=["POST"])
def api_export():
    if ANNOTATE_ONLY:
        return jsonify({"error": "这是标注模式服务器（只打标），不提供导出 ONNX"}), 403
    st = get_train_status()
    best = st["progress"].get("best")
    if not best or not Path(best).exists():
        return jsonify({"error": "没有找到训练好的 best.pt（先完成一次训练）"}), 400
    imgsz = int(st["progress"].get("imgsz", 640))
    try:
        r = subprocess.run([sys.executable, str(BASE / "export_worker.py"),
                            "--model", best, "--imgsz", str(imgsz)],
                           capture_output=True, text=True, timeout=900, cwd=str(BASE))
    except Exception as e:
        return jsonify({"error": f"导出失败: {e}"}), 500
    out = (r.stdout or "").strip().splitlines()
    for line in reversed(out):
        line = line.strip()
        if line.startswith("{"):
            try:
                j = json.loads(line)
                if j.get("onnx"):
                    return jsonify({"ok": True, "onnx": j["onnx"], "imgsz": imgsz})
            except Exception:
                pass
    return jsonify({"error": "导出失败", "log": ((r.stdout or "") + "\n" + (r.stderr or ""))[-3000:]}), 500


@app.route("/api/download")
def api_download():
    p = request.args.get("path", "")
    try:
        rp = Path(p).resolve()
    except Exception:
        return jsonify({"error": "bad path"}), 400
    if not str(rp).startswith(str(RUNS.resolve())) or not rp.is_file():
        return jsonify({"error": "only files under runs/ allowed"}), 403
    return send_from_directory(str(rp.parent), rp.name, as_attachment=True)


# ============================================================
#  标注包 导出 / 导入（zip：images/ + labels/ + classes.json + classes.txt）
# ============================================================
@app.route("/api/export_zip")
def api_export_zip():
    ts = time.strftime("%Y%m%d_%H%M%S")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(UPLOADS.iterdir()):
            if f.is_file() and f.suffix.lower() in ALLOWED:
                z.write(f, "images/" + f.name)
        for f in sorted(LABELS.iterdir()):
            if f.is_file() and f.suffix.lower() == ".txt":
                z.write(f, "labels/" + f.name)
        z.writestr("classes.json", json.dumps({"classes": load_cfg()["classes"]}, ensure_ascii=False, indent=1))
        # 兼容只认 classes.txt 的工具/站点：每行一个类别名（顺序 = class_id）
        z.writestr("classes.txt", "\n".join(str(c) for c in load_cfg()["classes"]) + "\n")
        z.writestr("README.txt", "标注包：images/ 原图 + labels/ YOLO txt + classes.json + classes.txt（每行一个类名，顺序=class_id）。\n在标注站里点「导入标注包」即可合并。\n")
    buf.seek(0)
    return send_file(buf, mimetype="application/zip", as_attachment=True,
                     download_name="yolo_annotations_%s.zip" % ts)


# ============================================================
#  量化校准集 导出（MaixHub 网页转换用）
#     · 尽量覆盖所有类别；各类轮流/target 配额均衡
#     · 最多 100 张（MaixHub 要求 20~100），zip 上限 < 100MB（内部按 95MB 卡）
#     · 类内按文件名排序后均匀取样 → 覆盖不同批次/角度
#     · jpg 用 ZIP_STORED（不再压缩，体积≈原图之和）+ README.txt 写各类张数
# ============================================================
@app.route("/api/export_calib_zip")
def api_export_calib_zip():
    try:
        want = int(request.args.get("n", "60"))
    except Exception:
        want = 60
    want = max(1, min(100, want))
    MAX_BYTES = 95 * 1024 * 1024        # zip 硬上限 100MB，留余量

    # 每张已标注图片包含哪些类别
    cls_imgs = {}
    img_cls = {}
    for f in sorted(UPLOADS.iterdir(), key=lambda p: p.name):
        if not f.is_file() or f.suffix.lower() not in ALLOWED:
            continue
        lp = label_path(f.name)
        if not lp.exists():
            continue
        cids = set()
        try:
            for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = ln.split()
                if parts:
                    try:
                        cids.add(int(float(parts[0])))
                    except Exception:
                        pass
        except Exception:
            pass
        for c in cids:
            cls_imgs.setdefault(c, []).append(f.name)
        img_cls[f.name] = cids

    classes = load_cfg()["classes"]
    present = sorted(cls_imgs.keys())
    if not present:
        return jsonify({"error": "没有可用的标注图片（至少要带框的标注）"}), 400

    def fsize(name):
        try:
            return (UPLOADS / name).stat().st_size
        except Exception:
            return 0

    # 配额：把目标数量尽量平均分给每个出现的类（每类至少 1 张）
    n_cls = len(present)
    total_cand = sum(len(v) for v in cls_imgs.values())
    target = min(want, total_cand)
    base, rem = divmod(target, n_cls)
    quota = {c: base + (1 if i < rem else 0) for i, c in enumerate(present)}

    chosen = []
    chosen_set = set()
    for c in present:
        L = sorted(cls_imgs[c])
        m = len(L)
        q = min(quota[c], m)
        if q <= 0:
            continue
        # 类内均匀取样：跨整个列表均匀取 q 个位置
        idxs = sorted(set(int((j + 0.5) * m / q) for j in range(q)))
        got = 0
        for i in idxs:
            nm = L[i]
            if nm not in chosen_set:
                chosen.append(nm); chosen_set.add(nm); got += 1
        if got < q:                     # 去重后不够 → 从头补齐
            for nm in L:
                if got >= q:
                    break
                if nm not in chosen_set:
                    chosen.append(nm); chosen_set.add(nm); got += 1

    def total_bytes(names):
        return sum(fsize(n) for n in names)

    # 若超数量或超体积 → 从“当前张数最多的类”里去掉最后选中的一张（每类保留至少 1 张）
    while len(chosen) > 1 and (len(chosen) > want or total_bytes(chosen) > MAX_BYTES):
        counts = {}
        for nm in chosen:
            for c in img_cls.get(nm, ()):
                counts.setdefault(c, []).append(nm)
        victim = None
        for c in sorted(counts.keys(), key=lambda c: -len(counts[c])):
            if len(counts[c]) > 1:
                victim = counts[c][-1]
                break
        if victim is None:
            victim = chosen[-1]
        chosen.remove(victim); chosen_set.discard(victim)

    if not chosen:
        return jsonify({"error": "没有可用的标注图片"}), 400

    cov = {}
    for nm in chosen:
        for c in img_cls.get(nm, ()):
            cov[c] = cov.get(c, 0) + 1

    ts = time.strftime("%Y%m%d_%H%M%S")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        # ⚠️ 只放图片！MaixHub 会按 ZIP 里的文件数算图片数，掺 README 可能被判数量不符/解码失败
        for i, nm in enumerate(chosen, 1):
            z.write(UPLOADS / nm, "calib_%03d%s" % (i, Path(nm).suffix.lower()))
    buf.seek(0)
    # 类别覆盖信息放到响应头（不放进 zip）
    cov_txt = ",".join("%s:%d" % (c, cov[c]) for c in sorted(cov))
    resp = send_file(buf, mimetype="application/zip", as_attachment=True,
                     download_name="yolo_calib_%d_%s.zip" % (len(chosen), ts))
    try:
        resp.headers["X-Calib-Images"] = str(len(chosen))
        resp.headers["X-Calib-Classes"] = cov_txt.encode("ascii", "ignore").decode() or "ok"
    except Exception:
        pass
    return resp


@app.route("/api/import_zip", methods=["POST"])
def api_import_zip():
    f = request.files.get("file")
    if f is None:
        return jsonify({"error": "没有文件（表单字段名应为 file）"}), 400
    try:
        zf = zipfile.ZipFile(io.BytesIO(f.read()))
    except Exception as e:
        return jsonify({"error": "不是有效的 zip: %s" % e}), 400
    added_img = 0
    added_lbl = 0
    old_classes = list(load_cfg()["classes"])
    zip_classes = []
    with zf:
        names = zf.namelist()
        # 标注包自带的类别表：优先 classes.json；没有就读 classes.txt（每行一个类名，顺序=class_id）
        if "classes.json" in names:
            try:
                zc = json.loads(zf.read("classes.json").decode("utf-8")).get("classes", [])
                zip_classes = [str(c).strip() for c in zc if str(c).strip()]
            except Exception:
                zip_classes = []
        if not zip_classes and "classes.txt" in names:
            try:
                raw_txt = zf.read("classes.txt").decode("utf-8-sig", "replace")
                zip_classes = [ln.strip() for ln in raw_txt.splitlines() if ln.strip()]
            except Exception:
                zip_classes = []
        for n in names:
            if n.endswith("/"):
                continue
            base = Path(n).name
            if not base:
                continue
            low = n.lower()
            if low.startswith("images/") or low.startswith("uploads/"):
                if Path(base).suffix.lower() in ALLOWED:
                    (UPLOADS / base).write_bytes(zf.read(n))
                    added_img += 1
            elif low.startswith("labels/"):
                if base.lower().endswith(".txt"):
                    (LABELS / base).write_bytes(zf.read(n))
                    added_lbl += 1
    # 标注包里的类别表 = 这些标签 class_id 的权威定义 → 以它为准覆盖本地类别
    if zip_classes:
        classes = zip_classes
        save_cfg({"classes": classes})
    else:
        classes = old_classes
    new_classes = [c for c in classes if c not in old_classes]
    return jsonify({"ok": True, "images": added_img, "labels": added_lbl,
                    "new_classes": new_classes, "classes": classes,
                    "old_classes": old_classes, "images_state": list_images()})


# ============================================================
#  远程训练：YoloTrain 作为 GPU 训练节点（worker）接入 Collaboration
#  由 Collaboration 管理端「远程训练」页下发任务，本机出站长轮询领取并回传进度
# ============================================================


def _zip_dataset_bytes():
    """把 build_dataset() 生成的 DATASET 目录（data.yaml + images/ + labels/）打包为 zip。"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(DATASET.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(DATASET).as_posix())
    return buf.getvalue()


@app.route("/api/remote/status")
def api_remote_status():
    """当前 YoloTrain 训练节点与 Collaboration 的连接状态（节点信息、当前任务进度、最近任务）。"""
    if ANNOTATE_ONLY:
        return jsonify({"connected": False, "server": "", "name": "", "worker_id": "", "jobs": [],
                        "running_job": None, "server_ok": False, "error": "这是标注模式服务器，不提供训练"})
    return jsonify(REMOTE_BRIDGE.status())


@app.route("/api/remote/connect", methods=["POST"])
def api_remote_connect():
    """用 Collaboration 管理端「远程训练」页生成的「训练节点」一次性配对码注册本机为 GPU 训练端。"""
    if ANNOTATE_ONLY:
        return jsonify({"error": "这是标注模式服务器，不提供训练"}), 403
    j = request.get_json(force=True, silent=True) or {}
    try:
        st = REMOTE_BRIDGE.connect(str(j.get("server", "")), str(j.get("code", "")), str(j.get("name", "")))
    except RemoteBridgeError as exc:
        return jsonify({"error": exc.message}), exc.status
    return jsonify({"ok": True, **st})


@app.route("/api/remote/disconnect", methods=["POST"])
def api_remote_disconnect():
    """断开连接：吊销训练节点凭证、停止长轮询并删除本地保存的 token。"""
    result = REMOTE_BRIDGE.disconnect()
    return jsonify({**result, "status": REMOTE_BRIDGE.status()})


@app.route("/api/remote/dataset.zip")
def api_remote_dataset_zip():
    """把当前「已标注」图片按 train/val 切分后导出为可用于 Collaboration 管理端下发的数据集 zip。"""
    if ANNOTATE_ONLY:
        return jsonify({"error": "这是标注模式服务器，不提供训练"}), 403
    try:
        val_ratio = float(request.args.get("val_ratio", 0.15))
    except Exception:
        val_ratio = 0.15
    val_ratio = max(0.05, min(0.5, val_ratio))
    with _dataset_lock:
        res = build_dataset(val_ratio=val_ratio)
        if "error" in res:
            return jsonify(res), 400
        zip_bytes = _zip_dataset_bytes()
    dataset_name = "yolotrain_dataset_" + time.strftime("%Y%m%d_%H%M%S") + ".zip"
    resp = send_file(io.BytesIO(zip_bytes), mimetype="application/zip", as_attachment=True, download_name=dataset_name)
    resp.headers["X-Dataset-Train"] = str(res["train"])
    resp.headers["X-Dataset-Val"] = str(res["val"])
    resp.headers["Cache-Control"] = "no-store"
    return resp


if __name__ == "__main__":
    host = os.environ.get("YOLO_WEB_HOST", "127.0.0.1")
    port = int(os.environ.get("YOLO_WEB_PORT", "7860"))
    mode = "标注-only 模式（云端协作用，无训练）" if ANNOTATE_ONLY else "标注+训练模式"
    print(f" * YOLO 标注站 [{mode}]:  http://{host}:{port}")
    app.run(host=host, port=port, threaded=True, debug=False, use_reloader=False)
