#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""远程训练子进程：在远程 GPU 主机上执行一次 YOLO 训练，并持续写入 progress.json。

由 remote_worker.py 启动：
    python remote_trainer.py --data <dataset/data.yaml> --epochs 100 --imgsz 640 \
        --batch 16 --device 0 --model yolo26n.pt --job-dir <job_dir> --name <job_id>

--simulate 时不加载 torch/ultralytics，按固定时长模拟训练进度，用于联调与自动化测试。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path


def write_json(path: Path, obj: dict) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def resolve_model(model: str, weights_dir: str) -> str:
    """模型权重：优先使用 weights-dir 下同名本地权重文件，否则交给 ultralytics 按名称解析。"""
    if weights_dir:
        cand = Path(weights_dir) / model
        if cand.is_file():
            return str(cand)
    return model


def run_simulate(args, report) -> int:
    epochs = max(1, int(args.epochs))
    seconds = max(0.5, float(args.sim_seconds))
    per_epoch = seconds / epochs
    report(state="running", epoch=0, epochs=epochs, percent=0.0, message="[simulate] 准备训练")
    for ep in range(1, epochs + 1):
        time.sleep(per_epoch)
        percent = round(ep * 100.0 / epochs, 2)
        report(
            state="running", epoch=ep, epochs=epochs, percent=percent,
            metrics={"metrics/mAP50(B)": round(0.5 + 0.3 * ep / epochs, 4), "metrics/mAP50-95(B)": round(0.3 + 0.2 * ep / epochs, 4)},
            message="epoch %d/%d" % (ep, epochs),
        )
    report(
        state="done", epoch=epochs, epochs=epochs, percent=100.0, message="训练完成（模拟）",
        result={
            "simulated": True, "best_weights": "simulated://weights/best.pt", "last_weights": "simulated://weights/last.pt",
            "save_dir": str(Path(args.job_dir) / "run"), "run_name": args.name, "model": args.model, "imgsz": args.imgsz,
        },
        metrics={"metrics/mAP50(B)": 0.8, "metrics/mAP50-95(B)": 0.5},
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="远程 YOLO 训练子进程")
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--job-dir", required=True)
    ap.add_argument("--name", default="train")
    ap.add_argument("--weights-dir", default="")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--sim-seconds", type=float, default=6.0)
    args = ap.parse_args()

    job = Path(args.job_dir)
    job.mkdir(parents=True, exist_ok=True)
    prog = job / "progress.json"
    t0 = time.time()

    def report(**kw):
        obj = {"ts": round(time.time(), 1), "elapsed": round(time.time() - t0, 1)}
        obj.update(kw)
        write_json(prog, obj)

    if args.simulate:
        try:
            return run_simulate(args, report)
        except Exception as exc:
            traceback.print_exc()
            report(state="error", message=str(exc))
            return 1

    report(state="starting", epoch=0, epochs=args.epochs, percent=0, message="正在导入 ultralytics / torch ...")
    try:
        import torch  # noqa: F401
        from ultralytics import YOLO

        model_path = resolve_model(args.model, args.weights_dir)
        report(state="starting", epoch=0, epochs=args.epochs, percent=0, message="加载模型 " + model_path)
        model = YOLO(model_path)

        def on_fit_epoch_end(trainer):
            try:
                ep = int(trainer.epoch) + 1
                total = int(trainer.epochs) or args.epochs
                metrics = {}
                for k, v in (getattr(trainer, "metrics", None) or {}).items():
                    try:
                        metrics[k] = float(v)
                    except Exception:
                        pass
                losses = {}
                try:
                    li = getattr(trainer, "loss_items", None)
                    names = getattr(trainer, "loss_names", None) or []
                    if li is not None:
                        for i, x in enumerate(li):
                            nm = names[i] if i < len(names) else ("loss%d" % i)
                            losses[nm] = round(float(x), 5)
                except Exception:
                    pass
                report(state="running", epoch=ep, epochs=total,
                       percent=round(ep * 100.0 / total, 2),
                       metrics=metrics, losses=losses, message="epoch %d/%d" % (ep, total))
            except Exception:
                traceback.print_exc()

        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            project=str(job),
            name=args.name,
            exist_ok=True,
            verbose=True,
            seed=42,
            plots=True,
        )
        save_dir = str(getattr(model.trainer, "save_dir", ""))
        best = str(Path(save_dir) / "weights" / "best.pt")
        last = str(Path(save_dir) / "weights" / "last.pt")
        report(
            state="done", epoch=args.epochs, epochs=args.epochs, percent=100.0, message="训练完成",
            result={"best_weights": best, "last_weights": last, "save_dir": save_dir, "run_name": args.name, "model": args.model, "imgsz": args.imgsz},
        )
        return 0
    except Exception as exc:
        traceback.print_exc()
        report(state="error", message=str(exc), traceback=traceback.format_exc()[-2000:])
        return 1


if __name__ == "__main__":
    sys.exit(main())
