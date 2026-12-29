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


def metric_score(metrics: dict) -> float | None:
    """自动寻优评分：优先验证集 mAP50-95，其次 mAP50，最后取第一个数值指标。"""
    if not isinstance(metrics, dict):
        return None
    for key in ("metrics/mAP50-95(B)", "metrics/mAP50(B)", "fitness"):
        try:
            value = float(metrics.get(key))
        except (TypeError, ValueError):
            continue
        return value
    for value in metrics.values():
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def run_simulate(args, report) -> int:
    epochs = max(1, int(args.epochs))
    seconds = max(0.5, float(args.sim_seconds))
    per_epoch = seconds / epochs
    auto_best = bool(getattr(args, "auto_best", False))
    patience = max(1, int(getattr(args, "patience", 0) or 0)) if auto_best else 0
    report(state="running", epoch=0, epochs=epochs, percent=0.0, auto_best=auto_best,
           message="[simulate] 准备自动寻优训练" if auto_best else "[simulate] 准备训练")
    for ep in range(1, epochs + 1):
        time.sleep(per_epoch)
        percent = round(ep * 100.0 / epochs, 2)
        metrics = {"metrics/mAP50(B)": round(0.5 + 0.3 * ep / epochs, 4), "metrics/mAP50-95(B)": round(0.3 + 0.2 * ep / epochs, 4)}
        message = "epoch %d/%d" % (ep, epochs)
        if auto_best:
            message = "自动寻优 · 第 %d/%d 轮 · 当前最优 %.4f" % (ep, epochs, metrics["metrics/mAP50-95(B)"])
        report(
            state="running", epoch=ep, epochs=epochs, percent=percent,
            metrics=metrics, auto_best=auto_best, best_epoch=ep, best_score=metrics["metrics/mAP50-95(B)"],
            message=message,
        )
    final_metrics = {"metrics/mAP50(B)": 0.8, "metrics/mAP50-95(B)": 0.5}
    report(
        state="done", epoch=epochs, epochs=epochs, percent=100.0,
        message="自动寻优完成（模拟）" if auto_best else "训练完成（模拟）",
        result={
            "simulated": True, "best_weights": "simulated://weights/best.pt", "last_weights": "simulated://weights/last.pt",
            "save_dir": str(Path(args.job_dir) / "run"), "run_name": args.name, "model": args.model, "imgsz": args.imgsz,
            "auto_best": auto_best, "early_stopped": False, "best_epoch": epochs,
            "best_fitness": final_metrics["metrics/mAP50-95(B)"], "epochs": epochs, "patience": patience,
        },
        metrics=final_metrics,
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
    ap.add_argument("--auto-best", action="store_true", help="一键训练到最佳：验证集早停并按最优权重收尾")
    ap.add_argument("--patience", type=int, default=0, help="自动寻优早停耐心轮数（0=按总轮次自动计算）")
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

    auto_best = bool(args.auto_best)
    epochs = max(1, int(args.epochs))
    patience = 0
    if auto_best:
        patience = int(args.patience or 0)
        if patience <= 0:
            patience = max(20, min(60, round(epochs * 0.1)))
    report(state="starting", epoch=0, epochs=epochs, percent=0, auto_best=auto_best,
           message=("自动寻优 · 最多 %d 轮，验证指标 %d 轮无提升即早停" % (epochs, patience))
           if auto_best else "正在导入 ultralytics / torch ...")
    try:
        import torch  # noqa: F401
        from ultralytics import YOLO

        model_path = resolve_model(args.model, args.weights_dir)
        report(state="starting", epoch=0, epochs=epochs, percent=0, message="加载模型 " + model_path)
        model = YOLO(model_path)
        best_score = None
        best_epoch = 0
        best_metrics: dict = {}
        last_metrics: dict = {}

        def on_fit_epoch_end(trainer):
            nonlocal best_score, best_epoch, best_metrics, last_metrics
            try:
                ep = int(trainer.epoch) + 1
                total = int(trainer.epochs) or epochs
                metrics = {}
                for k, v in (getattr(trainer, "metrics", None) or {}).items():
                    try:
                        metrics[k] = float(v)
                    except Exception:
                        pass
                last_metrics = dict(metrics)
                score = metric_score(metrics)
                if score is not None and (best_score is None or score > best_score):
                    best_score = score
                    best_epoch = ep
                    best_metrics = dict(metrics)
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
                message = "epoch %d/%d" % (ep, total)
                if auto_best:
                    message = "自动寻优 · 第 %d/%d 轮" % (ep, total)
                    if best_epoch:
                        message += " · 当前最优第 %d 轮 %.4f" % (best_epoch, best_score)
                report(state="running", epoch=ep, epochs=total,
                       percent=round(ep * 100.0 / total, 2),
                       metrics=metrics, losses=losses, auto_best=auto_best,
                       best_epoch=best_epoch, best_score=best_score,
                       best_metrics=best_metrics, message=message)
            except Exception:
                traceback.print_exc()

        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        train_kwargs = dict(
            data=args.data,
            epochs=epochs,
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
        if auto_best:
            train_kwargs["patience"] = patience
        model.train(**train_kwargs)
        trainer = getattr(model, "trainer", None)
        trained_epochs = max(1, min(epochs, int(getattr(trainer, "epoch", epochs - 1)) + 1))
        early_stopped = bool(auto_best and trained_epochs < epochs)
        save_dir = str(getattr(model.trainer, "save_dir", ""))
        best = str(Path(save_dir) / "weights" / "best.pt")
        last = str(Path(save_dir) / "weights" / "last.pt")
        final_metrics = best_metrics if (auto_best and best_metrics) else last_metrics
        message = "训练完成"
        if auto_best:
            message = "自动寻优完成"
            if early_stopped:
                message += "（验证指标连续 %d 轮无提升，第 %d 轮早停）" % (patience, trained_epochs)
            else:
                message += "（已训练至 %d 轮上限）" % epochs
            if best_epoch:
                message += "，最优第 %d 轮" % best_epoch
        result = {
            "best_weights": best, "last_weights": last, "save_dir": save_dir, "run_name": args.name,
            "model": args.model, "imgsz": args.imgsz, "auto_best": auto_best,
            "early_stopped": early_stopped, "best_epoch": best_epoch or trained_epochs,
            "best_fitness": best_score, "epochs": trained_epochs, "requested_epochs": epochs,
            "patience": patience if auto_best else None,
        }
        report(
            state="done", epoch=trained_epochs, epochs=epochs, percent=100.0, message=message,
            result=result, metrics=final_metrics,
        )
        return 0
    except Exception as exc:
        traceback.print_exc()
        report(state="error", message=str(exc), traceback=traceback.format_exc()[-2000:])
        return 1


if __name__ == "__main__":
    sys.exit(main())
