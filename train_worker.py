#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
训练子进程：ultralytics YOLO 训练（默认 yolo26n.pt），每个 epoch 把进度写入 progress.json
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--job-dir", required=True)
    ap.add_argument("--name", default="train")
    args = ap.parse_args()

    job = Path(args.job_dir)
    prog = job / "progress.json"
    t0 = time.time()

    def report(**kw):
        obj = {"ts": round(time.time(), 1), "elapsed": round(time.time() - t0, 1)}
        obj.update(kw)
        write_json(prog, obj)

    report(state="starting", epoch=0, epochs=args.epochs, percent=0, message="正在导入 ultralytics / torch ...")
    try:
        import torch
        info = {"torch": torch.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
        print("[worker] torch", torch.__version__, "cuda", info["cuda_available"], info["cuda_device"], flush=True)
        report(state="starting", epoch=0, epochs=args.epochs, percent=0,
               message="加载模型 " + args.model, torch=info)

        from ultralytics import YOLO
        model = YOLO(args.model)

        def on_fit_epoch_end(trainer):
            try:
                ep = int(trainer.epoch) + 1
                total = int(trainer.epochs)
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
        report(state="done", epoch=args.epochs, epochs=args.epochs, percent=100,
               message="训练完成", best=best, last=last, save_dir=save_dir,
               imgsz=args.imgsz, model=args.model, data=args.data)
        print("[worker] DONE best =", best, flush=True)
    except Exception as e:
        traceback.print_exc()
        report(state="error", message=str(e), traceback=traceback.format_exc()[-2000:])
        sys.exit(1)


if __name__ == "__main__":
    main()
