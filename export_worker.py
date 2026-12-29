#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 best.pt 导出为 ONNX（给 MaixHub 网页转换用）"""
import argparse, json, sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=12)
    args = ap.parse_args()
    try:
        from ultralytics import YOLO
        m = YOLO(args.model)
        # ★ YOLO26：MaixHub 的 yolo26 转换 profile 需要 one2one(端到端) 分支的节点。
        #   ultralytics 只有在 nms=False 时才导出 end2end(one2one) 图；
        #   不传的话默认 nms=None → 只导出 one2many 分支 → MaixHub 报
        #   "yolo26 Detect profile does not match this ONNX; missing one2one_cv2/cv3 ..."
        #   YOLO11 的 Detect 头没有 one2one_cv2 → 保持原样(不传 nms)。
        kw = {}
        try:
            if hasattr(m.model.model[-1], "one2one_cv2"):
                kw["nms"] = False
        except Exception:
            pass
        out = m.export(format="onnx", imgsz=args.imgsz, opset=args.opset, **kw)
        print(json.dumps({"onnx": str(out), "end2end": bool(kw.get("nms") is False)}, ensure_ascii=False))
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(json.dumps({"error": str(e)}, ensure_ascii=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
