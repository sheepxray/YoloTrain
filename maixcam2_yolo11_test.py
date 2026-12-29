# -*- coding: utf-8 -*-
# =====================================================================
#  MaixCAM2 · YOLO11n 检测验证脚本（red_piece / white_piece）
# =====================================================================
# 用法：
#   1) 把训练好的 best.onnx 上传到 MaixHub →「网页转换 YOLO 模型」
#        平台 = MaixCAM2   模型 = YOLO11   输入尺寸 = 640
#      下载得到的 zip（里面有  xxx.mud + xxx_npu.axmodel + xxx_vnpu.axmodel）
#   2) 用 MaixVision 的文件管理，把 .mud 和所有 .axmodel 传到板子 /root/models/
#   3) 把下面 MODEL_PATH 改成你板上的 .mud 路径（比如 /root/models/best.mud）
#   4) MaixVision 打开本脚本 → 运行
#
#  注意：nn.YOLO11 需要 MaixPy >= 4.7.0（旧固件先升级）
# =====================================================================

from maix import camera, display, image, nn, app, time

# ---------------- 配置 ----------------
MODEL_PATH = "/root/models/best.mud"   # ← 改成你上传后的 .mud 路径
CONF_TH = 0.50                          # 置信度阈值：越小框越多（误检也变多）
IOU_TH = 0.45                           # NMS IoU 阈值
MAX_BOXES = 30                          # 最多画多少个框（防极端情况刷屏）

# 类别颜色表（按 class_id 循环）
try:
    COLORS = [
        image.Color.from_rgb(255, 70, 70),    # 0 red_piece   → 红
        image.Color.from_rgb(80, 170, 255),   # 1 white_piece → 蓝
        image.Color.from_rgb(90, 230, 120),
        image.Color.from_rgb(255, 200, 0),
    ]
except Exception:
    COLORS = [image.COLOR_RED, image.COLOR_BLUE, image.COLOR_GREEN]


def color_for(cid):
    return COLORS[cid % len(COLORS)]


def label_of(labels, cid):
    try:
        return str(labels[cid])
    except Exception:
        return str(cid)


def main():
    print("=" * 50)
    print("MaixCAM2 · YOLO11n 检测验证")
    print("=" * 50)
    print("model:", MODEL_PATH)

    # ---- 加载模型（加载失败时把原因说清楚） ----
    try:
        det = nn.YOLO11(model=MODEL_PATH, dual_buff=True)
    except Exception as e:
        print("[ERR] 加载模型失败:", repr(e))
        print("  - 检查 MODEL_PATH 是否就是板上的 .mud 路径:", MODEL_PATH)
        print("  - 确认 .mud 和所有 .axmodel 都在 /root/models/ 下")
        print("  - 确认 MaixPy 版本 >= 4.7.0（有 nn.YOLO11）")
        return

    try:
        print("labels:", det.labels)
    except Exception:
        print("labels: (无法读取)")
    print("input:", det.input_width(), "x", det.input_height(), det.input_format())

    cam = camera.Camera(det.input_width(), det.input_height(), det.input_format())
    disp = display.Display()

    n_frames = 0
    last_report = time.time()

    while not app.need_exit():
        img = cam.read()
        objs = det.detect(img, conf_th=CONF_TH, iou_th=IOU_TH)

        # 注意: MaixPy 的 nn.Objects 只能按整数下标取 (objs[i]) —— 不支持切片 objs[:N]
        # 这里用 for 迭代 + 手动计数，避开切片
        cnt = 0
        best = None
        for o in objs:
            cnt += 1
            if best is None or o.score > best.score:
                best = o
            if cnt <= MAX_BOXES:
                cid = int(o.class_id)
                c = color_for(cid)
                name = label_of(det.labels, cid)
                img.draw_rect(o.x, o.y, o.w, o.h, color=c, thickness=2)
                img.draw_string(o.x, max(0, o.y - 16), "%s %.2f" % (name, o.score), color=c, scale=1)

        disp.show(img)

        # 每秒打印一次：帧率 / 检出数 / 最高分目标
        n_frames += 1
        now = time.time()
        if now - last_report >= 1.0:
            fps = n_frames / (now - last_report)
            n_frames = 0
            last_report = now
            msg = "[%.1f fps] %d objs" % (fps, cnt)
            if best is not None:
                msg += " | best: %s %.2f @ (%d,%d,%d,%d)" % (
                    label_of(det.labels, int(best.class_id)), best.score,
                    best.x, best.y, best.w, best.h)
            print(msg)

    print("退出")


if __name__ == "__main__":
    main()
