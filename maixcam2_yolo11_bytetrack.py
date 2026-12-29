# -*- coding: utf-8 -*-
# =====================================================================
#  MaixCAM2 · YOLO11n + ByteTracker —— 带 ID / 轨迹的检测脚本
# =====================================================================
#  做了什么：
#    1) nn.YOLO11 每帧检测 red_piece / white_piece
#    2) 把检测结果喂给 maix.tracker.ByteTracker → 得到带稳定 ID 的轨迹
#    3) 画框 + 居中点轨迹尾巴 + 标签（#ID 类别 置信度）
#       ★ 每个 track.id 一种颜色（框 / 文字 / 轨迹点 同色）
#    4) 每秒终端打印: 帧率 / 本帧检出数 / 活跃轨迹数 / 每条轨迹的 ID+类别+置信度
#       + 新轨迹出现 [NEW] / 轨迹消失 [GONE] 的事件
#
#  用法：MaixVision 打开本脚本 → 运行（模型 .mud 路径在下面 MODEL_PATH 里改）
#  注意：maix.tracker 模块需要较新的 MaixPy 固件；没有会在终端提示。
# =====================================================================

from maix import camera, display, image, nn, app, time
try:
    from maix import tracker
except Exception:
    tracker = None

# ---------------- 配置 ----------------
MODEL_PATH = "/root/models/model_13328.mud"   # ← 你板上的 .mud 路径
# 模型类型: "yolo11" 或 "yolo26"（换成 yolo26 训出来的 .mud 时改成 "yolo26"）
#   nn.YOLO26 需要 MaixPy >= 4.12.5；旧固件没有 nn.YOLO26 会在下面提示
MODEL_KIND = "yolo11"
CONF_TH = 0.30        # YOLO 检出阈值（先给 tracker 多一点候选，它会按置信度分级匹配）
IOU_TH = 0.45         # YOLO 的 NMS IoU 阈值

# ---- ByteTracker 参数 (max_lost_buff_num, track_thresh, high_thresh, match_thresh, max_history) ----
MAX_LOST = 30         # 轨迹丢了之后还保留多少帧（~0.7~1 秒；跟丢了才会删除）
TRACK_THRESH = 0.40   # 第一轮关联用的置信度门限
HIGH_THRESH = 0.60    # 新建一条轨迹需要的最低置信度
MATCH_THRESH = 0.80   # 匹配阈值：两帧 IoU < 0.8 才认为还是同一个物体(与官方例程同值)
MAX_HISTORY = 30      # 轨迹历史点数（轨迹尾巴长度）

# 每个 track.id 一种颜色（按 id 轮流取）
TRACK_RGB = [
    (255, 80, 80),   (80, 200, 120),  (80, 160, 255),  (255, 200, 0),
    (230, 110, 255), (0, 220, 220),   (255, 140, 60),  (170, 255, 80),
    (255, 110, 180), (140, 160, 255), (200, 240, 90),  (90, 255, 230),
    (255, 255, 255), (180, 140, 90),  (255, 90, 200),  (120, 220, 255),
]


def track_color(tid):
    r, g, b = TRACK_RGB[int(tid) % len(TRACK_RGB)]
    return image.Color.from_rgb(r, g, b)


def label_of(labels, cid):
    try:
        return str(labels[int(cid)])
    except Exception:
        return str(cid)


def main():
    print("=" * 60)
    print("MaixCAM2 · YOLO11n + ByteTracker（ID / 轨迹）")
    print("=" * 60)
    print("model:", MODEL_PATH, " kind:", MODEL_KIND)

    if tracker is None:
        print("[ERR] 当前 MaixPy 没有 maix.tracker 模块（升级固件/MaixPy 后再试）")
        return

    # ---- 加载模型（YOLO11 或 YOLO26，由 MODEL_KIND 决定） ----
    if MODEL_KIND == "yolo26" and not hasattr(nn, "YOLO26"):
        print("[ERR] 当前 MaixPy 没有 nn.YOLO26（需要 MaixPy >= 4.12.5，先升级固件）")
        return
    try:
        if MODEL_KIND == "yolo26":
            det = nn.YOLO26(model=MODEL_PATH, dual_buff=True)
        else:
            det = nn.YOLO11(model=MODEL_PATH, dual_buff=True)
    except Exception as e:
        print("[ERR] 加载模型失败:", repr(e))
        print("  - 检查 MODEL_PATH 是否就是板上的 .mud 路径:", MODEL_PATH)
        print("  - 确认 .mud 和所有 .axmodel 都在 /root/models/ 下")
        return

    try:
        print("labels:", det.labels)
    except Exception:
        print("labels: (无法读取)")
    print("input:", det.input_width(), "x", det.input_height(), det.input_format())
    print("tracker: max_lost=%d track_thresh=%.2f high_thresh=%.2f match_thresh=%.2f max_history=%d"
          % (MAX_LOST, TRACK_THRESH, HIGH_THRESH, MATCH_THRESH, MAX_HISTORY))

    cam = camera.Camera(det.input_width(), det.input_height(), det.input_format())
    disp = display.Display()

    bt = tracker.ByteTracker(MAX_LOST, TRACK_THRESH, HIGH_THRESH, MATCH_THRESH, MAX_HISTORY)

    n_frames = 0
    last_report = time.time()
    prev_ids = set()

    while not app.need_exit():
        img = cam.read()
        objs = det.detect(img, conf_th=CONF_TH, iou_th=IOU_TH)

        # ---- YOLO 结果 → tracker.Object 列表 ----
        # 注意: MaixPy 的 nn.Objects 只能按整数下标取 / for 迭代，不支持切片 !
        tobjs = []
        n_det = 0
        for o in objs:
            n_det += 1
            tobjs.append(tracker.Object(int(o.x), int(o.y), int(o.w), int(o.h),
                                        int(o.class_id), float(o.score)))

        # ---- 更新轨迹 ----
        tracks = bt.update(tobjs)

        active = []
        for t in tracks:
            if t.lost:
                continue
            if len(t.history) == 0:
                continue
            o = t.history[-1]                 # 最新位置
            c = track_color(t.id)             # ★ 按 track.id 取色
            # 轨迹尾巴：历史位置的中心点，用同一个颜色
            for p in t.history:
                img.draw_circle(p.x + p.w // 2, p.y + p.h // 2, 2, c, -1)
            # 框 + 标签(#ID 类别 置信度)
            img.draw_rect(o.x, o.y, o.w, o.h, color=c, thickness=2)
            img.draw_string(o.x, max(0, o.y - 16),
                            "#%d %s %.2f" % (int(t.id), label_of(det.labels, o.class_id), t.score),
                            color=c, scale=1)
            active.append(t)

        # ---- 事件日志：新轨迹 / 消失的轨迹 ----
        ids = set(int(t.id) for t in active)
        new_ids = ids - prev_ids
        gone_ids = prev_ids - ids
        if new_ids:
            print("[NEW] tracks:", sorted(new_ids))
        if gone_ids:
            print("[GONE] tracks:", sorted(gone_ids))
        prev_ids = ids

        disp.show(img)

        # ---- 每秒打印一次: fps / 检出 / 活跃轨迹 / 各轨迹 ----
        n_frames += 1
        now = time.time()
        if now - last_report >= 1.0:
            fps = n_frames / (now - last_report)
            n_frames = 0
            last_report = now
            msg = "[%.1f fps] det=%d tracks=%d" % (fps, n_det, len(active))
            for t in active[:6]:
                o = t.history[-1]
                msg += " | #%d %s %.2f" % (int(t.id), label_of(det.labels, o.class_id), t.score)
            print(msg)

    print("退出")


if __name__ == "__main__":
    main()
