# -*- coding: utf-8 -*-
# =====================================================================
#  MaixCAM2 · YOLO26 + DeepSORT（纯 Python 实现）带 ID / 轨迹的检测脚本
# =====================================================================
#  模型：/root/models/model_13374.mud  （MaixHub YOLO26 转换，5 类）
#
#  说明（重要）：
#   · MaixPy 自带的是 maix.tracker.ByteTracker，没有现成 DeepSORT；
#   · 本脚本自己实现了 DeepSORT 那一套：
#        卡尔曼滤波预测 + 外观特征余弦距离 + 匈牙利匹配 + 级联/IOU 回退 +
#        Tentative→Confirmed（N_INIT 帧确认）+ MAX_AGE 帧丢失容忍 + 轨迹尾巴
#   · 针对『低分 + 类别抖动』：CONF_TH 降到 0.15；N_INIT=4 多帧确认转正；
#     每条轨迹对最近 VOTE_WINDOW 次观测做『按置信度加权的类别投票』来定显示类别；
#     类别不再作为硬门槛（只加 CLASS_PEN 代价）→ 偶尔一帧认错不会把 ID 杀掉。
#   · 真正 DeepSORT 的『deep』是 ReID CNN 输出的 128 维 embedding；
#     开发板没有现成棋子 ReID 模型，这里用『颜色直方图(64维)+L2归一化』
#     作为外观特征代替（crop → resize 12x12 → 4x4x4 RGB 直方图）。
#     同时把类别 class_id 当作硬约束（不同类不匹配）。
#     若 USE_APPEARANCE=False → 退化为 SORT（只靠 IoU/运动）。
#
#  用法：把 model_13374.mud / _npu.axmodel / _vnpu.axmodel 放 /root/models/；
#        MaixVision 打开本脚本运行（需要 MaixPy >= 4.12.5，有 nn.YOLO26）。
# =====================================================================

from maix import camera, display, image, nn, app, time
import math

# ---------------- 模型 / 检测配置 ----------------
MODEL_PATH = "/root/models/model_13374.mud"   # ← 板上 .mud 路径（yolo26 转换出来的）
MODEL_KIND = "yolo26"                         # "yolo26" → nn.YOLO26；"yolo11" → nn.YOLO11
CONF_TH = 0.15        # ★ 降低：低分框也送进跟踪器（靠下面的多帧确认/投票过滤误检）
IOU_TH = 0.45         # NMS IoU 阈值
MAX_DET = 20          # 单帧最多处理多少个检测

# ---------------- DeepSORT 参数 ----------------
MAX_AGE = 45          # 轨迹丢了之后最多保留多少帧（约 1.5 秒 @30fps）
N_INIT = 4            # ★ 新轨迹连续命中多少帧后『转正』——给模型几帧时间确认（4 ≈ 0.1 秒）
VOTE_WINDOW = 15      # ★ 类别投票窗口：用最近多少次观测（按置信度加权）决定显示类别
CLASS_PEN = 0.12      # ★ 检测类别与当前投票类别不一致时的匹配代价惩罚（不再硬性拒绝）
MAX_COS_DIST = 0.45   # 外观余弦距离门限（> 此值且 IoU 也很差就不匹配）
GATE_IOU = 0.15       # 预测框与检测框 IoU 低于此值 → 运动上不可信
W_APP = 0.6           # 代价权重：外观
W_IOU = 0.4           # 代价权重：运动(IoU)
NN_BUDGET = 20        # 每条轨迹保留最近多少个外观特征
MAX_HISTORY = 30      # 轨迹尾巴长度（点数）
USE_APPEARANCE = True # False → 不提取颜色直方图（退化成 SORT）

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


# =====================================================================
#  外观特征：颜色直方图（代替 ReID CNN 的 embedding）
# =====================================================================
def appearance_feature(img, x, y, w, h):
    """从 img 的 (x,y,w,h) 框内 crop → resize 12x12 → RGB 4x4x4=64 维直方图 → L2 归一化。
    失败 / 关闭外观时返回 None（此时 _app_dist 返回 1.0，门限只用 IoU）。"""
    if not USE_APPEARANCE:
        return None
    try:
        W = img.width(); H = img.height()
        x0 = max(0, int(x)); y0 = max(0, int(y))
        x1 = min(W, int(x + w)); y1 = min(H, int(y + h))
        cw = x1 - x0; ch = y1 - y0
        if cw < 4 or ch < 4:
            return None
        crop = img.crop(x0, y0, cw, ch)
        small = crop.resize(12, 12)
        data = small.to_bytes()
        n_px = 12 * 12
        step = len(data) // n_px
        if step < 3:
            return None
        hist = [0.0] * 64
        for k in range(n_px):
            i = k * step
            r = data[i] >> 6; g = data[i + 1] >> 6; b = data[i + 2] >> 6
            hist[(r << 4) | (g << 2) | b] += 1.0
        s = math.sqrt(sum(v * v for v in hist))
        if s <= 0:
            return None
        return [v / s for v in hist]
    except Exception:
        return None


# =====================================================================
#  小工具：向量 / 矩阵 (纯 Python，不用 numpy)
# =====================================================================
def _zeros(n, m):
    return [[0.0] * m for _ in range(n)]


def _eye(n):
    a = _zeros(n, n)
    for i in range(n):
        a[i][i] = 1.0
    return a


def _mm(A, B):
    n = len(A); k = len(B); m = len(B[0])
    C = _zeros(n, m)
    for i in range(n):
        Ai = A[i]; Ci = C[i]
        for t in range(k):
            a = Ai[t]
            if a != 0.0:
                Bt = B[t]
                for j in range(m):
                    Ci[j] += a * Bt[j]
    return C


def _mv(A, v):
    return [sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A))]


def _T(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def _sub(A, B):
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def _inv(A):
    """高斯-约当求逆（用于 4x4 的 innovation 协方差）"""
    n = len(A)
    M = [list(A[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[piv][c]) < 1e-12:
            M[piv][c] = 1e-12
        M[c], M[piv] = M[piv], M[c]
        d = M[c][c]
        M[c] = [v / d for v in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0.0:
                f = M[r][c]
                Mr = M[r]; Mc = M[c]
                for j in range(2 * n):
                    Mr[j] -= f * Mc[j]
    return [row[n:] for row in M]


# =====================================================================
#  DeepSORT 的卡尔曼滤波（8 维状态: cx, cy, a, h, vx, vy, va, vh）
# =====================================================================
class KalmanFilter:
    def __init__(self):
        self._wp = 1.0 / 20.0
        self._wv = 1.0 / 160.0
        self._F = _eye(8)
        for i in range(4):
            self._F[i][i + 4] = 1.0
        self._H = _zeros(4, 8)
        for i in range(4):
            self._H[i][i] = 1.0

    def initiate(self, m):
        mean = [m[0], m[1], m[2], m[3], 0.0, 0.0, 0.0, 0.0]
        h = m[3]
        std = [2 * self._wp * h, 2 * self._wp * h, 1e-2, 2 * self._wp * h,
               10 * self._wv * h, 10 * self._wv * h, 1e-5, 10 * self._wv * h]
        cov = [[0.0] * 8 for _ in range(8)]
        for i in range(8):
            cov[i][i] = std[i] * std[i]
        return mean, cov

    def predict(self, mean, cov):
        h = mean[3]
        F = self._F
        new_mean = _mv(F, mean)
        new_cov = _mm(_mm(F, cov), _T(F))
        std_pos = [self._wp * h, self._wp * h, 1e-2, self._wp * h]
        std_vel = [self._wv * h, self._wv * h, 1e-5, self._wv * h]
        for i in range(4):
            new_cov[i][i] += std_pos[i] * std_pos[i]
            new_cov[i + 4][i + 4] += std_vel[i] * std_vel[i]
        return new_mean, new_cov

    def project(self, mean, cov):
        h = mean[3]
        H = self._H
        proj_mean = _mv(H, mean)
        proj_cov = _mm(_mm(H, cov), _T(H))
        std = [self._wp * h, self._wp * h, 1e-1, self._wp * h]
        for i in range(4):
            proj_cov[i][i] += std[i] * std[i]
        return proj_mean, proj_cov

    def update(self, mean, cov, measurement):
        proj_mean, proj_cov = self.project(mean, cov)
        H = self._H
        S_inv = _inv(proj_cov)
        K = _mm(_mm(cov, _T(H)), S_inv)          # 8 x 4
        y = [measurement[i] - proj_mean[i] for i in range(4)]
        new_mean = [mean[i] + sum(K[i][j] * y[j] for j in range(4)) for i in range(8)]
        new_cov = _sub(cov, _mm(_mm(K, H), cov))
        return new_mean, new_cov


# =====================================================================
#  匈牙利算法（最小代价指派，e-maxx 版本 O(n^3)）
# =====================================================================
def _hungarian_rows_le_cols(a):
    n = len(a); m = len(a[0])
    INF = float('inf')
    u = [0.0] * (n + 1); v = [0.0] * (m + 1)
    p = [0] * (m + 1); way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i; j0 = 0
        minv = [INF] * (m + 1); used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]; delta = INF; j1 = 0
            row = a[i0 - 1]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = row[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur; way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]; j1 = j
            for j in range(0, m + 1):
                if used[j]:
                    u[p[j]] += delta; v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
            if j0 == 0:
                break
    ans = [-1] * n
    for j in range(1, m + 1):
        if p[j] != 0:
            ans[p[j] - 1] = j - 1
    return ans


def linear_assignment(cost):
    """返回 [(row, col), ...] 指派（行=轨迹, 列=检测）"""
    n = len(cost); m = len(cost[0]) if n else 0
    if n == 0 or m == 0:
        return []
    if n <= m:
        ans = _hungarian_rows_le_cols(cost)
        return [(i, j) for i, j in enumerate(ans) if j >= 0]
    ct = [[cost[i][j] for i in range(n)] for j in range(m)]
    ans = _hungarian_rows_le_cols(ct)         # 每列(检测)分配到的行(轨迹)
    return [(i, j) for j, i in enumerate(ans) if i >= 0]


# =====================================================================
#  IoU / 检测 / 轨迹 / DeepSORT 主体
# =====================================================================
def iou_xywh(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    x1 = max(ax, bx); y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw); y2 = min(ay + ah, by + bh)
    iw = x2 - x1; ih = y2 - y1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    ua = aw * ah + bw * bh - inter
    return inter / ua if ua > 0 else 0.0


class Detection:
    __slots__ = ('bbox', 'cls', 'score', 'feat')
    def __init__(self, x, y, w, h, cls, score, feat):
        self.bbox = (float(x), float(y), float(w), float(h))
        self.cls = int(cls)
        self.score = float(score)
        self.feat = feat

    def meas(self):
        x, y, w, h = self.bbox
        cx = x + w / 2.0; cy = y + h / 2.0
        a = w / h if h > 1e-6 else 1.0
        return [cx, cy, a, h]


class Track:
    _next_id = 1

    def __init__(self, det, kf):
        self.id = Track._next_id
        Track._next_id += 1
        self.mean, self.cov = kf.initiate(det.meas())
        self.cls = det.cls
        self.score = det.score
        self.bbox = det.bbox
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.confirmed = False
        self.votes = [(det.cls, det.score)]     # 最近若干次观测 (cls, score) → 类别投票
        self.features = [det.feat] if det.feat is not None else []
        self.history = [(det.bbox[0] + det.bbox[2] / 2.0, det.bbox[1] + det.bbox[3] / 2.0)]

    def predicted_bbox(self):
        m = self.mean
        cx, cy, a, h = m[0], m[1], m[2], m[3]
        w = a * h
        return (cx - w / 2.0, cy - h / 2.0, w, h)

    def predict(self, kf):
        self.mean, self.cov = kf.predict(self.mean, self.cov)
        self.age += 1
        self.time_since_update += 1

    def _vote(self):
        """类别投票：最近 VOTE_WINDOW 次观测，按置信度加权；显示分数 = 该类观测的平均分。"""
        recent = self.votes[-VOTE_WINDOW:]
        acc = {}
        for c, sc in recent:
            acc[c] = acc.get(c, 0.0) + max(sc, 1e-3)
        best = max(acc, key=lambda c: acc[c])
        self.cls = best
        ss = [sc for c, sc in recent if c == best]
        if ss:
            self.score = sum(ss) / len(ss)

    def update(self, det, kf):
        self.mean, self.cov = kf.update(self.mean, self.cov, det.meas())
        self.time_since_update = 0
        self.hits += 1
        self.votes.append((det.cls, det.score))
        if len(self.votes) > VOTE_WINDOW:
            self.votes = self.votes[-VOTE_WINDOW:]
        self._vote()
        self.bbox = det.bbox
        if det.feat is not None:
            self.features.append(det.feat)
            if len(self.features) > NN_BUDGET:
                self.features.pop(0)
        cx = det.bbox[0] + det.bbox[2] / 2.0; cy = det.bbox[1] + det.bbox[3] / 2.0
        self.history.append((cx, cy))
        if len(self.history) > MAX_HISTORY:
            self.history.pop(0)


class DeepSORT:
    """DeepSORT 风格多目标跟踪器（纯 Python）"""
    BIG = 1.0e6

    def __init__(self):
        self.kf = KalmanFilter()
        self.tracks = []
        self.frame = 0

    def _app_dist(self, track, det):
        if not track.features or det.feat is None:
            return 1.0
        f = det.feat
        best = 1.0
        for g in track.features:
            dot = 0.0
            for i in range(len(f)):
                dot += f[i] * g[i]
            d = 1.0 - dot
            if d < best:
                best = d
        return max(0.0, best)

    def update(self, dets):
        self.frame += 1
        for t in self.tracks:
            t.predict(self.kf)
        confirmed = [t for t in self.tracks if t.confirmed]
        tentative = [t for t in self.tracks if not t.confirmed]
        dets = list(dets)
        used_det = [False] * len(dets)

        # ---------- 1) confirmed 轨迹 ↔ 检测：外观 + IoU 联合代价 + 匈牙利 ----------
        if confirmed and dets:
            cost = [[self.BIG] * len(dets) for _ in confirmed]
            for i, t in enumerate(confirmed):
                pb = t.predicted_bbox()
                for j, d in enumerate(dets):
                    # ★ 不再因类别不同就硬拒绝（类别会抖）：只加 CLASS_PEN 代价，让外观/IoU 主导
                    iou = iou_xywh(pb, d.bbox)
                    app = self._app_dist(t, d)
                    if iou < GATE_IOU and app > MAX_COS_DIST:
                        continue
                    cost[i][j] = (W_APP * app + W_IOU * (1.0 - iou) +
                                  (CLASS_PEN if d.cls != t.cls else 0.0))
            for i, j in linear_assignment(cost):
                if cost[i][j] >= self.BIG * 0.5:
                    continue
                confirmed[i].update(dets[j], self.kf)
                used_det[j] = True

        # ---------- 2) tentative 轨迹 ↔ 剩余检测：IoU 匹配 ----------
        rest_idx = [j for j in range(len(dets)) if not used_det[j]]
        if tentative and rest_idx:
            cost = [[self.BIG] * len(rest_idx) for _ in tentative]
            for i, t in enumerate(tentative):
                pb = t.predicted_bbox()
                for jj, j in enumerate(rest_idx):
                    d = dets[j]
                    iou = iou_xywh(pb, d.bbox)
                    if iou >= 0.3:
                        cost[i][jj] = 1.0 - iou + (CLASS_PEN if d.cls != t.cls else 0.0)
            for i, jj in linear_assignment(cost):
                if cost[i][jj] >= self.BIG * 0.5:
                    continue
                t = tentative[i]
                t.update(dets[rest_idx[jj]], self.kf)
                used_det[rest_idx[jj]] = True
                if t.hits >= N_INIT:
                    t.confirmed = True

        # ---------- 3) 删旧轨迹 ----------
        alive = []
        for t in self.tracks:
            if t.confirmed:
                if t.time_since_update <= MAX_AGE:
                    alive.append(t)
            else:
                if t.time_since_update <= 1:      # 未转正且这一帧没匹配上 → 丢弃
                    alive.append(t)
        self.tracks = alive

        # ---------- 4) 没匹配的检测 → 新建 tentative 轨迹 ----------
        for j, d in enumerate(dets):
            if not used_det[j]:
                self.tracks.append(Track(d, self.kf))

        # ---------- 5) 输出：本帧更新过的 confirmed 轨迹 ----------
        return [t for t in self.tracks if t.confirmed and t.time_since_update == 0]


# =====================================================================
#  主循环
# =====================================================================
def main():
    print("=" * 60)
    print("MaixCAM2 · YOLO26 + DeepSORT（纯 Python 实现）")
    print("=" * 60)
    print("model:", MODEL_PATH, " kind:", MODEL_KIND)
    print("tracker: conf_th=%.2f max_age=%d n_init=%d vote_win=%d class_pen=%.2f w_app=%.2f w_iou=%.2f appearance=%s"
          % (CONF_TH, MAX_AGE, N_INIT, VOTE_WINDOW, CLASS_PEN, W_APP, W_IOU,
             "color-hist" if USE_APPEARANCE else "off(SORT)"))

    if MODEL_KIND == "yolo26":
        if not hasattr(nn, "YOLO26"):
            print("[ERR] 当前 MaixPy 没有 nn.YOLO26（需要 MaixPy >= 4.12.5）")
            return
        try:
            det = nn.YOLO26(model=MODEL_PATH, dual_buff=True)
        except Exception as e:
            print("[ERR] 加载模型失败:", repr(e))
            print("  - 检查 MODEL_PATH:", MODEL_PATH)
            print("  - .mud / _npu.axmodel / _vnpu.axmodel 都要在 /root/models/")
            return
    else:
        det = nn.YOLO11(model=MODEL_PATH, dual_buff=True)

    try:
        print("labels:", det.labels)
    except Exception:
        print("labels: (无法读取)")
    print("input:", det.input_width(), "x", det.input_height(), det.input_format())

    cam = camera.Camera(det.input_width(), det.input_height(), det.input_format())
    disp = display.Display()
    ds = DeepSORT()

    n_frames = 0
    last_report = time.time()
    prev_ids = set()
    prev_labels = {}        # 上一次显示的类别（类别投票结果变了才打印 [CLS]）

    while not app.need_exit():
        img = cam.read()
        objs = det.detect(img, conf_th=CONF_TH, iou_th=IOU_TH)

        dets = []
        n_det = 0
        for o in objs:
            n_det += 1
            if n_det > MAX_DET:
                break
            x = int(o.x); y = int(o.y); w = int(o.w); h = int(o.h)
            feat = appearance_feature(img, x, y, w, h)
            dets.append(Detection(x, y, w, h, int(o.class_id), float(o.score), feat))

        tracks = ds.update(dets)

        for t in tracks:
            c = track_color(t.id)                 # ★ 按 track.id 取色
            for (px, py) in t.history:
                img.draw_circle(int(px), int(py), 2, c, -1)
            x, y, w, h = t.bbox
            img.draw_rect(int(x), int(y), int(w), int(h), color=c, thickness=2)
            img.draw_string(int(x), max(0, int(y) - 16),
                            "#%d %s %.2f" % (t.id, label_of(det.labels, t.cls), t.score),
                            color=c, scale=1)

        # 类别投票结果变化才打印（不再每帧刷 NEW/GONE）
        for t in tracks:
            old = prev_labels.get(t.id)
            if old is not None and old != t.cls:
                print("[CLS] #%d: %s -> %s (votes %d)" % (
                    t.id, label_of(det.labels, old), label_of(det.labels, t.cls), len(t.votes)))
            prev_labels[t.id] = t.cls
        if len(prev_labels) > 80:
            prev_labels = {t.id: t.cls for t in tracks}

        disp.show(img)

        n_frames += 1
        now = time.time()
        if now - last_report >= 1.0:
            fps = n_frames / (now - last_report)
            n_frames = 0; last_report = now
            ids = set(t.id for t in tracks)
            msg = "[%.1f fps] det=%d tracks=%d" % (fps, n_det, len(tracks))
            if ids - prev_ids:
                msg += " new=%s" % sorted(ids - prev_ids)
            if prev_ids - ids:
                msg += " gone=%s" % sorted(prev_ids - ids)
            prev_ids = ids
            for t in tracks[:8]:
                msg += " | #%d %s %.2f (hits %d)" % (t.id, label_of(det.labels, t.cls), t.score, t.hits)
            print(msg)

    print("退出")


if __name__ == "__main__":
    main()
