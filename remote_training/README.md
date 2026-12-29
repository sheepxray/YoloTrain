# 远程训练（Remote Training）

**YOLO Collaboration 是服务端 / 中继，YoloTrain（以及通用远程训练节点服务）是 GPU 训练端。**
管理员在 Collaboration 管理端「远程训练」独立页生成一次性配对码；训练端在本地发起出站长连接注册后，
管理端直接上传数据集 ZIP **或** 选择 YoloTrain 训练端的「读取本机标注数据集」能力来下发训练任务，
训练节点长轮询领取任务、执行训练并回传进度/指标/结果/事件日志。

## 架构

```
┌──────────────────────────────┐  ① 管理端生成一次性配对码(worker)   ┌──────────────────────────────┐
│ Yolo Collaboration（服务端）  │ ◀────────────────────────────────── │        管理员浏览器           │
│  yolo_collab/remote_training │ ──────────────────────────────────▶ │ 管理端「远程训练」独立页签    │
└───────────────▲──────────────┘   ④ 任务/进度/指标/事件实时可见     └──────────────────────────────┘
                │ ② 出站长连接注册（pair code → Bearer 令牌，仅存哈希）
                │ ③ 长轮询领任务 / 下载数据集 / 回传进度（全部由训练端主动发起）
   ┌────────────┴─────────────┐                  ┌────────────────────────────────┐
   │ YoloTrain GPU 训练端      │                  │ 通用远程训练节点服务            │
   │ YoloTrain/remote_bridge.py│                  │ remote_training/server.py      │
   │ + remote_training/worker  │                  │ + worker.py / remote_trainer.py│
   │ 「☁ 连接远程训练」弹窗     │                  │ python -m remote_training.server│
   └───────────────────────────┘                  └────────────────────────────────┘
```

- **服务端不反向连接任何训练端**：训练端常驻工作线程出站长轮询 Collaboration，本机无需对 Collaboration 开放入站端口。
- `yolo_collab/remote_training.py`：服务端远程训练 Blueprint（`remote_*` 表、配对码、令牌哈希、节点注册、任务下发与上传、长轮询、事件流、SSE 通知）。
- `yolo_collab/static/app.js` + `templates/index.html` + `static/style.css`：管理端独立「远程训练」页面（安全配对、节点、任务下发表单、任务列表与详情、训练端资源监控窗口）。
- `YoloTrain/remote_bridge.py`：YoloTrain 内的纯标准库训练节点客户端（`YoloTrainWorker`）。连接后台工作线程长轮询领任务；本地凭证存于 `data/remote_worker/worker_state.json`（权限 600）。注册能力 `capabilities.local_dataset=true`，可被管理端选中派发**本机已标注数据集**任务（训练端按任务参数自动打包 / 切分 train-val）。
- `remote_training/server.py`：通用训练节点常驻服务，默认仅监听 `127.0.0.1:7870`，`/healthz` 本地健康检查；注册能力不含 `local_dataset`，接收管理端上传的数据集 ZIP 任务。
- `remote_training/worker.py`：任务执行器（下载并校验数据集 ZIP → 安全解压 → 重写已有 `data.yaml`；若上传的是标注站直接导出的 `images/ + labels/ + classes.json/classes.txt` 标注包，则按 `val_ratio` 自动切分训练集/验证集并生成 `data.yaml` → 拉起训练子进程 → 解析 `progress.json` 回传进度/指标 → 心跳中响应取消）；心跳时通过 `resources.py` 附带训练端 CPU / 内存 / GPU 显存采样快照。
- `remote_training/resources.py`：训练端资源采样器（优先 psutil 与 nvidia-smi，回退标准库 / torch.cuda），返回 CPU 占用率、内存用量与每张 GPU 的显存用量/利用率。
- `remote_training/remote_trainer.py`：训练子进程。真实模式调用 Ultralytics YOLO 并将每个 epoch 的指标写入 `progress.json`；`--simulate` 模式不加载 torch/ultralytics（用于无 GPU 环境的联调与验收）。

## 安全配对与认证

1. 管理员在 Collaboration 管理端「远程训练 → 安全配对」生成一次性配对码（配对对象 `worker`，即训练节点/GPU 训练服务）；
   - 默认有效期 10 分钟、成功后立即作废、可撤销；配对码只在生成时明文展示，库里只存哈希。
2. 训练端用配对码调用注册接口换取长期 Bearer 令牌（响应头 `X-Remote-Token` 或 JSON `token`）：
   - 服务端只保存令牌 SHA-256 哈希，不存明文；令牌仅在注册时下发一次，训练端本地保存；
   - 角色隔离：`worker` 令牌只能调节点接口，`station` 令牌只能调旧的标注站接口；管理端接口要求管理员登录会话 + 写操作 CSRF。
   - 设备吊销后旧令牌立即失效（训练端轮询返回 401 并清凭据）。
3. 管理端写操作全部要求管理员会话 + `X-CSRF-Token`；配对码校验失败 / 过期 / 已使用统一返回「配对码无效、已使用或已过期」。
4. 上传数据集 ZIP 有大小上限校验与 SHA-256 + 字节数双重校验；节点侧解压做路径穿越防护，任务结束清理数据集。
5. 连接成功后 YoloTrain 弹窗仅显示节点身份信息（节点名 / 节点 ID / 服务器 / 模式 / 心跳 / 连接时长）与「导出本机标注数据集 ZIP」按钮，不提供远程训练下发表单（下发统一在管理端）。

## 快速开始

### 0) 启动 Collaboration（服务端）与 YoloTrain（本机，可选）

```bash
# Collaboration 服务端（默认 http://127.0.0.1:7860，生产反代地址例如 https://<域名>/collaboration）
python yolo_collab/app.py

# YoloTrain 本地标注训练端（两者同机时用 YOLO_WEB_PORT 错开端口）
set YOLO_WEB_PORT=7862 && python YoloTrain/app.py
```

首次启动 Collaboration 的管理员初始密码位于数据目录 `ADMIN_INITIAL_PASSWORD.txt`。

### 1) 在管理端生成训练节点配对码

管理员登录 Collaboration → 导航「远程训练」→「安全配对」→ 配对对象选 **「远程训练节点（GPU 训练服务）」**，可填备注与有效期 →「生成一次性配对码」，**只显示一次**，复制备用。

### 2) 让 YoloTrain 作为 GPU 训练端连接

1. 打开本地 YoloTrain 标注站，点击右上角 **「☁ 连接远程训练」**；
2. 弹窗填入服务器地址（默认 `https://dx.frp-run.com:17871/collaboration`，经 SakuraFrp TCP 隧道直达 ChromeBook 上的 Collaboration 服务）、刚生成的配对码、本机名称（如「4090 训练机」）；
3. 点「连接」→ 后端出站注册并启动后台工作线程；弹窗状态变为「已连接」，显示节点名/节点 ID；
4. 管理端「远程训练」页的节点列表、在线训练节点统计随之更新，节点能力标记含「本机标注数据集」（`local_dataset`）；
5. 弹窗「导出本机标注数据集 ZIP」可随时下载当前已标注数据的 train/val 打包（带 X-Dataset-Train / X-Dataset-Val 计数）；
6. 训练期间弹窗每 3 秒刷新在线状态与会话内任务；「断开连接」吊销服务端令牌并清除本地 `data/remote_worker/worker_state.json`。

无 GPU 联调可在启动 YoloTrain 前设置 `YOLO_REMOTE_SIMULATE=1`、`YOLO_REMOTE_SIM_SECONDS=1`，训练以模拟模式完成并回传进度。

> 默认 FRP 入口使用 SakuraFrp「自动 HTTPS」动态生成的自签证书，训练节点只对 `*.frp-run.com` / `*.frp-six.com` 放行自签证书；其他域名仍使用系统严格证书校验。如需指定 CA 证书，设置 `YOLO_REMOTE_CA_FILE=<pem路径>`；临时对任意域名跳过校验可设置 `YOLO_REMOTE_TLS_INSECURE=1`。

### 3) 通用远程训练节点服务（可选，接收上传 ZIP 任务）

```bash
python -m remote_training.server --server https://<collaboration-地址> --pair-code <配对码> --name gpu-node-1 --port 7870
```

- 默认真实训练（需要 `ultralytics`/torch），可加 `--weights-dir <权重目录>` 指定离线权重目录；无 GPU 联调加 `--simulate --sim-seconds 6`。
- 该节点注册能力不含 `local_dataset`，管理端只在下发「上传数据集 ZIP」模式时列出它；本地健康检查 `http://127.0.0.1:7870/healthz`。
- 再次启动复用 `--work-dir` 下 `worker_state.json` 里的令牌，无需重新配对；配对码一次性。

### 4) 管理端「远程训练」独立页面

导航栏中的 **「远程训练」** 页签（`#remoteTab` / `#remoteView`）提供：

- 概览统计：在线训练节点、在线标注站（旧流程遗留，正常为 0）、排队/运行/已完成/失败任务数；
- 安全配对：一次性配对码生成（配对对象、备注、有效期）、仅本次显示与复制、到期倒计时、撤销；
- 训练节点/标注站列表：在线/离线、并发数、当前任务、能力（本机标注数据集）、版本/主机信息、最近心跳、吊销；
- **训练端资源监控**：任务列表下方的独立窗口，每隔一个轮询周期刷新在线训练端的 CPU 占用、内存占用、GPU 显存占用（多卡逐卡显示，含利用率）；节点离线或采样超过 45 秒未更新会显示过期提示；
- **下发远程训练任务**（管理端直接向训练节点创建任务）：
  - 数据集来源：`读取本机标注数据集`（仅列出注册了 `local_dataset` 的 YoloTrain 训练端节点）或 `上传数据集 ZIP`（列出所有在线训练节点，可自动分配）；
  - 训练参数：epochs、imgsz、batch、验证集比例、设备（cpu/0）、模型、训练节点；
  - 提交后任务进入 `queued → dispatched → running → done/error/cancelled`，列表每 3 秒刷新进度/epoch/metrics；任务详情抽屉展示完整事件时间线与结果；
- 节点离线超过阈值自动标记离线；支持管理员取消任务、吊销节点。

## 接口一览（Collaboration）

| 方法 | 路径 | 认证 | 说明 |
| --- | --- | --- | --- |
| GET | `/api/admin/remote/overview` | 管理员会话 | 统计 + workers/stations/jobs/events 总览 |
| POST | `/api/admin/remote/pairings` | 管理员 + CSRF | 生成配对码 `{purpose: worker|station, label, ttl_minutes}` |
| POST | `/api/admin/remote/pairings/<id>/revoke` | 管理员 + CSRF | 撤销配对码 |
| POST | `/api/admin/remote/workers/<id>/revoke` | 管理员 + CSRF | 吊销训练节点令牌 |
| POST | `/api/admin/remote/stations/<id>/revoke` | 管理员 + CSRF | 吊销旧标注站令牌 |
| POST | `/api/admin/remote/jobs` | 管理员 + CSRF | multipart 创建并下发任务：`params` JSON（`dataset_source=local|upload`、epochs、imgsz、batch、val_ratio、device、model）+ `worker_id`（可选）+ `dataset` ZIP（upload 模式） |
| GET | `/api/admin/remote/jobs/<id>` | 管理员会话 | 任务详情 + 事件流 |
| POST | `/api/admin/remote/jobs/<id>/cancel` | 管理员 + CSRF | 管理员取消任务 |
| POST | `/api/remote/worker/register` | 配对码 | 训练节点配对注册 → 节点 ID 与令牌（不含其他节点令牌） |
| GET | `/api/remote/worker/poll?wait=15` | Bearer(worker) | 长轮询领取任务/取消指令，更新心跳 |
| POST | `/api/remote/worker/heartbeat` | Bearer(worker) | 训练中心跳 `{job_id, resources?}` 并获取 `cancel_requested`；`resources` 经字段白名单、数值裁剪后入库，缺省或非法时保留上次有效快照 |
| GET | `/api/remote/worker/jobs/<id>/dataset` | Bearer(worker) | 下载任务数据集 ZIP（local 模式会先按参数从 YoloTrain 打包） |
| POST | `/api/remote/worker/jobs/<id>/status` | Bearer(worker) | 回传 running/done/error/cancelled、进度、epoch、指标、结果 |
| GET | `/api/remote/worker/jobs/<id>/cancel-check` | Bearer(worker) | 训练子进程轮询取消标记（按需） |
| POST | `/api/remote/worker/revoke` | Bearer(worker) | 节点注销自身并吊销当前令牌 |
| POST | `/api/remote/station/*` | Bearer(station) | 旧版标注站中继接口（保留兼容） |

## YoloTrain 本地接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/remote/status` | 连接状态、节点名/ID/服务器/模式、在线节点、会话任务进度（未连接 `connected:false`） |
| POST | `/api/remote/connect` | `{server, code, name}` 用 worker 配对码出站注册并保存本地凭证 |
| POST | `/api/remote/disconnect` | 吊销服务端令牌并清除本地 worker_state.json |
| GET | `/api/remote/dataset.zip` | 导出当前已标注数据集 ZIP（含 data.yaml/images/labels） |

未连接或令牌失效时的错误统一为 `{"error": "..."}` + 4xx 状态码，前端以 toast / 弹窗内提示呈现。

## 测试与部署验证

```bash
# 端到端自动化测试（隔离临时目录 + 真实 Collaboration HTTP 服务 + 真实 worker 子进程 --simulate + YoloTrain 真实进程模拟训练）
python remote_training/e2e_test.py        # 期望结尾输出 ALL E2E CHECKS PASSED

# 部署形态验证（三个独立进程、随机空闲端口：Collaboration + 通用 worker 节点 + YoloTrain 训练端，
# 用管理员初始密码登录、页签/静态资源检查、配对连接、local 与 upload 两类任务下发、真实进度回传、管理端统计、断开吊销）
python remote_training/deploy_verify.py   # 期望结尾输出 DEPLOY VERIFY PASSED
```

两项测试都在隔离临时目录运行，不触碰生产数据；`deploy_verify.py` 日志写入临时目录避免管道阻塞。覆盖点：
未登录 / 无 CSRF / 伪造 Bearer 拦截、一次性配对码复用拒绝、错误配对码拒绝、management 角色越权拦截、
非法训练参数与 worker_id 校验、仅 `local_dataset` 节点可接 local 任务、数据切分与 ZIP 上传校验、
状态机 `queued → dispatched → running → done`、进度/epoch 回传一致性、事件流、管理端与本机状态同步、
断开后旧令牌失效与本地凭证清除。

## 已知边界

- 远程训练节点默认地址 `https://dx.frp-run.com:17871/collaboration`（SakuraFrp TCP 隧道入口，ChromeBook 本地映射 `127.0.0.1:7871 -> 远程 17871`），可通过 `--server` 或 YoloTrain 弹窗输入修改；历史保存过 `relaydsh.sadcgame.top` / `collab.sadcgame.top` 的客户端会自动迁移到新入口。
- 训练指标回传仅包含标量指标（数值类），权重/ONNX 等产物保留在节点工作目录，结果 JSON 里给出路径。
- `--simulate` / `YOLO_REMOTE_SIMULATE=1` 只用于部署/联调验证，真实训练需要训练端主机具备 `ultralytics` 与对应 GPU 环境。
