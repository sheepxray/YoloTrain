# YOLO11n 标注训练站（本地网页）

## 启动
- 双击 `启动标注训练站.bat`：
  - 用 PowerShell 把 Flask 服务器**放到后台隐藏运行**（`run\server.pid` 记 PID，日志在 `data\logs\server.out.log` / `server.err.log`）
  - 自动打开浏览器 http://127.0.0.1:7860
  - 然后打开**实时状态看板**（每 2 秒刷新，Ctrl+C 退出；关掉这个窗口不影响后台服务器）
- 双击 `查看状态.bat`：实时看板（服务器状态 / 图片数 / 训练进度条 / GPU 显存 / 日志尾巴）
- 双击 `停止标注训练站.bat`：停掉后台服务器（以及训练子进程）
- 命令行：`.venv\Scripts\python.exe app.py`（前台方式，会占用一个终端窗口）
- 一次性状态：`powershell -NoProfile -File scripts\status.ps1`

## 功能
1. **上传图片**：左侧「点击或拖拽图片到这里上传」（可多选）
2. **网页标注**：
   - 在画布上按住鼠标拖拽画框
   - 点击框选中；拖动框体移动；拖右下角小方块缩放
   - `Delete` 删除选中框；数字键 `1~9` 切换画框类别；`Ctrl+S` 保存
   - 自动保存（600ms 防抖），也可以点「保存标注」
   - 「确认无目标」→ 写一个空 txt，把这张图当作背景负样本
3. **类别**：右侧「类别」列表，顺序 = class_id；可添加新类别
4. **训练**：底部面板填 epochs / imgsz / batch / device 后点「开始训练」
   - 后台子进程跑 ultralytics，页面实时显示进度条 + epoch + mAP + 日志
   - 训练中可点「停止」
   - 训练完成后可点「导出 ONNX」

## 数据存放（相对 yolo_web 目录）
- `data/uploads/`  原图
- `data/labels/<同名>.txt`  YOLO 标注（class cx cy w h，归一化）
- `data/dataset/`  每次训练时自动按 85/15 随机切分后的 train/val + data.yaml
- `data/runs/<job_id>/`  训练日志 `train.log`、进度 `progress.json`、权重 `train_<job>/weights/best.pt`
- `data/config.json`  类别表

## 训练参数建议（RTX 5070 Laptop 8GB）
- yolo11n @ 640：batch 16 / 32 都可以；epochs 100（数据少可 200）
- device 填 `0`（第一张 CUDA 显卡）；若要 CPU 训练填 `cpu`
- 预训练权重已放在 `yolo11n.pt` / `yolo26n.pt`（来自同学给的 yolopreprocess 包）

## 训练完成后 → MaixCAM2
1. 点「导出 ONNX」：得到 `best.onnx`（opset 12，imgsz 与训练一致）
2. MaixHub →「网页转换 YOLO 模型」→ 平台选 MaixCAM2 → 模型选 YOLO11 → 上传 onnx
3. 下载 .mud + .axmodel → 上传到 MaixCAM2 `/root/models/`
4. 板端用 `nn.YOLO11(model="...mud")` 加载

## 注意
- 本工具只监听 127.0.0.1（本机），不要暴露到公网
- 依赖装在 `.venv` 里（torch+cu128 / ultralytics / flask）

## 与同学云端协作打标（新）

- 发给同学的包：`yolo11n_annotate_cloud.zip`（**只打标不训练**的云端版）
- 云端部署：解压 → `pip3 install -i https://pypi.tuna.tsinghua.edu.cn/simple flask pillow` → `bash start_cloud.sh` → 浏览器 `http://<公网IP>:7860`（安全组放行 7860）
- 页面左栏新增：**📦 导出标注包**（下载 zip：images/ + labels/ + classes.json）/ **📥 导入标注包**（合并对方发来的 zip）
- 流程：云端打标 → 导出标注包 → 发回本地 → 本地导入 → 开始训练（训练仍在本机 5070）
- 本地也可导出 zip 发给云端导入，双向同步

- 左栏 **🧹 清空全部照片和标注**：两次确认后删除全部照片 + 标注（回到空状态，`/api/clear`；训练进行中会被拒绝）。

- 训练面板**默认模型已改为 `yolo26n.pt`**（也可手动改回 `yolo11n.pt`）；类别数 ≤50 均支持。

## 作为 GPU 训练端连接远程训练（YOLO Collaboration）

- YoloTrain 本身作为 **GPU 训练端 / worker 节点**：点击右上角 **「☁ 连接远程训练」**，填 Collaboration 服务端地址、管理员在管理端「远程训练 → 安全配对」生成的「远程训练节点（GPU 训练服务）」一次性配对码、本机名称。
- 连接由 `remote_bridge.py` 的 `YoloTrainWorker` 出站长轮询完成：注册 `capabilities.local_dataset = true` 与 `auto_best = true`，并可通过心跳刷新能力；本地凭证保存于 `data/remote_worker/worker_state.json`（断开时清除）。
- 管理端任务选择「一键训练到最佳」时，训练端会以 `--auto-best --patience N` 启动 `remote_trainer.py`：至少 300 轮上限，验证指标连续多轮无提升自动早停，完成后回传最优轮次、评分与 best.pt 权重。
- 训练任务由管理员在 Collaboration 管理端「远程训练」页下发：本地标注数据集任务只派给具备 `local_dataset` 能力的 YoloTrain 训练端（按任务参数自动打包切分已标注数据），上传 ZIP 任务可派给任意在线训练节点；进度/指标由本机训练线程回传。
- 弹窗不提供任务下发表单，仅显示节点身份/在线状态并提供「导出本机标注数据集 ZIP」。
- 无 GPU 联调可设置环境变量 `YOLO_REMOTE_SIMULATE=1`、`YOLO_REMOTE_SIM_SECONDS=1`。训练端资源采样（CPU / 内存 / GPU 显存）由 `remote_training/resources.py` 随心跳上报；完整架构、接口与测试见 [`remote_training/README.md`](remote_training/README.md)。
