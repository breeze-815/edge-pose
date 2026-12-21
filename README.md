# EdgePose：端侧人体姿态估计与实时跌倒监测

输入一帧图像，输出画面里每个人的 17 个人体关键点（COCO 格式：鼻、双眼、双耳、双肩、双肘、双腕、双髋、双膝、双踝）及置信度。处理视频时，`monitor.py` 跟踪人物、判断倒地状态并输出事件。

- **两段式**：RTMDet-nano 找人 → 每人裁成 256×192 → RTMPose 估关键点。
- **轻量**：检测器 0.99 M 参数；关键点模型 RTMPose-s 5.47 M（默认）或 RTMPose-t 3.33 M。一个人的一帧共约 1.0 G（s）/ 0.65 G（t）次乘加，三个姿态管线模型文件合计约 39.3 MB，另附约 170 KB 的跌倒监测 GRU。
- **抗抖动模糊**：两个关键点模型都在 COCO 上加合成相机抖动微调过。
- **依赖少**：只需要 numpy、opencv-python、onnxruntime；检测器使用 ONNX opset 11，两个姿态模型和 GRU 使用 opset 17。

![](assets/compare_coco.jpg)

## 文件

| 文件 | 内容 |
| --- | --- |
| `edgepose.py` | 推理库：`EdgePose`（整条流程）、`PersonDetector`、`PoseEstimator`、`draw_poses`、`to_json` |
| `demo.py` | 图片 / 文件夹 / 视频 / 摄像头 → 画好骨架的输出 + 可选 JSON |
| `bench.py` | 在当前设备上测速 |
| `models/rtmdet_nano_person.onnx` | 人体检测器（MMPose 模型库原文件，未改动） |
| `models/rtmpose_s_blur.onnx` | 关键点模型，默认 |
| `models/rtmpose_t_blur.onnx` | 关键点模型，最小 |
| `monitor.py` | 视频、目录与摄像头的跌倒监测入口 |
| `tracking.py` | 多人跟踪、相机运动补偿和漏检补救 |
| `rotpose.py` | 旋转裁剪和倾斜人体的姿态估计 |
| `fallwatch.py` | 运动特征、GRU 推理、姿态规则和事件状态机 |
| `models/fallwatch_gru.onnx`、`models/fallwatch_gru.json` | 默认跌倒监测模型及配套特征、归一化参数和阈值，两者须同目录保存 |
| `models/rtmpose_*_blur.json`、`models/SHA256SUMS` | 姿态模型导出记录和四个 ONNX 文件的 SHA-256 校验值 |

## 快速开始

建议使用 Python 3.10 和独立虚拟环境。默认安装 CPU 版 ONNX Runtime。使用 NVIDIA GPU 时，按设备环境选择兼容的 `onnxruntime-gpu` 替代 CPU 版。仅做无窗口处理时可用 `opencv-python-headless` 替代 `opencv-python`。Linux 下可在仓库根目录运行 `(cd models && sha256sum -c SHA256SUMS)` 核验模型。

```bash
python -m pip install -r requirements.txt
python demo.py --input assets/compare_coco.jpg --output out.jpg
# 以下示例中的 photo.jpg、clip.mp4 和 videos/ 请替换为自己的输入路径。
python demo.py --input photo.jpg --output photo_pose.jpg
python demo.py --input clip.mp4 --output clip_pose.mp4 --json clip_pose.jsonl
python demo.py --input 0 --show                      # 摄像头
python demo.py --input clip.mp4 --pose t --output clip_t.mp4  # 最小的关键点模型
python bench.py --threads 4                          # 测速
```

在代码里调用：

```python
import cv2
from edgepose import EdgePose, draw_poses, to_json

pipe = EdgePose("models", pose="s", device="cpu", threads=4)   # device: cpu / cuda / tensorrt
frame = cv2.imread("photo.jpg")                                  # BGR
res = pipe(frame)              # {"boxes", "box_scores", "keypoints" (N,17,2), "keypoint_scores" (N,17)}
people = to_json(res)          # 带关键点名字的列表
cv2.imwrite("out.jpg", draw_poses(frame, res))
```

已经有人物框（例如来自跟踪器）时可以跳过检测器：`pipe(frame, boxes_xyxy=boxes)`。

常用参数：`det_thr`（人物框分数阈值，默认 0.3）、`kpt_thr`（画图 / “visible” 列表用的关键点分数阈值，默认 0.3）、`flip=True`（翻转测试，关键点更准约 1.5 AP，关键点部分耗时翻倍）。

## 精度

### 人体关键点检测

**COCO 验证集，用标注框**（6352 人，只比关键点模型，AP）：

| 模型 | 清晰 | 抖动 1 | 抖动 3 | 抖动 5 |
| --- | --- | --- | --- | --- |
| RTMPose-s 抖动微调（默认） | 70.2 | 68.2 | 55.7 | 36.0 |
| RTMPose-s 原模型 | 70.1 | 65.4 | 43.1 | 20.7 |
| RTMPose-t 抖动微调 | 66.0 | 64.1 | 51.2 | 32.2 |
| RTMPose-t 原模型 | 65.3 | 61.1 | 39.5 | 18.5 |

**COCO 验证集，接上检测器**（全部 5000 张图，检测框阈值 0.3 即默认值，AP）：

| 条件 | 检测器找到的人 | RTMPose-s 微调 | RTMPose-s 原模型 | RTMPose-t 微调 | RTMPose-t 原模型 |
| --- | --- | --- | --- | --- | --- |
| 清晰 | 86.0% | 62.7 | 63.2 | 59.2 | 58.8 |
| 抖动 3 | 64.8% | 42.8 | 36.4 | 39.7 | 33.3 |
| 抖动 5 | 43.4% | 24.1 | 16.8 | 21.6 | 15.1 |

**真实模糊（BSD，手持相机拍的街景）**，人物得分（读法同 AP；参考姿态是大模型在同一瞬间清晰帧上的预测，不是人工标注），括号里是 95% 区间：

| 模型 | 清晰帧 | 模糊帧 | 明显模糊的人（模糊 ≥ 人高 4%） |
| --- | --- | --- | --- |
| RTMPose-s 微调 | 82.2 | 66.9 | 51.7 |
| RTMPose-s 原模型 | 82.8 | 60.8 | 39.7 |


## 输出格式

`to_json` / `demo.py --json` 每个人：

```json
{"box": [x1, y1, x2, y2], "box_score": 0.9,
 "keypoints": {"nose": [x, y, score], "left_eye": [x, y, score], ...},
 "visible": ["nose", "left_eye", ...]}
```

坐标是原图像素。关键点分数不是概率（来自 SimCC 的最大 logit，大致在 0 到 1 之间），`visible` 列出分数不低于 `kpt_thr` 的关键点。


## 来源与许可

- RTMPose-s / RTMPose-t 与 RTMDet-nano：MMPose（OpenMMLab），Apache-2.0。关键点模型从 MMPose 发布的 body7 预训练权重出发，本项目在 COCO train2017 上加合成相机抖动微调 20 轮。
- 训练和评测用到的 COCO 标注为 CC BY 4.0；BSD 数据集只用于评测。
- 随包 GRU 的使用范围为非商业学术研究，与 `python monitor.py --help` 中的说明一致。训练使用了 CAUCAFall、Le2i、GMDCSA24 和 NTU-60 负样本。项目不包含训练数据。

## 实时跌倒监测

这是研究原型。主动躺下、坐下、遮挡或跟踪丢失都可能造成误报，远距离和侧面机位也可能漏检。请勿将报警作为唯一的安全保障。

EdgePose 逐帧跟踪人体，确认倒地（`down`）后开始计时。默认持续 10 秒未起身时，系统发出主要报警（`fallen`）。主动躺下、下蹲等动作也可能触发 `falling`，因此该状态仅作疑似跌倒提示。

### 工作流程

EdgePose 完成人体姿态估计与运动特征提取，结合训练得到的门控循环单元（GRU）和姿态规则，综合判断倒地证据。随后，通过 FallWatch 状态机检查倒地证据的持续时间，维护人体运动状态并确认倒地事件。系统实时渲染人体骨架、显示当前状态并记录相关事件，当检测到人体持续倒地超过设定时间（默认 10 秒）且未起身时，触发报警。

### 状态定义

- `ok`：正常直立或常规活动；
- `unstable`：姿态倾斜或快速下移提示；
- `falling`：疑似正在跌倒（在快速坐下或弯腰等相似场景时误报率高）；
- `down`：判定倒地（可能由持续约 0.5 秒的姿态或模型证据触发，也可能由疑似跌倒后失去跟踪触发）；
- `fallen`：进入 `down` 后持续 `--confirm-s`（默认 10 秒）未起身，**这是系统的主要报警**
- `recovered`：从 `down` 恢复；
- `unknown`：关键点不足、画面剧烈抖动或轨迹刚出现不足 0.5 秒。

### 运行

不指定 `--model` 时使用 GRU + 规则。随包 GRU 的训练帧率范围为 12–30 fps。指定 `--model rules` 可仅使用规则。

```bash
python monitor.py --input clip.mp4 --output clip_monitor.mp4                # 默认使用 GRU + 规则
python monitor.py --input clip.mp4 --model rules --output clip_rules.mp4    # 仅使用规则
python monitor.py --input videos/ --output out/ --save-series series/       # 批量处理文件夹并保存每人 .npz 序列
python monitor.py --input 0 --show --events live.jsonl                      # 实时摄像头（系统时钟时间戳）
```

### 参数配置

**监测目标与报警**

- `--target`：`lock`（默认，锁定起始视野内最大的目标，丢失后 3 秒内可接回）/ `largest`（每帧选择最大的目标，报警期间保持当前目标）/ `all`（分别监测画面中所有已确认跟踪的人物）。
- `--model`：`gru`（默认，使用随包 GRU 和姿态规则）/ `rules`（仅使用姿态规则）。
- `--confirm-s`：秒数（默认 `10`，从确认倒地 `down` 开始计时，达到该时长仍未起身时触发 `fallen` 报警）。


**输入与时间设置**

- `--input`：视频文件或 URL（处理单路视频）/ 视频文件夹（逐个处理视频）/ 图片文件夹（按文件名排序，作为连续帧处理）/ 摄像头编号（如 `0`，使用第一台摄像头）。此参数必填。
- `--fps`：每秒帧数（图片序列默认 `25`，视频默认使用原始时间戳）。
- `--max-frames`：帧数（默认不限，指定后每个输入最多处理该数量的帧）。

**模型与推理设备**

- `--pose`：`s`（默认，使用 RTMPose-s，精度较高）/ `t`（使用更轻量的 RTMPose-t）。
- `--models`：模型目录路径（默认为 `monitor.py` 所在目录下的 `models/`，用于加载人体检测、姿态估计和随包 GRU 模型）。
- `--device`：`cpu`（默认，使用 CPU 推理）/ `cuda`（优先使用 NVIDIA GPU 推理）/ `tensorrt`（优先使用 TensorRT 进行 FP16 加速）。
- `--threads`：线程数（默认由 ONNX Runtime 决定，控制人体检测和姿态估计模型的 CPU 推理线程数）。

**跟踪与姿态补救**

- `--no-rotate`：不指定（默认，对倾斜或横躺的人体旋转裁剪后估计姿态）/ 指定（关闭旋转裁剪）。
- `--no-ego`：不指定（默认，估计并补偿相机运动）/ 指定（关闭相机运动补偿，适用于固定机位）。
- `--no-rescue`：不指定（默认，人体检测漏检时尝试用姿态估计延续跟踪）/ 指定（关闭漏检补救）。

**显示与保存**

- `--show`：不指定（默认，不弹出窗口）/ 指定（实时显示标注画面，按 `q` 或 `Esc` 结束当前输入的处理）。
- `--output`：MP4 文件路径（保存单个输入的标注视频）/ 文件夹路径（批量处理视频时分别保存）。默认不保存视频。
- `--events`：JSONL 文件路径（保存单个输入的事件）/ 文件夹路径（批量处理视频时分别保存）。默认随 `--output` 在同一目录生成 `.events.jsonl` 文件，两项均未指定时只在终端打印事件。
- `--save-series`：文件夹路径（默认不保存，指定后为每条已确认的跟踪轨迹保存一个 `.npz` 文件）。
- `-h` / `--help`：显示所有命令行参数及用法后退出。


### 输出

- **标注视频**：绘制骨架、按状态着色的目标框与 `#编号 状态`，存在 `falling / down / fallen` 时画面顶部显示告警色条（已丢失视线但仍处倒地状态的目标也会保留提示）。
- **事件 JSONL**：每行一个事件 `{"type", "t", "track", "frame", "source", "tracker_id", "evidence"}`，其中 `evidence` 记录触发原因（`posture` 规则姿态、`model` 学习模型、`lost_after_falling` 跌倒后失踪）及触发瞬间特征值与 `valid_frac_1s`。
- **`--save-series`**：每条确认轨迹保存一个 `.npz`（时间戳、帧号、关键点、分数、框、来源标记与相机运动矩阵）。

### 精度

下表为公开数据集在无合成抖动条件下的离线回放结果。回放使用主轨迹，和实时命令默认的 `lock` 跟踪策略可能有差异。URFD 与 MCFD 已在开发期间用于模型比较，表中数字仅作探索性参考。从跌倒开始前 1 秒到着地后 2 秒内，至少触发一次 `down` 就算检出该次跌倒。**召回率 = 检出的跌倒次数 / 标注的跌倒总数**。此处评估倒地确认，不涉及着地前的 `falling` 提示或持续倒地 10 秒后的 `fallen` 报警。

| 数据集 | 纯规则召回率 | GRU + 规则召回率（默认） | 纯规则误报 | GRU + 规则误报（默认） | 误报统计范围 |
| --- | ---: | ---: | ---: | ---: | --- |
| CAUCAFall（开发集，10 人，20 fps） | 36/50（72.0%） | — | 15 次 | — | 50 段日常视频 |
| GMDCSA24（4 人，手机变帧率） | 53/78（67.9%） | — | 9 次 | — | 82 段日常视频 |
| Le2i（9 人，24/25 fps） | 62/96（64.6%） | — | 4 次 | — | 31 段日常视频 |
| URFD（30 fps） | 20/30（66.7%） | 21/30（70.0%） | 12 次 | 12 次 | 40 段日常视频 |
| MCFD 主集（1 人，远距侧面，30 fps） | 11/42（26.2%） | 21/42（50.0%） | 10 次 | 15 次 | 标注区间内、跌倒窗口外 |

Le2i 有 3 段跌倒视频缺少官方结束帧，未计入 96 次跌倒的分母。GMDCSA24 的着地时间为估计值。误报按事件次数统计，一段视频可能出现多次。

表中“—”表示该数据集参与了 GRU 训练，不列作该模型的测试结果。**上述数据集均来自成年人摆拍视频，准确率仅供参考。**
