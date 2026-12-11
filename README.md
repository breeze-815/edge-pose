# EdgePose：轻量、抗抖动模糊的端侧人体姿态估计

输入一帧图像，输出画面里每个人的 17 个人体关键点（COCO 格式：鼻、双眼、双耳、双肩、双肘、双腕、双髋、双膝、双踝）及置信度。

- **两段式**：RTMDet-nano 找人 → 每人裁成 256×192 → RTMPose 估关键点。
- **轻量**：检测器 0.99 M 参数；关键点模型 RTMPose-s 5.47 M（默认）或 RTMPose-t 3.33 M。一个人的一帧共约 1.0 G（s）/ 0.65 G（t）次乘加，三个模型文件合计 38 MB。
- **抗抖动模糊**：两个关键点模型都在 COCO 上加合成相机抖动微调过
- **依赖少**：只需要 numpy、opencv-python、onnxruntime；模型是标准 ONNX（opset 17）。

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
| `models/*.json`、`models/SHA256SUMS` | 模型来源、导出核对结果、校验和 |

## 快速开始

```bash
pip install -r requirements.txt
python demo.py --input photo.jpg --output photo_pose.jpg
python demo.py --input clip.mp4 --output clip_pose.mp4 --json clip_pose.jsonl
python demo.py --input 0 --show                      # 摄像头
python demo.py --input clip.mp4 --pose t             # 最小的关键点模型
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


## 速度

在本机 CPU（Intel i7-12700，ONNX Runtime 1.23.2，FP32）上测得的中位数，单位毫秒。“一帧”包括检测、裁剪、关键点和解码，不含读图和画图：

| 线程数 | 检测 | 关键点 s（1 人） | 关键点 t（1 人） | 一帧，s，1 人 | 一帧，t，1 人 | 一帧，s，4 人 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 14.3 | 15.9 | 9.6 | 31.0 | 24.3 | 79.2 |
| 4 | 8.0 | 5.9 | 4.1 | 14.4 | 12.4 | 30.4 |
| 8 | 7.6 | 5.5 | 4.2 | 13.4 | 12.3 | 24.8 |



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
