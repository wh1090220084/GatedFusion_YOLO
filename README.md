# YOLO26 可见光 + 红外/SAR 多模态目标检测框架

基于 Ultralytics YOLO26 的双模态目标检测框架：将**可见光（RGB）**与**第二模态（红外 IR 或 SAR）**图像按通道拼接为 6 通道输入，通过双流浅层主干分别提取 P3/8 特征，在 P3/8 处用**互补门控融合模块（GatedFusion）**合成单流特征，再接入共享主干、PAN-FPN 颈部与 YOLO26 检测头，输出水平框（HBB）或旋转框（OBB）。

**适用模态组合**：

- **可见光 + 红外（RGB-IR）**：DroneVehicle（OBB）、MMUAV（HBB）；
- **可见光 + SAR（RGB-SAR）**：OGSOD-2.0-mm（OBB）。

模型与数据管道对第二模态的成像方式无假设：只要红外或 SAR 图像为 3 通道且与可见光空间对齐，均可放入同一 6 通道输入与 GatedFusion。配置中的 `*_ir` 键名与 `F_ir` 只是第二模态的通用槽位名称。

## 架构图

![YOLO26 RGB-IR / RGB-SAR 多模态架构](assets/yolo26_rgb_ir_architecture.svg)

## 核心设计

1. **6 通道输入**：配对数据按 `[可见光 RGB(0:3), 第二模态 M2(3:6)]` 顺序堆叠为一个 `H×W×6` 张量（M2 = 红外 IR 或 SAR）；数据加载器按文件名（stem）配对两模态并 `np.dstack`，`ModalSlice` 在模型内拆回可见光与第二模态两支。
2. **双流浅层编码**：可见光与第二模态各有一条对称浅层主干 `Conv 3×3 s2 → Conv 3×3 s2 → C3k2 → Conv 3×3 s2`，下采样至 P3/8，得到同分辨率、同通道的 `F_rgb`、`F_ir`（256 通道）。
3. **P3/8 互补门控融合（GatedFusion）**：
   - 门控权重 `w = σ(Conv1×1([F_rgb ; F_ir])) ∈ (0,1)`，逐通道、逐像素计算；
   - 融合特征 `F = Proj(w ⊙ F_rgb + (1 − w) ⊙ F_ir)`，`Proj = Conv1×1 + BN + SiLU`；
   - `gate.bias` 零初始化，初始 `w = 0.5`（两模态等权），训练中自适应偏向信息更可靠的模态；`gate_mean` 可用于监控模态塌缩。
4. **共享单流主干**：融合后的 P3/8 特征经 `C3k2 → Conv s2 (P4/16) → C3k2 → Conv s2 (P5/32) → C3k2 → SPPF → C2PSA` 提取多尺度特征，后续颈部与检测头完全复用 YOLO26。
5. **检测头**：`OBB26`（旋转框）或 `Detect`（水平框），`end2end=True`，`reg_max=1`。

### 模型配置

| 配置文件 | 检测头 | 默认类别数 | 规模（n 尺度） | 适用模态 / 数据集 |
| --- | --- | --- | --- | --- |
| `ultralytics/cfg/models/26/yolo26-mm-gated-obb.yaml` | `OBB26` | 3（由 data.yaml 覆盖） | 33 模块，融合前约 2.71M 参数（fused 2.51M） | 可见光 + 红外（DroneVehicle）、可见光 + SAR（OGSOD-2.0-mm） |
| `ultralytics/cfg/models/26/yolo26-mm-gated.yaml` | `Detect` | 1 | 33 模块，约 2.57M 参数 | 可见光 + 红外（MMUAV aligned，HBB） |
| `ultralytics/cfg/models/26/yolo26-multimodal-obb.yaml` | `OBB26_ATAH` | 3 | 53 模块，约 4.05M 参数 | 可见光 + SAR（OGSOD-2.0-mm，早期 ATAH/CIFusion 方案） |

> 模型文件均声明 `ch: 6`、`scales` 支持 `n/s/m/l/x`；文件名不带尺度后缀时默认构建 `n` 尺度。

## 数据集

所有配对数据集使用统一的 `data.yaml` 约定：`train/val/test` 指向可见光（RGB），`train_ir/val_ir/test_ir` 指向第二模态（红外 IR 或 SAR），`channels: 6` 声明单样本为两个 3 通道模态堆叠。

```yaml
train: ./OBBCrop/images/train
val: ./OBBCrop/images/val
test: ./OBBCrop/images/test

train_ir: ./OBBCrop/image/train   # 红外 IR 或 SAR 图像，与 RGB 同名配对
val_ir: ./OBBCrop/image/val
test_ir: ./OBBCrop/image/test

channels: 6  # 可见光(3) + 第二模态(3)
names:
  0: car
```

| 数据集目录 | 模态组合 | 标注 / 任务 | 划分与规模 | 类别 |
| --- | --- | --- | --- | --- |
| `datasets/DroneVehicle` | 可见光 + 红外（IR） | OBB（8 点归一化） | train 17,990 / val 1,469 / test 8,980 对 | car, truck, bus, van, freight_car |
| `datasets/OGSOD-2.0-mm` | 可见光 + SAR | OBB（8 点归一化） | train 14,250 / val 2,035 / test 4,074 对 | bridge, harbor, storage_tank |
| `datasets/mmuav_mm_hbb` | 可见光 + 红外（配准后） | HBB（5 列） | train 26,414 / val 12,955 对，共 87,497 框 | drone |

### DroneVehicle（可见光 + 红外，OBB）

- 目录：`datasets/DroneVehicle/OBBCrop/`，`images/{train,val,test}` 为可见光，`image/{train,val,test}` 为同名的红外图像，`labels/{train,val,test}` 为 8 点 OBB 标签（`cls x1 y1 x2 y2 x3 y3 x4 y4`，坐标归一化到 `[0,1]`）；`data.yaml` 已配置 `channels: 6` 与 `train_ir/val_ir/test_ir`。
- 标签由 `datasets/dv_obb_labels.py` 从原始 XML 标注转换；类别顺序 `car, truck, bus, van, freight_car` 与脚本中 `NAME_TO_ID` 严格对应。
- 训练：`yolo26-mm-gated-obb.yaml` + `datasets/DroneVehicle/data.yaml`（即当前 `train.py` 生效配置，输出 `mm_obb_n_640`）。

### OGSOD-2.0-mm（可见光 + SAR，OBB）

- 目录：`datasets/OGSOD-2.0-mm/`，`images/{train,val,test}` 为可见光，`images_ir/{train,val,test}` 为配对的 SAR 图像，`labels/` 为 8 点 OBB 标签；`data.yaml` 中 `train/val/test` 与 `train_ir/val_ir/test_ir` 成对指向两模态，`channels: 6`。
- 由 `datasets/convert_ogsod_multimodal.py` 从 `datasets/OGSOD-2.0`（`rgb/` 与 `sar/` 两模态 + DOTA 风格多边形标签）生成：保留双模态原始像素，标签归一化为 YOLO OBB。3 类：`bridge, harbor, storage_tank`。
- 训练：复用可见光 + 红外 OBB 模型配置 `yolo26-mm-gated-obb.yaml`，仅将 `data` 换为 `datasets/OGSOD-2.0-mm/data.yaml`；SAR 作为第二模态进入 `*_ir` 槽位。若迁移仓库路径，注意更新 `data.yaml` 中的绝对 `path`。

### MMUAV（可见光 + 红外，HBB）

- 原始数据：`datasets/mmuav_cleaned/{rgb,ir}` 为可见光与红外图像及 LabelMe rectangle 标注；两模态视场/视角并不完全一致，直接通道拼接会引入错位监督。
- 转换脚本：
  - `datasets/convert_mmuav_yolo.py`：LabelMe rectangle → YOLO（`--task detect` 输出 5 列 HBB，`--task obb` 输出 8 点 OBB），仅做格式转换；
  - `datasets/convert_mmuav_aligned_mm.py`：逐帧几何配准——以可见光画布为基准，用相似变换（Umeyama SVD 估计 `s, R, t`）配准红外图像，结合全局先验 1 点平移假设与 2 点组合假设优选变换，并将红外框同步映射到可见光画布；输出对齐后的配对数据集及 `alignment.csv`（记录每帧变换参数与状态）。
- 现成数据：`datasets/mmuav_mm_hbb` 为对齐后的可见光 + 红外 HBB 数据集（`images/` 可见光，`images_ir/` 对齐红外，`labels/` 为 5 列 HBB，`channels: 6`，单类 `drone`）；train 26,414 对 / val 12,955 对，共 87,497 个框。
- 训练：`yolo26-mm-gated.yaml`（`Detect` 头）+ `datasets/mmuav_mm_hbb/data.yaml`（输出 `mm_n_640`）。

### 数据准备通用要求

- 配对要求：可见光与第二模态（IR / SAR）图像必须同名且空间对齐到同一画布坐标系；未对齐数据（如 MMUAV 原始数据）需先做几何配准再送入训练。
- 若需要新的数据集，只需按上述目录组织并写出包含 `train/val/test`、`train_ir/val_ir/test_ir` 与 `channels: 6` 的 `data.yaml`；更换数据集或标签后建议删除 `labels/*.cache` 触发缓存重建。

## 快速开始

### 安装

```bash
pip install -e .
```

### 训练

训练可见光 + 红外的 DroneVehicle OBB 模型（当前 `train.py` 生效配置）：

```python
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

model = YOLO(ROOT / "ultralytics/cfg/models/26/yolo26-mm-gated-obb.yaml")
model.train(
    data=ROOT / "datasets/DroneVehicle/data.yaml",
    epochs=200,
    patience=0,
    batch=64,
    imgsz=640,
    seed=42,
    device=0,
    workers=8,
    amp=True,
    name="mm_obb_n_640",
)
```

其余数据集只需替换 `data`（及对应检测头配置）：

```python
# 可见光 + SAR：OGSOD-2.0-mm（OBB）
model = YOLO(ROOT / "ultralytics/cfg/models/26/yolo26-mm-gated-obb.yaml")
model.train(data=ROOT / "datasets/OGSOD-2.0-mm/data.yaml", name="mm_ogsod_n_640", ...)

# 可见光 + 红外：MMUAV aligned（HBB）
model = YOLO(ROOT / "ultralytics/cfg/models/26/yolo26-mm-gated.yaml")
model.train(data=ROOT / "datasets/mmuav_mm_hbb/data.yaml", name="mm_n_640", ...)
```

### 验证

```python
from ultralytics import YOLO

model = YOLO("runs/obb/mm_obb_n_640/weights/best.pt")
metrics = model.val(split="test", plots=False)
print(metrics.results_dict)
```

- `data=` 会从权重保存的训练参数中自动恢复；`split="test"` 时会读取 `test` 与 `test_ir` 配对图像。
- 若本机 matplotlib 与 numpy 版本不兼容导致绘图报错，可加 `plots=False` 跳过 PR 曲线/混淆矩阵绘制。

### 推理

推理侧数据加载器不会自动配对双模态，需要先自行拼接为 6 通道再送入 `predict`（参考 `test.py`）：

```python
import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("runs/obb/mm_obb_n_640/weights/best.pt")
rgb = cv2.imread("path/to/visible.jpg")          # BGR, H×W×3
m2 = cv2.imread("path/to/infrared_or_sar.jpg")   # 3 通道读取（IR 或 SAR）
sample = np.dstack((rgb, m2))                    # H×W×6, 顺序必须为 [可见光, 第二模态]
results = model.predict(source=sample, imgsz=640, conf=0.25, iou=0.7)
```

> 6 通道顺序必须与训练时严格一致（通道 0:3 为可见光，3:6 为红外或 SAR）。权重 YAML 中 `ch: 6` 已记录，推理时 `_normalize_batch` 不会对 6 通道做 3 通道翻转。

## 关键实现

| 位置 | 说明 |
| --- | --- |
| `ultralytics/nn/modules/block.py` | `GatedFusion` 门控融合模块；`CIFusion`、`ATAHBlock`、`DeformableAlign`、`ModalSlice` 等早期多模态模块 |
| `ultralytics/nn/modules/__init__.py`、`ultralytics/nn/tasks.py` | 模块导出与 `parse_model` 注册（`GatedFusion` 输出通道取 `ch[f] // 2`） |
| `ultralytics/cfg/models/26/yolo26-mm-gated*.yaml` | GatedFusion 双流多模态模型配置（OBB / Detect） |
| `ultralytics/data/build.py`、`ultralytics/data/base.py` | 配对加载：`train_ir/val_ir/test_ir` 解析、按 stem 配对、6 通道堆叠、`set_rectangle` 重排时同步重排 IR 路径 |
| `datasets/convert_mmuav_yolo.py`、`datasets/convert_mmuav_aligned_mm.py`、`datasets/convert_ogsod_multimodal.py`、`datasets/dv_obb_labels.py` | 各数据集的格式转换与几何配准脚本 |
| `train.py`、`val.py`、`test.py` | 训练 / 验证 / 推理示例脚本 |

## 说明

- 本仓库基于 [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) 修改，沿用其 AGPL-3.0 许可，详见 [LICENSE](LICENSE)。
- 融合位置固定在 P3/8（单次融合、参数量小）；可进一步尝试 P3+P4 多尺度融合、更换门控形式或与早期 ATAH 方案对比消融。
