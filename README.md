# 去串扰 CNN（DeCrossTalkCNN）

针对 **OWAT-1 新数据集** 的基于 CNN 的去串扰方案。训练一个网络估计**逐位置系数图** `c(x,y)`，
输出 `pred = (1+u)·c`，其中 `u = w/mean(w) − 1`。

串扰把光"抹开"：亮处要乘 >1 的系数抬回来、暗处要乘 <1 的系数压下去，所以 `c` 在 1 上下各占一半。

本目录**自包含**，只依赖 numpy + Pillow（推理）+ torch（训练/推理）。方法直接移植自
`../exp/scheme1_cnn`，只改了数据层（尺寸与命名），网络结构与训练协议保持一致；
通道基数经消融改取 **base32**（`result/out/ablation_report.md`，relmae 1.617 / 1.458 最优；
该报告为本地实验产物**未随仓库提供**；验收 json `result/out/cnn_W.json` 已入库，
见第 4 节说明）。

**文档导航**：本文件（快速上手 / 数据约定 / 验收结果）·
[`doc/代码设计说明.md`](doc/代码设计说明.md)（整体设计思想与关键决策）·
[`doc/model_structure.md`](doc/model_structure.md)（网络逐层参数与结构图）·
[`doc/实验报告_三数据集_简明版.md`](doc/实验报告_三数据集_简明版.md)（方法 + 实验一/二设计 + 对比图）·
[`doc/实验报告_三数据集.md`](doc/实验报告_三数据集.md)（详细版，逐面板明细）。

---

## 0. 环境与数据路径

**依赖**（除下表外无任何框架绑定，`detect.py` 不依赖 torch，只在带 `--ckpt` 时才拉起推理）：

| 用途 | 依赖 |
|---|---|
| 数据读写 / 指标 / 检测（`model/dataset.py`、`detect.py`） | `numpy`、`Pillow` |
| 训练 / 推理 / 交叉验证（`train.py`、`infer.py`、`run_eval.py`） | `torch` |
| 重绘网络结构图 / OWAT-0 报告图（`doc/draw_net.py`、`experiments/make_figs_owat0.py`，可选） | `matplotlib` |

**数据路径**：数据集已随仓库，位于 `Dataset/OWAT-1_20261201/R1`（`*.tif` 不入库，仅本地存在）。
`train.py` / `run_eval.py` 的默认 `ROOT` 均为 `HERE/Dataset/OWAT-1_20261201/R1`
（`os.path.join(HERE, ...)`，与机器/绝对路径无关）：

- `train.py`：可用 `--root <R1 目录>` 覆盖，指向仓库外的数据也能跑；
- `run_eval.py`：**没有 `--root` 参数**（模块级常量 `ROOT`），需指向别处时改 `run_eval.py` 顶部的常量。

**OWAT-0 数据集**（另一套布局，576×768、R/G/B、每面板多次拍摄）位于
`Dataset/OWAT-0_20261130/{R,G,B}`：R 9 面板 / 43 拍摄，G 10 / 45，B 4 / 20。
`model/dataset.py` 会自动识别该布局；`experiments/run_owat0.py` 按**面板**留一
（同一面板的所有拍摄一起留出）复现三实验，结果在 `result/OWAT-0_20261130/`，
报告在 `doc/OWAT-0_20261130/`：

```bash
python experiments/run_owat0.py --gpus 4
python experiments/eval_vendor_owat0.py   # 现有方案 Brt_W255_CrosstalkRemove 对照
python experiments/make_figs_owat0.py
python experiments/make_report_owat0.py
python experiments/make_report_owat0_concise.py
```

---

## 1. 数据约定（新数据集）

```
Dataset/OWAT-1_20261201/R1/<面板>/BrtImage/*.tif
例：Dataset/OWAT-1_20261201/R1/R026608A07AL08/BrtImage/20261008_080303_Main_0_4_W255_cBrt_Org.tif
```

每块面板一个目录，`BrtImage/` 下 7 张图，**512 行 × 400 列**、单通道、float32：

| 文件（含） | 含义 | 用途 |
|---|---|---|
| `__Brt_Merge.tif` | 四相位交织的"每颗 LED 单测"图（无串扰） | **训练真值** |
| `_W255_cBrt_Org.tif` | 全亮图（含串扰） | **训练输入 / 部署输入** |
| `_WBY4-1..4_cBrt_Org.tif` | 只点亮 1/4 LED 的四个相位 | 不参与训练/部署 |
| `_G0_cBrt_Org.tif` | 黑电平 | 不参与训练/部署 |

共 **29 块面板 × 1 次拍摄 = 29 对 (Merge, W255)**。白场数据，单通道（无 R/G/B 之分）。

预处理（`OWATDataset.to_uv`）：

```
u = w / mean(w) − 1        # 输入：均值归 1 再减 1
t = m / mean(m)            # 真值：均值归 1，不减 1
输入 3 通道 = [10·u, X, Y]  # 10u 与坐标同量级；X/Y 是整幅图的绝对坐标 ±1
```

> 关键：**必须除均值**。只做 `w − mean` 会丢掉对比度，loss 从第一轮就饱和。

## 2. 训练

```bash
# 部署模型：见过全部 29 块面板（训练完 -> result/ckpt/full_W.pt）
python train.py --mode full --device cuda:0

# 评估：留一面板交叉验证（单 GPU，29 折，约 25 分钟）
python train.py --mode eval --device cuda:0

# 评估（多 GPU 并行，约 7 分钟） -> result/out/cnn_W.json
python run_eval.py --gpus 4

# 三种推荐口径（result/out/ablation_report.md 第 5 节；显式超参优先于预设）
python train.py --mode full --preset precision   # 默认：base32+l1，relmae 1.617/1.458
python train.py --mode full --preset balanced    # base16+wl1：1.640，dead IOU 0.913
python train.py --mode full --preset detect      # base16+softiou：dark IOU 0.299，relmae 2.183
```

**`--mode eval` 是判断'新面板能到多少'的唯一依据**——full 模式数据全见过、精度偏乐观，
只用于产出部署权重；验收数字只能来自留一面板的 eval（`doc/代码设计说明.md` 第 6.4 节）。

**train.py 常用 CLI**（全部超参由 `TrainConfig` 字段自动生成，`python train.py -h` 看全量）：

| 参数 | 说明 |
|---|---|
| `--root` | 数据集 `R1` 目录（默认仓库内 `Dataset/OWAT-1_20261201/R1`，见第 0 节） |
| `--mode` / `--preset` | `full`/`eval`；`precision`/`balanced`/`detect`（显式超参优先于预设） |
| `--base` / `--loss` | 网络宽度（8/16/32）/ 损失（l1,wl1,softiou） |
| `--class-weights` | `wl1` 分档权重 `bg,dim,dead,bright`，默认 `1,4,16,8` |
| `--augment` / `--no-augment` | 随机翻转增强（**默认关闭**，X/Y 坐标通道同步变号，见设计说明 6.3 节） |
| `--convs` / `--kernel` / `--pad` | 结构消融开关（默认 1 / 3 / circular，取消融最优值） |
| `--tag` / `--out` | 产物名（默认 `full_W`、`cnn_W`）与 ckpt 目录（默认 `result/ckpt/`） |
| `--device` | 如 `cuda:0`；缺省自动选可用 GPU，否则 CPU |

默认配置 = 消融最优口径（`precision`：**base32 + L1**，见 `result/out/ablation_report.md`）。
超参（与 `../exp/scheme1_cnn` 冻结协议一致；`epochs` 于 2026-12-02 由 50 上调为 100）：
100 epoch / batch 8 / 192×192 / crops 2 / lr 1e-3 + cosine / seed 0。

**产物**：`result/ckpt/full_W.pt`，231,617 参数（默认 base32；ckpt 内嵌结构信息，
`infer.py` 加载时自动还原，旧版裸 state_dict 权重仍兼容）。

**自检**：

```bash
python model/model.py     # 自检 Net() 参考结构（base=16）：params 58209 / init c 1.0 1.0
```

## 3. 推理

```bash
# 单文件（自动打分：同目录有 Merge 就用）
python infer.py --ckpt result/ckpt/full_W.pt --in <.../BrtImage/xxx_W255_cBrt_Org.tif> --out result/out_demo --score
# 整个数据集目录（递归找含 W255 的 tif）
python infer.py --ckpt result/ckpt/full_W.pt --in <.../R1> --out result/out_demo --save-c --score
# 强制 CPU
python infer.py --ckpt result/ckpt/full_W.pt --in <dir> --out result/out_demo --device cpu
```

输出 `<原名>_decnn.tif`（512×400 float32）。`--save-c` 时另出 `<原名>_c.tif`。

**部署只需要 W255 一张图**，不需要 Merge。绝对亮度按 `out = pred × mean(w)` 还原
（只用输入自身均值；与 Merge 真值尺度之间还差一个全局比值 `ĝ = mean(w)/mean(m) ≈ 1.08`，
这一步不再校正）。`relmae_free` 对全局缩放不变，所以指标不受这一步影响，
绝对标定由系统流程另行吸收。

**推理后该看到什么**：`c 均值 ≈ 1.000±0.005`、`std ≈ 0.05`、约一半像素 >1。

## 4. 目录结构与文件

```
DeCrossTalkCNN/
├── train.py  run_eval.py  infer.py  detect.py   # 入口脚本（命令行）
├── model/                                      # 库模块（包）
│   ├── model.py      Net 网络定义 + ckpt 存取
│   ├── dataset.py    数据发现 / 读图 / 归一化 / 划分
│   ├── loss.py       损失注册制（l1 / wl1 / softiou）
│   └── metrics.py    relmae_free / relmae_bf / corr
├── result/                                     # 产物目录（已 gitignore，见下）
│   ├── ckpt/         权重（full_W.pt、cnn_W_*.pt）
│   └── out/          实验 json / 报告（验收 json 例外入库）
├── experiments/                                # 实验驱动与报告生成（run_experiments / make_report）
├── Dataset/                                    # 数据集（*.tif 不入库）
├── doc/                                        # 设计文档、实验报告与网络结构图
└── README.md
```

| 文件 | 作用 |
|---|---|
| `model/model.py` | `Net`（`cin→base→2base→4base` 轻量 U-Net，两级池化 + 两路上采样 skip + 1×1 head，head 零初始化；`Net()` 参考结构 base16/58,209 参数，训练默认 base32/231,617 参数） |
| `model/dataset.py` | 发现/读图/归一化/按面板划分（`ImageIO` / `OWATDataset` / `InputBuilder` / `PanelSplitter`） |
| `model/loss.py` | `BaseLoss` / `L1Loss` / `WeightedL1Loss` / `SoftIoULoss` + `LOSS_REGISTRY`（分档阈值 import 自 `detect.py`） |
| `model/metrics.py` | 评估指标 `Metrics`（`relmae_free`、`relmae_bf`、`corr`） |
| `train.py` | `--mode full` / `--mode eval`（`TrainConfig` / `PRESETS` / `Trainer` / `Evaluator` / `Experiment`） |
| `run_eval.py` | 多 GPU 并行留一面板交叉验证 |
| `infer.py` | 推理 + 打分 + 导出 `c` |
| `detect.py` | 亮/暗/死点检测 + 对真值的 P/R/F1（下游应用；`TIER_*` 阈值与训练损失共用） |
| `README.md` | 本文件：快速上手 / 数据约定 / 验收结果 |
| `doc/代码设计说明.md` | 全部源码的设计思想、关键决策与实测效果 |
| `doc/model_structure.md` | `Net` 逐层参数、结构图与消融构造参数 |
| `doc/实验报告_三数据集.md` | 详细版：N-1 + 单源跨域 + 双源训练的逐面板明细与全部检测表 |
| `doc/实验报告_三数据集_简明版.md` | 简明图文版：方法 + 实验一/二设计与对比图（图在 `doc/figs/`） |
| `experiments/run_experiments.py` / `make_report.py` / `make_figs.py` / `md2pdf.py` | 实验驱动、详细报告、对比图与 PDF 生成（结果 JSON 在 `result/report/`） |
| `doc/draw_net.py` | 绘制 `doc/net_structure.png`（`python doc/draw_net.py`） |

> **产物与外部数据不在仓库内**：`Dataset/`（数据集，在仓库内但 `*.tif` 不入库）与 `result/`
> （权重、日志、推理输出）均被 `.gitignore` 排除——唯 `result/out/*.json`（验收指标）
> 例外保留入库（`result/out/cnn_W.json` 即如此）。消融报告
> `result/out/ablation_report.md` 为本地产物、未入库；验收数字已抄录在本文件第 5 节
> 与 `doc/代码设计说明.md` 第 10 节。

> 代码为面向对象结构：`model/dataset.py` → `OWATDataset` / `InputBuilder` / `PanelSplitter`，
> `model/loss.py` → `BaseLoss` 系列（`LOSS_REGISTRY` 注册），`model/metrics.py` → `Metrics`，
> `train.py` → `TrainConfig` / `Trainer` / `Evaluator` / `Experiment`，
> `infer.py` → `Predictor`。各类扩展点见 `doc/代码设计说明.md` 第 3.3 节。

## 5. 验收结果（留一面板交叉验证）

29 折、每折留出一块面板、测试面板从未参与训练（`train.py --mode eval` 实测，
来源 `result/out/cnn_W.json`（100 epoch 口径，已入库）；同表见 `doc/代码设计说明.md`
第 10.1 节）：

| 指标 | 不处理（identity） | 本方案 CNN | 相对改善 |
|---|---|---|---|
| `relmae_free` 均值 | 3.817 % | **1.609 %** | 误差降低约 **58%**（≈2.4×） |
| `relmae_free` 最差折 | 4.519 % | **2.556 %** | 最差面板也被压到 2.6% 以下 |
| `relmae_bf` 均值 | — | **1.453 %** | 去行带后更低 |

（单折 smoke：留出 R026608A07AL08 时，identity 4.475 % → CNN 1.543 % / 1.477 %）

## 6. 下游：亮暗点检测（detect.py）

去串扰的最终目的是亮暗点检测。检测标准（相对整幅图自身均值 r = I / mean(I)）：

| 档位 | 判据 | 说明 |
|---|---|---|
| 亮点 bright | `r >= 1.6` | LED 发光核心 |
| 暗点 dim | `0.4 <= r < 0.8` | 半亮区 |
| 死点 dead | `r < 0.4` | LED 间隙/坏点区（被串扰污染最重） |
| 背景 bg | `0.8 <= r < 1.6` | 正常像素，不报 |

阈值常量（`detect.TIER_*`）**唯一定义在 detect.py**，训练损失（`wl1`/`softiou` 的分档）
与下游检测共用同一套口径——训练目标和业务指标一致。

> **适用域**：标准定义在**绝对亮度域**（均值为正的物理亮度图）。零均值图（`u = w/mean(w)−1`）
> 不能直接做倍数判决（0×1.6=0 无意义）——用 `tier_map_ac()`，阈值仿射平移 −1
> （亮点 ⇔ `u ≥ +0.6`、暗点 ⇔ `−0.6 ≤ u < −0.2`、死点 ⇔ `u < −0.6`）；
> `tier_map()` 对均值 ≤0 的输入会直接报错。

```bash
# 检测已有的去串扰结果（infer.py 输出目录）
python detect.py --in result/out_demo
# 现场去串扰 + 检测 + 与原图对比 + 真值评分 + 导出档位图
python detect.py --in <W255 或目录> --ckpt result/ckpt/full_W.pt --raw --score --save-tier
```

`--score` 按档位报 precision/recall/F1（raw vs corrected 对照），把"去串扰质量"翻译成"检测质量"。
`--save-tier` 把档位图 `<原名>_tier.tif` 写到 `--in` 路径的**父目录**（`--in` 是单文件时即其所在目录）。
29 块面板实测（对真值 Merge，仅在类存在的面板上平均）：

| 档位 | 原图 raw | 去串扰后 corrected |
|---|---|---|
| bright（3/29 面板存在） | 0.241 | **0.723** |
| dead | 0.872 | **0.945** |
| dim | 0.251 | 0.353（最难类，边界敏感） |

亮点检测提升最大（串扰把核心压到 1.6 以下导致原图大量漏检），死点次之；暗点仍是最难类，
可作为后续用 `--preset detect`（softiou 损失）重训对比的切入点。完整消融与三种推荐口径见
`result/out/ablation_report.md`。
