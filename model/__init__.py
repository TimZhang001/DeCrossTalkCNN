# -*- coding: utf-8 -*-
"""DeCrossTalkCNN 库包：模型与数据层模块。

model.py     Net 网络定义（coef/resid/log 输出参数化、消融构造参数、ckpt 存取）
dataset.py   OWATDataset / InputBuilder / PanelSplitter / ImageIO / PanelSample
loss.py      BaseLoss 及子类 + LOSS_REGISTRY（分档阈值与 detect.py 共用）
metrics.py   Metrics：relmae_free / relmae_bf / corr

入口脚本（仓库根目录）：train.py / run_eval.py / infer.py / detect.py。
注意：本包模块依赖根目录的 detect.py（loss.py 的 TIER_* 来源），
需以仓库根目录为工作目录（或已加入 sys.path）运行。
"""
