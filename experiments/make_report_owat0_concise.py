# -*- coding: utf-8 -*-
"""生成 OWAT-0 R/G/B 简明报告（实验一/二 + 现有方案对比，不含实验三）。

参考 doc/OWAT-1_20261201/实验报告_三数据集_简明版.md 的结构，内容从
result/OWAT-0_20261130/report/*.json 自动汇总。

用法（仓库根目录）：
    python experiments/make_report_owat0_concise.py
输出：
    doc/OWAT-0_20261130/实验报告_RGB_简明版.md
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import make_report_owat0 as R  # noqa: E402

OUT = os.path.join(HERE, 'doc', 'OWAT-0_20261130', '实验报告_RGB_简明版.md')


def fmt_pair(src, tgt, cross):
    m, w = R.pair_cell(cross, src, tgt)
    return f'{R.fmt(m)} / {R.fmt(w)}'


def f1_triple(rows, vrows, cls):
    """实验一：raw / 现有方案 / CNN 三者的 F1。"""
    raw, _ = R.f1_panel(rows, 'f1_raw', cls)
    v, _ = R.f1_panel(vrows, 'f1_corrected', cls)
    c, nc = R.f1_panel(rows, 'f1_corrected', cls)
    if not nc:
        return '—'
    best = max(raw, v, c)

    def one(x):
        return f'**{R.fmt(x)}**' if x == best else R.fmt(x)

    return f'{one(raw)} / {one(v)} / {one(c)}（{nc}）'


def miou_triple(rows, vrows):
    raw = R.miou_panel(rows, 'f1_raw')
    v = R.miou_panel(vrows)
    c = R.miou_panel(rows)
    best = max(raw, v, c)

    def one(x):
        return f'**{R.fmt(x)}**' if x == best else R.fmt(x)

    return f'{one(raw)} / {one(v)} / {one(c)}'


def main():
    data = R.load_all(need_exp3=False)
    stats, keys, meta = data['stats'], data['keys'], data['meta']
    st = stats['stats']
    exp1, cross, vendor = data['exp1'], data['cross'], data['vendor']
    s1 = {k: R.summary(exp1[k]) for k in keys}
    have_vendor = bool(vendor)
    v1 = {k: R.summary(R.vendor_rows(exp1[k], vendor), with_c=False)
          for k in keys} if have_vendor else {}

    def cell(src, tgt):
        return R.pair_cell(cross, src, tgt)

    best_pair = min(cross, key=lambda p: cell(*p)[0])
    worst_pair = max(cross, key=lambda p: cell(*p)[0])
    gap = {tgt: np.mean([cell(s, tgt)[0] for s in keys if s != tgt]) / s1[tgt]['r_mean']
           for tgt in keys}

    L = []
    A = L.append
    A('# DeCrossTalkCNN OWAT-0（R/G/B）实验报告（简明版）\n')
    A('> 内容：方法、实验一/二与现有方案对比；逐面板明细与完整分析见 '
      '[`实验报告_RGB.md`](实验报告_RGB.md)。\n')
    A(f'> 数据：`Dataset/OWAT-0_20261130/{{R,G,B}}`，'
      f'R {st["R"]["n_panels"]} 面板 / {st["R"]["n_shots"]} 拍摄，'
      f'G {st["G"]["n_panels"]} / {st["G"]["n_shots"]}，'
      f'B {st["B"]["n_panels"]} / {st["B"]["n_shots"]}；'
      f'共 {sum(st[k]["n_panels"] for k in keys)} 面板 / '
      f'{sum(st[k]["n_shots"] for k in keys)} 拍摄，均为 576×768 单通道 W255 图。\n')
    A(f'> 协议：`TrainConfig()` 默认（base32 + L1，{meta["config"]["epochs"]} epoch，'
      'seed 0，4×GPU）；实验一按**面板**留一，同一面板全部拍摄一起留出。\n')
    A('> 注：OWAT-1 报告为 100 epoch；本仓库当前默认已改为 '
      f'{meta["config"]["epochs"]} epoch，本报告按当前默认执行。\n')

    A('## 1. 方法\n')
    A('**任务**：MicroLED 面板去串扰——输入一张含串扰的全亮图 `W255`，输出无串扰的亮度图，'
      '再用它做亮/暗/死点检测。训练真值来自同面板的 `Brt_1BY4_Merge`'
      '（四相位交织的“每颗 LED 单测”图）。\n')
    A('**核心思想**：串扰把光“抹开”——亮处被压低、暗处被抬高。因此学一张**逐位置校正系数图** '
      '`c(x,y)`（亮处 >1、暗处 <1、均值≈1），做乘性校正：\n')
    A('```')
    A('u = w / mean(w) − 1              输入：零均值交流量')
    A('t = m / mean(m)                  真值：均值 1 的相对亮度')
    A('输入 3 通道 = [10u, X, Y]        X/Y 为整幅图的绝对坐标（串扰增益随位置变化）')
    A('网络输出   c = 1 + 0.5·tanh(d)')
    A('预测       pred = (1 + u) · c')
    A('部署       out = pred × mean(w)  只用输入 W255 自身统计量（不需要真值）')
    A('```\n')
    A('**网络**：轻量 U-Net（`cin→base→2base→4base`，两级平均池化 + 两路上采样 skip + 1×1 head）。'
      '默认 `base=32`，**231,617 参数**；circular padding、head 零初始化'
      '（训练起点 `pred = 1+u` 即“不校正”，网络只学偏离量）。\n')
    A('**训练**：随机 192×192 patch，batch 8，crops 2/图/epoch，Adam lr 1e-3 + cosine，'
      f'{meta["config"]["epochs"]} epoch，损失 `L1 + 0.02·mean|c|`，seed 0，数据增强关闭。\n')
    A('**评估**：')
    A('- `relmae_free`（主指标，%）：全图、每张图允许一个自由全局增益，衡量**空间模式**修正；')
    A('- `relmae_bf`（%）：去掉乘性行带后再算（剔除与串扰无关的行纹）；')
    A('- `identity`：不处理（W255 直接对比 Merge）的误差，作为参照。')
    A('')
    A('**检测**（相对整幅图均值 `r = I/mean(I)`）：亮点 bright `r≥1.6`、暗点 dim `0.4≤r<0.8`、'
      '死点 dead `r<0.4`。F1 为每档像素级二分类，仅在“真值中该类存在”的面板上平均；'
      'mIoU = 每面板 bright/dim/dead 的 IoU 均值（不含 bg，`IoU = F1/(2−F1)`）。\n')

    A('## 2. 实验设计\n')
    A('| 实验 | 训练集 | 测试集 | 规模 | 回答的问题 |')
    A('|---|---|---|---|---|')
    A(f'| **实验一** | 单个通道的其余面板（留一面板） | 该留出面板 | '
      f'R {st["R"]["n_panels"]} + G {st["G"]["n_panels"]} + B {st["B"]["n_panels"]} '
      f'= **{sum(st[k]["n_panels"] for k in keys)} 折** | 同分布下，对**新面板**能到多少精度 |')
    A('| **实验二** | **单个**通道全部面板（full） | 另外两个通道 | 3×2 = **6 组合** | '
      '单源模型跨通道的可迁移性 |')
    A('')
    A('> 实验一每折 = 一整块面板的全部拍摄（同面板多次拍摄共享 PSF，不能只留一次）。'
      '所有推理都是部署式的：只用目标面板的 W255，不接触目标域任何真值。'
      '现有方案 `Brt_W255_CrosstalkRemove.tif` 用同一套 Merge 真值/指标单独评分。\n')

    A('## 3. 实验结果\n')
    A('### 3.1 实验一：同分布留一面板（N-1）\n')
    fig1 = 'fig1_exp1_relmae_vendor.png' if have_vendor else 'fig1_exp1_relmae.png'
    A(f'![实验一 relmae_free 对比](figs/{fig1})\n')
    if have_vendor:
        A('| 通道 | 面板/拍摄 | identity | 现有方案 `relmae` | **CNN `relmae`** | '
          '误差下降（CNN） | mIoU（raw / 现有 / CNN） |')
        A('|---|---|---|---|---|---|---|')
        for k in keys:
            s, v = s1[k], v1[k]
            A(f'| {R.LABEL[k]} | {s["n_panels"]}/{s["n_shots"]} | {R.fmt(s["id_mean"])}% | '
              f'{R.fmt(v["r_mean"])}% | **{R.fmt(s["r_mean"])}%** | '
              f'{s["imp"]:.0f}% | '
              f'{R.fmt(s["miou_raw"])} / {R.fmt(v["miou"])} / **{R.fmt(s["miou"])}** |')
        A('')
        A(f'> CNN 在 R/G/B 均优于现有方案（'
          + '；'.join(f'{R.LABEL[k]} {R.fmt(s1[k]["r_mean"])}% vs '
                      f'{R.fmt(v1[k]["r_mean"])}%' for k in keys)
          + '）。G 最难，B 最易；R/G/B 相对 identity 分别下降 '
          + ' / '.join(f'{s1[k]["imp"]:.0f}%' for k in keys)
          + '。B 只有 4 块面板，单折波动会放大，解读其均值时应结合逐面板明细。\n')
    else:
        A('| 通道 | 面板/拍摄 | identity | **CNN `relmae_free`** | 误差下降 | '
          'mIoU（CNN/raw） |')
        A('|---|---|---|---|---|---|')
        for k in keys:
            s = s1[k]
            A(f'| {R.LABEL[k]} | {s["n_panels"]}/{s["n_shots"]} | {R.fmt(s["id_mean"])}% | '
              f'**{R.fmt(s["r_mean"])}%** | '
              f'{s["imp"]:.0f}% | {R.fmt(s["miou"])} / {R.fmt(s["miou_raw"])} |')
        A('')
        A(f'> G 最难（{R.fmt(s1["G"]["r_mean"])}%），B 最易（{R.fmt(s1["B"]["r_mean"])}%）；'
          'R/G/B 相对 identity 分别下降 '
          + ' / '.join(f'{s1[k]["imp"]:.0f}%' for k in keys) + '。'
          'B 只有 4 块面板，单折波动会放大，解读其均值时应结合逐面板明细。\n')

    A('### 3.2 实验一：亮/暗/死点检测 vs 现有方案\n')
    fig2 = 'fig2_exp1_detection_vendor.png' if have_vendor else 'fig2_exp1_detection.png'
    A(f'![实验一检测 F1 与 mIoU](figs/{fig2})\n')
    if have_vendor:
        A('下表为 bright/dim/dead 的像素级 F1，格式为 **raw / 现有方案 / CNN**；'
          '括号内 n 为该类在真值中存在（support>0）的面板数。'
          '现有方案为 `Brt_W255_CrosstalkRemove.tif`，三者使用相同的 Merge 真值与检测阈值。\n')
        A('| 通道 | bright F1（raw / 现有 / CNN） | dim F1（raw / 现有 / CNN） | '
          'dead F1（raw / 现有 / CNN） | mIoU（raw / 现有 / CNN） |')
        A('|---|---|---|---|---|')
        for k in keys:
            vg = R.vendor_rows(exp1[k], vendor)
            cells = [f1_triple(exp1[k], vg, n) for n in R.DEFECTS]
            A(f'| {R.LABEL[k]} | ' + ' | '.join(cells) +
              f' | {miou_triple(exp1[k], vg)} |')
        A('')
        A('> 实验一：CNN 在 R/G/B 的 dim 与 mIoU 均优于原图和现有方案；'
          'R 的 bright 提升明显；R/B 的 dead 与现有方案基本持平。\n')
    else:
        A('| 通道 | bright F1（c/raw） | dim F1（c/raw） | dead F1（c/raw） | **mIoU（c/raw）** |')
        A('|---|---|---|---|---|')
        for k in keys:
            cells = []
            for n in R.DEFECTS:
                c, nc = R.f1_panel(exp1[k], 'f1_corrected', n)
                r, _ = R.f1_panel(exp1[k], 'f1_raw', n)
                cells.append('—' if not nc else f'**{R.fmt(c)}** / {R.fmt(r)}（{nc}）')
            A(f'| {R.LABEL[k]} | ' + ' | '.join(cells) +
              f' | **{R.fmt(R.miou_panel(exp1[k]))}** / '
              f'{R.fmt(R.miou_panel(exp1[k], "f1_raw"))} |')
        A('')
        A('> 去串扰在所有通道上提升 bright/dim/dead 的检测；dim（半亮区）仍是最难档位，'
          '但相对原图提升最明显。\n')

    A('### 3.3 实验二：单源训练 → 跨通道测试\n')
    A('![实验二跨通道矩阵](figs/fig3_exp2_matrix.png)\n')
    A('矩阵为 `relmae_free` 均值 / 最差面板（%）；对角线为同分布 N-1：\n')
    A('| 训练 ↓ / 测试 → | ' + ' | '.join(R.LABEL[k] for k in keys) + ' |')
    A('|---|' + '---|' * len(keys))
    for src in keys:
        cells = []
        for tgt in keys:
            if src == tgt:
                cells.append(f'{R.fmt(s1[tgt]["r_mean"])} / {R.fmt(s1[tgt]["r_worst"])}（N-1）')
            else:
                cells.append(fmt_pair(src, tgt, cross))
        A(f'| **{R.LABEL[src]}** | ' + ' | '.join(cells) + ' |')
    A('')
    A(f'> 最佳迁移 **{best_pair[0]}→{best_pair[1]} {R.fmt(cell(*best_pair)[0])}%**；'
      f'最差 **{worst_pair[0]}→{worst_pair[1]} {R.fmt(cell(*worst_pair)[0])}%**。'
      '跨通道相对同分布的退化倍率：'
      + '、'.join(f'{R.LABEL[t]} {gap[t]:.2f}×' for t in keys)
      + '；平均可迁移，但个别高噪声面板会失效（尾部风险）。\n')

    A('### 3.4 实验一/二对比：同分布 vs 最佳单源\n')
    A('![实验一/二对比](figs/fig4_exp12_compare.png)\n')
    A('| 测试通道 | 同分布 N-1（实验一） | 最佳单源（实验二） | 最佳单源 / 同分布 |')
    A('|---|---|---|---|')
    for tgt in keys:
        src, val = R.best_single(cross, keys, tgt)
        A(f'| {R.LABEL[tgt]} | {R.fmt(s1[tgt]["r_mean"])}% | {R.fmt(val)}%（{R.LABEL[src]}） | '
          f'{val / s1[tgt]["r_mean"]:.2f}× |')
    A('')
    A('> 最佳单源已接近同分布（1.08–1.25×），说明校正规律可跨通道迁移；'
      '但上线前仍建议用目标通道的面板做留一验证或微调。\n')

    A('### 3.5 检测 mIoU：单源跨通道 vs 原图\n')
    A('![检测 mIoU 对比](figs/fig5_detection_miou.png)\n')
    A('| 目标通道 | 原图 raw | 最佳单源 CNN |')
    A('|---|---|---|')
    for tgt in keys:
        src, _ = R.best_single(cross, keys, tgt)
        A(f'| {R.LABEL[tgt]} | {R.fmt(R.miou_panel(exp1[tgt], "f1_raw"))} | '
          f'**{R.fmt(R.miou_panel(cross[(src, tgt)]))}** |')
    A('')
    A('> 跨通道去串扰在所有目标通道上都优于原图，检测收益与 `relmae` 的结论一致。\n')

    A('## 4. 结论\n')
    A(f'1. **同分布（实验一）**：默认协议把 `relmae_free` 从 identity 的 '
      f'{min(s1[k]["id_mean"] for k in keys):.1f}–'
      f'{max(s1[k]["id_mean"] for k in keys):.1f}% 降到 **'
      f'{min(s1[k]["r_mean"] for k in keys):.1f}–'
      f'{max(s1[k]["r_mean"] for k in keys):.1f}%**（R {R.fmt(s1["R"]["r_mean"])}% / '
      f'G {R.fmt(s1["G"]["r_mean"])}% / B {R.fmt(s1["B"]["r_mean"])}%），'
      f'误差下降 {min(s1[k]["imp"] for k in keys):.0f}%–'
      f'{max(s1[k]["imp"] for k in keys):.0f}%；N-1 数字可作为新面板的预期精度。')
    A('2. **检测**：去串扰稳定提升 bright/dim/dead 的 F1 与 mIoU（dim 最难但提升最大）；'
      '检测标准与训练损失共用 `detect.TIER_*`，训练目标与业务口径一致。')
    A(f'3. **单源跨通道（实验二）**：最佳迁移 {best_pair[0]}→{best_pair[1]} '
      f'{R.fmt(cell(*best_pair)[0])}%，平均退化约 '
      f'{min(gap.values()):.2f}–{max(gap.values()):.2f}×；但最差面板可达 '
      f'{R.fmt(max(cell(*p)[1] for p in cross))}%，上线前应做目标通道留一验证。')
    if have_vendor:
        A('4. **与现有方案**：同分布 N-1 在三个通道均优于厂商 '
          '`Brt_W255_CrosstalkRemove`（'
          + '；'.join(f'{R.LABEL[k]} {R.fmt(s1[k]["r_mean"])}% vs {R.fmt(v1[k]["r_mean"])}%'
                      for k in keys)
          + '）；跨通道最佳单源在 R/G 仍优，B 的跨通道结果仍不如厂商方案。')
    A('5. **建议**：新批次上线时，用该批次的少量面板做留一验证或微调；'
      '监控推理输出的 c 统计（c_mean≈1、c_std≈0.05）可低成本发现领域偏移。\n')

    A('## 5. 复现与产物\n')
    A('```bash')
    A('python experiments/run_owat0.py --stage stats       # 数据统计')
    A('python experiments/run_owat0.py --gpus 4 --stage exp1  # 实验一')
    A('python experiments/run_owat0.py --gpus 4 --stage exp2  # 实验二')
    A('python experiments/eval_vendor_owat0.py            # 现有方案对照')
    A('python experiments/make_figs_owat0.py             # 报告图')
    A('python experiments/make_report_owat0_concise.py   # 本简明版')
    A('```')
    A('')
    A('| 产物 | 内容 |')
    A('|---|---|')
    A('| `result/OWAT-0_20261130/report/*.json` | 实验一/二与现有方案逐拍摄指标 |')
    A('| `result/OWAT-0_20261130/ckpt/` | 每折与 full 权重（gitignore） |')
    A('| `doc/OWAT-0_20261130/figs/` | 本报告 5 张对比图 |')
    A('| `doc/OWAT-0_20261130/实验报告_RGB.md` | 详细版（逐面板与全部检测表） |')
    A('| `doc/OWAT-0_20261130/实验报告_RGB_简明版.md` | 本报告 |')
    A('')

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(L))
    print('[saved]', OUT)


if __name__ == '__main__':
    main()
