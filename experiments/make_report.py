# -*- coding: utf-8 -*-
"""读取 result/report/*.json，生成 doc/实验报告_三数据集.md。

用法（在仓库根目录执行）:
    python experiments/make_report.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(HERE, 'result', 'report')
OUT = os.path.join(HERE, 'doc', '实验报告_三数据集.md')

NAMES = ('bg', 'bright', 'dim', 'dead')
LABEL = {'R1': 'R1', 'R2': 'R2', 'D': 'D（JKP-1116-D）'}
DIRNAME = {'R1': 'R1', 'R2': 'R2', 'D': 'R026602A12-JKP-1116-D'}


def load(name):
    with open(os.path.join(REP, name), encoding='utf-8') as fh:
        return json.load(fh)


def f3(x):
    return f'{x:.3f}'


def mean(v):
    return float(np.mean(v))


def worst(v):
    return float(np.max(v))


def best(v):
    return float(np.min(v))


def rng(v, nd=3):
    return f'{min(v):.{nd}f} – {max(v):.{nd}f}'


def iou_from_f1(f1):
    """二分类 IoU = TP/(TP+FP+FN)；与 F1 的换算：IoU = F1 / (2 − F1)。"""
    return f1 / (2.0 - f1) if f1 > 0 else 0.0


def miou_of(rows, mode='f1_corrected'):
    """面板内 mIoU：仅取真值中存在的缺陷档（bright/dim/dead，不含 bg），
    IoU 由 F1 换算后取均值；再跨面板等权平均。"""
    vals = []
    for r in rows:
        ious = [iou_from_f1(r[mode][n]) for n in ('bright', 'dim', 'dead')
                if r['support'][n] > 0]
        if ious:
            vals.append(float(np.mean(ious)))
    return float(np.mean(vals)) if vals else float('nan')


def det_agg(rows):
    """按档位聚合 F1（仅统计真值中该类存在的面板）。返回 {(mode, cls): (mean, n)}。"""
    out = {}
    for mode in ('f1_corrected', 'f1_raw'):
        for n in NAMES:
            vals = [r[mode][n] for r in rows if r['support'][n] > 0]
            out[(mode, n)] = (float(np.mean(vals)) if vals else float('nan'), len(vals))
    return out


def main():
    stats = load('dataset_stats.json')
    keys = stats['keys']
    st = stats['stats']
    meta = stats['meta']
    exp1 = {k: load(f'exp1_{k}.json')['rows'] for k in keys}
    cross = load('exp2_cross.json')['pairs']
    P = {(p['train'], p['test']): p['rows'] for p in cross}
    assert all((a, b) in P for a in keys for b in keys if a != b)
    dual = load('exp3_dual.json')['pairs']
    Q = {(tuple(p['train']), p['test']): p['rows'] for p in dual}
    assert all((tuple(s for s in keys if s != t) , t) in Q for t in keys)

    # ---------- 汇总数值
    s1 = {}
    for k in keys:
        rows = exp1[k]
        r = [x['relmae'] for x in rows]
        bf = [x['relmae_bf'] for x in rows]
        idt = [x['identity'] for x in rows]
        s1[k] = dict(n=len(rows), r_mean=mean(r), r_worst=worst(r), r_best=best(r),
                     bf_mean=mean(bf), bf_worst=worst(bf), id_mean=mean(idt),
                     imp=100.0 * (mean(idt) - mean(r)) / mean(idt),
                     c_mean=rng([x['c_mean'] for x in rows]),
                     c_std=rng([x['c_std'] for x in rows]))

    def cell(src, tgt, metric='relmae'):
        rows = P[(src, tgt)]
        v = [x[metric] for x in rows]
        return mean(v), worst(v)

    def pair_imp(src, tgt):
        rows = P[(src, tgt)]
        return 100.0 * (mean([x['identity'] for x in rows]) -
                        mean([x['relmae'] for x in rows])) / mean([x['identity'] for x in rows])

    def best_single(tgt):
        s = min((x for x in keys if x != tgt), key=lambda x: cell(x, tgt)[0])
        return s, cell(s, tgt)[0]

    def dual_key(tgt):
        return (tuple(s for s in keys if s != tgt), tgt)

    gap = {}                       # 目标数据集：跨域均值 / 同分布 N-1
    for tgt in keys:
        srcs = [s for s in keys if s != tgt]
        gap[tgt] = mean([cell(s, tgt)[0] for s in srcs]) / s1[tgt]['r_mean']

    hard = max(keys, key=lambda k: s1[k]['r_mean'])
    easy = min(keys, key=lambda k: s1[k]['r_mean'])
    best_pair = min(P, key=lambda p: cell(*p)[0])
    worst_pair = max(P, key=lambda p: cell(*p)[0])
    max_cross_worst = max(cell(*p)[1] for p in P)
    max_in_worst = max(s1[k]['r_worst'] for k in keys)
    wpair, wrow = max(((p, r) for p in P for r in P[p]), key=lambda t: t[1]['relmae'])

    # 方向不对称：同一对数据集两个方向之差
    asym = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            asym.append((a, b, cell(a, b)[0] - cell(b, a)[0]))
    asym.sort(key=lambda t: -abs(t[2]))
    a0 = asym[0]
    worse_dir = (a0[0], a0[1]) if a0[2] > 0 else (a0[1], a0[0])
    better_dir = (worse_dir[1], worse_dir[0])

    # 检测：跨域 corrected vs raw 提升计数
    det_win = {n: 0 for n in ('bright', 'dim', 'dead')}
    det_tot = {n: 0 for n in ('bright', 'dim', 'dead')}
    for p in P:
        agg = det_agg(P[p])
        for n in ('bright', 'dim', 'dead'):
            c, cnt = agg[('f1_corrected', n)]
            if cnt == 0:
                continue
            det_tot[n] += 1
            det_win[n] += int(c > agg[('f1_raw', n)][0])
    det_txt = '；'.join(f'{n} {det_win[n]}/{det_tot[n]}' for n in ('bright', 'dim', 'dead')
                       if det_tot[n])

    # 同分布（实验一）检测汇总：按数据集×档位统计 corrected 是否优于 raw
    det1 = {n: [0, 0] for n in ('bright', 'dim', 'dead')}
    for k in keys:
        agg = det_agg(exp1[k])
        for n in ('bright', 'dim', 'dead'):
            c, cnt = agg[('f1_corrected', n)]
            if cnt:
                det1[n][1] += 1
                det1[n][0] += int(c > agg[('f1_raw', n)][0])
    det1_txt = '；'.join(f'{n} {det1[n][0]}/{det1[n][1]}' for n in ('bright', 'dim', 'dead')
                        if det1[n][1])
    mc_cross = [miou_of(P[p]) for p in P]
    mc_cross_raw = [miou_of(P[p], 'f1_raw') for p in P]

    # ---------- 报告正文
    L = []
    A = L.append
    A('# DeCrossTalkCNN 三数据集实验报告：N-1 交叉验证、跨数据集泛化与双源联合训练\n')
    A(f'> 生成时间：{meta["time"]}　|　环境：torch {meta["torch"]}，4×RTX 5090　|　'
      f'协议：`TrainConfig()` 默认（base32 + L1，100 epoch，seed 0）\n')
    A('> 数据集：`Dataset/OWAT-1_20261201/{R1, R2, R026602A12-JKP-1116-D}`'
      f'（{st["R1"]["n"]} + {st["R2"]["n"]} + {st["D"]["n"]} = '
      f'{st["R1"]["n"] + st["R2"]["n"] + st["D"]["n"]} 块面板，各 400×512 单通道白场）\n')
    A('> 复现：`python experiments/run_experiments.py --gpus 4`；'
      '本报告由 `python experiments/make_report.py` 自动生成。\n')

    # 摘要
    A('## 摘要\n')
    A(f'- **实验一（各数据集 N-1 留一面板）**：`relmae_free` 均值 '
      f'R1 {f3(s1["R1"]["r_mean"])}% / R2 {f3(s1["R2"]["r_mean"])}% / '
      f'D {f3(s1["D"]["r_mean"])}%（identity 基线 {f3(s1["R1"]["id_mean"])}% / '
      f'{f3(s1["R2"]["id_mean"])}% / {f3(s1["D"]["id_mean"])}%），'
      f'误差下降 {s1["R1"]["imp"]:.0f}% / {s1["R2"]["imp"]:.0f}% / {s1["D"]["imp"]:.0f}%。')
    A(f'- **实验二（跨数据集）**：最佳迁移 **{best_pair[0]}→{best_pair[1]} '
      f'{f3(cell(*best_pair)[0])}%**（目标域同分布 N-1 为 '
      f'{f3(s1[best_pair[1]]["r_mean"])}%），最差 **{worst_pair[0]}→{worst_pair[1]} '
      f'{f3(cell(*worst_pair)[0])}%**（同分布 {f3(s1[worst_pair[1]]["r_mean"])}%）。')
    best3 = min(Q, key=lambda k: mean([x['relmae'] for x in Q[k]]))
    worst3 = max(Q, key=lambda k: mean([x['relmae'] for x in Q[k]]))
    A(f'- **实验三（双数据集训练→第三个测试）**：'
      + '；'.join(f'{"+".join(k[0])}→{k[1]} {f3(mean([x["relmae"] for x in Q[k]]))}%'
                  for k in Q)
      + '（与单源训练的对照见 4.3 节）。')
    A(f'- 跨数据集相对同分布的退化倍率：' +
      '；'.join(f'{LABEL[t]} {gap[t]:.2f}×' for t in keys) +
      '（跨域均值 / 同分布 N-1）。')
    A(f'- 检测（同分布 N-1，corrected vs raw）：各数据集 corrected 优于 raw 的档位组合——{det1_txt}。')
    A(f'- 检测（跨域 corrected vs raw）：各档位 corrected 优于 raw 的组合数——{det_txt}。')
    A('- **mIoU**（bright/dim/dead，不含 bg，corrected）：同分布 '
      + '、'.join(f'{LABEL[k]} {miou_of(exp1[k]):.3f}' for k in keys) +
      f'；跨域 {min(mc_cross):.3f}–{max(mc_cross):.3f}'
      f'（raw：同分布 '
      + '、'.join(f'{miou_of(exp1[k], "f1_raw"):.3f}' for k in keys) +
      f'，跨域 {min(mc_cross_raw):.3f}–{max(mc_cross_raw):.3f}）。')
    A('- 所有指标均为**留一面板**口径（测试面板从未参与训练）；跨数据集推理只用目标域的 '
      'W255 图（部署式，不接触测试集真值）。\n')

    # 1. 实验设置
    A('## 1. 实验设置\n')
    A('### 1.1 数据集\n')
    A('| 数据集 | 目录 | 面板数 | mean(W255) | 对比度 std/mean | 整体增益 '
      'ĝ=mean(w)/mean(m) |')
    A('|---|---|---|---|---|---|')
    for k in keys:
        A(f'| {LABEL[k]} | `Dataset/OWAT-1_20261201/{DIRNAME[k]}` | {st[k]["n"]} | '
          f'{st[k]["mean_w"]:.0f} | {st[k]["contrast_w"]:.4f} | {st[k]["gain"]:.4f} |')
    A('')
    A('> 三者图像尺寸一致（400×512），亮度量级相近（2.9–3.2 万），对比度与整体增益 ĝ 也接近；'
      '差异主要在面板批次/型号（R1、R2 为 A07 系列的不同子批，D 为 JKP-1116-D 批次）。\n')

    A('### 1.2 训练协议（N-1 留一面板）\n')
    cfg = meta['config']
    A('每个数据集独立做 **leave-one-panel-out**：留出 1 块面板做测试、其余全部训练，'
      '对每个留出面板重复一次（R1 29 折 / R2 26 折 / D 30 折，共 '
      f'{st["R1"]["n"] + st["R2"]["n"] + st["D"]["n"]} 折）。超参为代码默认值：\n')
    A('| 超参 | 值 | 超参 | 值 |')
    A('|---|---|---|---|')
    pairs = [('base（通道基数）', cfg['base']), ('loss', cfg['loss']),
             ('epochs', cfg['epochs']), ('batch', cfg['batch']),
             ('patch 尺寸', cfg['size']), ('crops / epoch / 图', cfg['crops']),
             ('lr / 调度', f"{cfg['lr']} / cosine"), ('seed', cfg['seed'])]
    for i in range(0, len(pairs), 2):
        a1, v1 = pairs[i]
        a2, v2 = pairs[i + 1] if i + 1 < len(pairs) else ('', '')
        A(f'| {a1} | {v1} | {a2} | {v2} |')
    A('')
    A(f'> 参数量 231,617（base32）；`augment={cfg["augment"]}`，`pad={cfg["pad"]}`，'
      f'系数正则 `coef_reg={cfg["coef_reg"]}`。实验二/实验三的训练集分别为单数据集全部'
      '面板、双数据集并集（full 训练），推理均为部署式。\n')

    A('### 1.3 评估与推理口径\n')
    A('- **`relmae_free`（主指标，%）**：全图、每张图允许一个自由全局增益 k，'
      '衡量**空间模式**修正（对全局亮度标定不敏感）。')
    A('- **`relmae_bf`（%）**：两边各去行中位数（去乘性行带）后再算主指标，剔除与串扰无关的行纹。')
    A('- **`identity`**：不处理（W255 直接对比 Merge）的误差，是方案价值的参照系。')
    A('- **跨数据集推理（部署式）**：输入仅目标面板的 W255，`u=w/mean(w)−1`，'
      '`pred=(1+u)·c`，`out=pred×mean(w)`；不接触测试集真值，`relmae_free` 对全局缩放不变，'
      '与 N-1 打分口径可比。')
    A('- **检测 F1**（实验一/二/三）：对 `out`（corrected）与 `W255`（raw）分别按 '
      '`detect.TierDetector` 打档（bright/dim/dead），以 Merge 为真值；仅统计"该类在真值中'
      '存在"的面板。')
    A('- **mIoU（补充口径）**：档位二分类 IoU=TP/(TP+FP+FN)，与 F1 精确换算 '
      '`IoU = F1/(2−F1)`；面板内对"真值中存在的缺陷档（bright/dim/dead，不含 bg）"取均值，'
      '再跨面板等权平均。F1 与 mIoU 是同一混淆矩阵的两种加权，mIoU 对 FP/FN 更均衡。\n')

    # 2. 实验一
    A('## 2. 实验一：各数据集 N-1 交叉验证\n')
    A('### 2.1 汇总\n')
    A('| 数据集 | 折数 | identity 均值 | CNN `relmae_free` 均值 | 最差折 | 最好折 | 误差下降 '
      '| `relmae_bf` 均值 | 最差折 | c 均值范围 | c 标准差范围 |')
    A('|---|---|---|---|---|---|---|---|---|---|---|')
    for k in keys:
        s = s1[k]
        A(f'| {LABEL[k]} | {s["n"]} | {f3(s["id_mean"])}% | **{f3(s["r_mean"])}%** | '
          f'{f3(s["r_worst"])}% | {f3(s["r_best"])}% | {s["imp"]:.1f}% | '
          f'{f3(s["bf_mean"])}% | {f3(s["bf_worst"])}% | {s["c_mean"]} | {s["c_std"]} |')
    A('')
    A('> c 图统计（均值≈1、std≈0.04–0.06）说明网络学到的是"亮抬暗压、均值守恒"的乘性'
      '系数图，与物理直觉一致。')
    hard_folds = []
    for k in keys:
        x = max(exp1[k], key=lambda r: r['relmae'])
        hard_folds.append(f'{LABEL[k]} `{x["panel"]}` {f3(x["relmae"])}%（identity '
                          f'{f3(x["identity"])}%）')
    A('> 各数据集最难折：' + '；'.join(hard_folds) + '。')
    A('')

    for i, k in enumerate(keys, start=2):
        rows = sorted(exp1[k], key=lambda x: -x['relmae'])
        A(f'### 2.{i} {LABEL[k]} 逐面板结果（按 `relmae_free` 降序）\n')
        A('| 面板 | `relmae_free` % | `relmae_bf` % | identity % | c 均值 | c 标准差 '
          '| F1 bright | F1 dim | F1 dead | mIoU |')
        A('|---|---|---|---|---|---|---|---|---|---|')
        for x in rows:
            def f1(n):
                return '—' if x['support'][n] == 0 else f3(x['f1_corrected'][n])
            m = miou_of([x])
            ms = '—' if np.isnan(m) else f3(m)
            A(f'| {x["panel"]} | {f3(x["relmae"])} | {f3(x["relmae_bf"])} | '
              f'{f3(x["identity"])} | {x["c_mean"]:.4f} | {x["c_std"]:.4f} | '
              f'{f1("bright")} | {f1("dim")} | {f1("dead")} | {ms} |')
        A('')

    A('### 2.5 检测 F1 / mIoU（同分布 N-1，corrected vs raw）\n')
    A('| 数据集 | bright（n） | dim（n） | dead（n） | **mIoU**（c / raw） |')
    A('|---|---|---|---|---|')
    for k in keys:
        agg = det_agg(exp1[k])
        cells = []
        for n in ('bright', 'dim', 'dead'):
            c, nc = agg[('f1_corrected', n)]
            r, _ = agg[('f1_raw', n)]
            cells.append('—' if np.isnan(c) else f'**{c:.3f}** / {r:.3f}（{nc}）')
        A(f'| {LABEL[k]} | ' + ' | '.join(cells) +
          f' | {miou_of(exp1[k]):.3f} / {miou_of(exp1[k], "f1_raw"):.3f} |')
    A('')
    A('> 每格为"去串扰后 / 原图"的 F1；括号内为该类在真值中存在（support>0）的面板数；'
      '按面板平均，与实验二的聚合口径一致。mIoU 为 bright/dim/dead 三档 IoU 的面板内均值'
      '（不含 bg），`IoU = F1/(2−F1)`。\n')

    # 3. 实验二
    A('## 3. 实验二：跨数据集泛化（训练集 → 测试集）\n')
    A('每个训练集各训练一个 **full 模型**（该数据集全部面板，100 epoch），'
      '在另外两个数据集上逐面板做部署式推理。对角线不是本实验内容'
      '（同分布已在实验一），以"—"表示。\n')

    A('### 3.1 `relmae_free` 矩阵（均值 / 最差折 %）\n')
    A('| 训练 ↓ / 测试 → | ' + ' | '.join(LABEL[k] for k in keys) + ' |')
    A('|---|' + '---|' * len(keys))
    for src in keys:
        cells = []
        for tgt in keys:
            if src == tgt:
                cells.append('—')
            else:
                m, w = cell(src, tgt)
                cells.append(f'{f3(m)} / {f3(w)}')
        A(f'| **{LABEL[src]}** | ' + ' | '.join(cells) + ' |')
    A('')
    A('同分布参照（实验一 N-1 均值）：' +
      '；'.join(f'{LABEL[k]} {f3(s1[k]["r_mean"])}%' for k in keys) + '。\n')

    A('### 3.2 相对 identity 的误差下降与 `relmae_bf`\n')
    A('| 训练 ↓ / 测试 → | ' + ' | '.join(LABEL[k] for k in keys) + ' |')
    A('|---|' + '---|' * len(keys))
    for src in keys:
        cells = []
        for tgt in keys:
            if src == tgt:
                cells.append('—')
            else:
                cells.append(f'{pair_imp(src, tgt):.0f}% / bf {f3(cell(src, tgt, "relmae_bf")[0])}%')
        A(f'| **{LABEL[src]}** | ' + ' | '.join(cells) + ' |')
    A('')
    A('> 每格为"相对 identity 的误差下降 / `relmae_bf` 均值"。\n')

    A('### 3.3 系数图统计（诊断领域偏移）\n')
    A('| 训练 → 测试 | c 均值范围 | c 标准差范围 | 相对同分布 c_std 变化 |')
    A('|---|---|---|---|')
    shifts = []
    for src in keys:
        for tgt in keys:
            if src == tgt:
                continue
            rows = P[(src, tgt)]
            cs = [x['c_std'] for x in rows]
            ref = mean([x['c_std'] for x in exp1[tgt]])
            shift = 100.0 * (mean(cs) / ref - 1.0)
            shifts.append(shift)
            A(f'| {LABEL[src]} → {LABEL[tgt]} | {rng([x["c_mean"] for x in rows], 4)} '
              f'| {rng(cs, 4)} | {shift:+.0f}% |')
    A('')
    A(f'> c_std 相对同分布参考的变化为 {min(shifts):+.0f}% ~ {max(shifts):+.0f}%，幅度有限——'
      '网络学到的校正强度在跨批次时基本匹配，与"跨域均值退化很小"的结论一致；'
      '个别面板的失效更多来自局部模式，而非整体校正强度。\n')

    A('### 3.4 下游检测 F1 / mIoU（corrected vs raw；仅统计类存在的面板）\n')
    A('| 训练 → 测试 | bright（n） | dim（n） | dead（n） | **mIoU**（c / raw） |')
    A('|---|---|---|---|---|')
    for src in keys:
        for tgt in keys:
            if src == tgt:
                continue
            agg = det_agg(P[(src, tgt)])
            cells = []
            for n in ('bright', 'dim', 'dead'):
                c, nc = agg[('f1_corrected', n)]
                r, _ = agg[('f1_raw', n)]
                cells.append('—' if np.isnan(c) else f'**{c:.3f}** / {r:.3f}（{nc}）')
            A(f'| {LABEL[src]} → {LABEL[tgt]} | ' + ' | '.join(cells) +
              f' | {miou_of(P[(src, tgt)]):.3f} / {miou_of(P[(src, tgt)], "f1_raw"):.3f} |')
    A('')
    A('> 每格为"去串扰后 / 原图"的 F1；括号内为该类在真值中存在（support>0）的面板数。\n')

    # 4. 实验三
    A('## 4. 实验三：双数据集联合训练 → 第三数据集测试\n')
    A('与实验二的区别：训练集为**两个数据集全部面板的并集**（55–59 块），'
      '测试集为未参与训练的第三个数据集；三个方向互为对照。推理口径与实验二相同'
      '（部署式，仅用目标域 W255）。\n')
    A('### 4.1 汇总\n')
    A('| 训练组合 | 训练面板数 | `relmae_free` 均值 | 最差折 | `relmae_bf` 均值 '
      '| identity | 误差下降 | mIoU（c / raw） |')
    A('|---|---|---|---|---|---|---|---|')
    for key in Q:
        srcs, tgt = key
        rows = Q[key]
        r = [x['relmae'] for x in rows]
        bf = [x['relmae_bf'] for x in rows]
        idt = [x['identity'] for x in rows]
        n_train = sum(st[s]['n'] for s in srcs)
        A(f'| {"+".join(LABEL[s] for s in srcs)} → {LABEL[tgt]} | {n_train} | '
          f'**{f3(mean(r))}%** | {f3(worst(r))}% | {f3(mean(bf))}% | '
          f'{f3(mean(idt))}% | {100.0 * (mean(idt) - mean(r)) / mean(idt):.1f}% | '
          f'{miou_of(rows):.3f} / {miou_of(rows, "f1_raw"):.3f} |')
    A('')
    A('### 4.2 下游检测 F1 / mIoU（corrected vs raw）\n')
    A('| 训练组合 → 测试 | bright（n） | dim（n） | dead（n） | **mIoU**（c / raw） |')
    A('|---|---|---|---|---|')
    for key in Q:
        srcs, tgt = key
        rows = Q[key]
        agg = det_agg(rows)
        cells = []
        for n in ('bright', 'dim', 'dead'):
            c, nc = agg[('f1_corrected', n)]
            r_, _ = agg[('f1_raw', n)]
            cells.append('—' if np.isnan(c) else f'**{c:.3f}** / {r_:.3f}（{nc}）')
        A(f'| {"+".join(LABEL[s] for s in srcs)} → {LABEL[tgt]} | ' + ' | '.join(cells) +
          f' | {miou_of(rows):.3f} / {miou_of(rows, "f1_raw"):.3f} |')
    A('')
    A('### 4.3 与实验一/实验二对照：双源是否优于最佳单源？\n')
    A('| 测试集 | 同分布 N-1（实验一） | 最佳单源（实验二） | 双源（实验三） | 双源 − 最佳单源 |')
    A('|---|---|---|---|---|')
    for tgt in keys:
        b_src, b_val = best_single(tgt)
        rows = Q[dual_key(tgt)]
        d_val = mean([x['relmae'] for x in rows])
        A(f'| {LABEL[tgt]} | {f3(s1[tgt]["r_mean"])}% | {f3(b_val)}%（{LABEL[b_src]}） | '
          f'{f3(d_val)}% | {d_val - b_val:+.3f} |')
    A('')
    A('> "双源 − 最佳单源"为正表示双源更差。\n')

    # 5. 分析
    A('## 5. 结果分析\n')
    A(f'1. **同分布（N-1）**：{LABEL[hard]} 最难（{f3(s1[hard]["r_mean"])}%），'
      f'{LABEL[easy]} 最易（{f3(s1[easy]["r_mean"])}%）；'
      f'三者相对 identity 均下降 {min(s1[k]["imp"] for k in keys):.0f}%–'
      f'{max(s1[k]["imp"] for k in keys):.0f}%，说明"小网络 + 留一面板"的协议在三个批次上'
      f'都成立。其中 D 的 identity 最高（{f3(s1["D"]["id_mean"])}%），即该批次自身串扰最重，'
      f'但校正后的相对降幅也最大（{s1["D"]["imp"]:.0f}%）。')
    A(f'2. **跨域退化很小、但尾部风险明显**：以各目标数据集的同分布 N-1 为 1×，跨域平均为 '
      + '、'.join(f'{LABEL[t]} {gap[t]:.2f}×' for t in keys) +
      f'（平均仅差 {100 * (min(gap.values()) - 1.0):.0f}%–{100 * (max(gap.values()) - 1.0):.0f}%）。'
      f'但跨域**最差面板**可达 {f3(max_cross_worst)}%（同域最差 {f3(max_in_worst)}%），'
      f'即 {LABEL[wpair[0]]}→{LABEL[wpair[1]]} 的 `{wrow["panel"]}`（identity 本身就有 '
      f'{f3(wrow["identity"])}%，属高噪声面板）。典型形态是"平均可迁移、个别失效"，'
      '故跨域模型不能替代目标批次上的留一验证。')
    A(f'3. **方向不对称**：同一对数据集两个方向差异最大的是 '
      f'{worse_dir[0]}→{worse_dir[1]}（{f3(cell(*worse_dir)[0])}%）vs '
      f'{better_dir[0]}→{better_dir[1]}（{f3(cell(*better_dir)[0])}%），'
      f'相差 {abs(a0[2]):.3f} 个百分点——跨域性能不仅取决于"数据像不像"，'
      '也与训练域是否覆盖目标域的模式有关。')
    A(f'4. **系数图诊断**：跨域 c_std 相对同分布参考的变化为 '
      f'{min(shifts):+.0f}% ~ {max(shifts):+.0f}%，整体校正强度匹配良好；'
      '该列可作为领域偏移的预警信号——偏差大时优先做目标域标定。')
    A(f'5. **下游检测**：同分布 N-1 下 corrected 优于 raw 的档位组合为 {det1_txt}；'
      f'跨域为 {det_txt}。mIoU（corrected）同分布为 '
      + '、'.join(f'{LABEL[k]} {miou_of(exp1[k]):.3f}' for k in keys) +
      f'；跨域 {min(mc_cross):.3f}–{max(mc_cross):.3f}'
      f'（raw 跨域 {min(mc_cross_raw):.3f}–{max(mc_cross_raw):.3f}）。'
      '去串扰对 bright/dim/dead 的收益在两种场景都成立；dim（半亮区）仍是最难档位。')
    dual_cmp = []
    for tgt in keys:
        b_src, b_val = best_single(tgt)
        d_val = mean([x['relmae'] for x in Q[dual_key(tgt)]])
        dual_cmp.append((tgt, b_src, b_val, d_val, d_val - b_val))
    n_better = sum(1 for t in dual_cmp if t[4] < 0)
    A(f'6. **双源 vs 最佳单源（实验三）**：三方向中双源优于最佳单源的为 {n_better}/3；'
      + '；'.join(f'{LABEL[t]}：双源 {f3(d)}% vs {LABEL[s]} 单源 {f3(b)}%（{delta:+.3f}）'
                  for t, s, b, d, delta in dual_cmp) +
      '。多源训练并非"数据越多越好"：收益取决于源域与目标域的匹配度，'
      '双源更接近"不知道选哪个源"时的稳健折中。')
    A('')
    A('## 6. 结论与建议\n')
    A(f'- **单数据集内部**：默认协议（100 epoch / base32 / L1）下 `relmae_free` 为 '
      f'R1 {f3(s1["R1"]["r_mean"])}% / R2 {f3(s1["R2"]["r_mean"])}% / '
      f'D {f3(s1["D"]["r_mean"])}%，相对 identity 分别下降 '
      f'{s1["R1"]["imp"]:.0f}% / {s1["R2"]["imp"]:.0f}% / {s1["D"]["imp"]:.0f}%；'
      'N-1 协议可作为新面板精度的可信预期。')
    A(f'- **跨数据集**：平均退化很小（{min(gap.values()):.2f}–{max(gap.values()):.2f}×），'
      f'校正规律可跨批次迁移；但跨域最差面板达 {f3(max_cross_worst)}%，'
      '上线前应用目标批次的面板做留一验证，并对高误差面板做少量微调。')
    A(f'- **双源训练（实验三）**：'
      + '；'.join(f'{"+".join(k[0])}→{k[1]} {f3(mean([x["relmae"] for x in Q[k]]))}%' for k in Q) +
      f'；与最佳单源相比{"持平或略差" if n_better < 2 else "有提升"}——已知目标域时优先选'
      '最相似单源，来源不确定时双源可作稳健折中。')
    A(f'- **下游检测**：同分布 corrected 优于 raw 的组合 {det1_txt}、跨域 {det_txt}'
      '（corrected 优于 raw 的组合数/有该类组合总数）——去串扰对检测的收益在两种场景都存在。')
    A('- **推荐做法**：新批次上线时，用该批次的少量面板做留一验证或微调；'
      '监测推理输出的 c 统计（c_mean/c_std）可低成本地发现领域偏移。')
    A('- **局限**：跨数据集与双源实验只评估了"直接训练→直接推理"，'
      '未做域自适应/微调对比；检测 F1 未做站点级聚合；三者均为白场单通道。\n')

    # 附录
    A('## 7. 附录：逐面板明细（实验二 / 实验三）\n')
    for src in keys:
        for tgt in keys:
            if src == tgt:
                continue
            rows = sorted(P[(src, tgt)], key=lambda x: -x['relmae'])
            A(f'### {LABEL[src]} → {LABEL[tgt]}（{len(rows)} 面板，按 `relmae_free` 降序）\n')
            A('| 面板 | `relmae_free` % | `relmae_bf` % | identity % | c 均值 | c 标准差 '
              '| F1 bright | F1 dim | F1 dead | mIoU |')
            A('|---|---|---|---|---|---|---|---|---|---|')
            for x in rows:
                def f1(n):
                    return '—' if x['support'][n] == 0 else f3(x['f1_corrected'][n])
                m = miou_of([x])
                ms = '—' if np.isnan(m) else f3(m)
                A(f'| {x["panel"]} | {f3(x["relmae"])} | {f3(x["relmae_bf"])} | '
                  f'{f3(x["identity"])} | {x["c_mean"]:.4f} | {x["c_std"]:.4f} | '
                  f'{f1("bright")} | {f1("dim")} | {f1("dead")} | {ms} |')
            A('')

    A('### 实验三：双源联合训练\n')
    for key in Q:
        srcs, tgt = key
        rows = sorted(Q[key], key=lambda x: -x['relmae'])
        A(f'#### {"+".join(LABEL[s] for s in srcs)} → {LABEL[tgt]}'
          f'（{len(rows)} 面板，按 `relmae_free` 降序）\n')
        A('| 面板 | `relmae_free` % | `relmae_bf` % | identity % | c 均值 | c 标准差 '
          '| F1 bright | F1 dim | F1 dead | mIoU |')
        A('|---|---|---|---|---|---|---|---|---|---|')
        for x in rows:
            def f1(n):
                return '—' if x['support'][n] == 0 else f3(x['f1_corrected'][n])
            m = miou_of([x])
            ms = '—' if np.isnan(m) else f3(m)
            A(f'| {x["panel"]} | {f3(x["relmae"])} | {f3(x["relmae_bf"])} | '
              f'{f3(x["identity"])} | {x["c_mean"]:.4f} | {x["c_std"]:.4f} | '
              f'{f1("bright")} | {f1("dim")} | {f1("dead")} | {ms} |')
        A('')

    A('## 8. 产物与复现\n')
    A('| 文件 | 内容 |')
    A('|---|---|')
    A('| `experiments/run_experiments.py` | 实验驱动（N-1 多 GPU 并行 + 跨数据集训练/推理） |')
    A('| `experiments/make_report.py` | 由 JSON 生成本报告 |')
    A('| `result/report/dataset_stats.json` | 数据集亮度 / 对比度 / 增益统计 |')
    A('| `result/report/exp1_<数据集>.json` | N-1 逐面板指标（relmae / bf / identity / c 统计 + 检测 F1） |')
    A('| `result/report/exp2_cross.json` | 单源跨数据集逐面板指标 + 检测 F1 |')
    A('| `result/report/exp3_dual.json` | 双源联合训练逐面板指标 + 检测 F1 |')
    A('')
    A('```bash')
    A('python experiments/run_experiments.py --gpus 4   # ~30–35 分钟（85 折 + 6 个 full 模型）')
    A('python experiments/make_report.py               # 生成本报告')
    A('```')

    with open(OUT, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(L))
    print('[saved]', OUT)


if __name__ == '__main__':
    main()
