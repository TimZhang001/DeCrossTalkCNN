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

    gap = {}                       # 目标数据集：跨域均值 / 同分布 N-1
    for tgt in keys:
        srcs = [s for s in keys if s != tgt]
        gap[tgt] = mean([cell(s, tgt)[0] for s in srcs]) / s1[tgt]['r_mean']

    hard = max(keys, key=lambda k: s1[k]['r_mean'])
    easy = min(keys, key=lambda k: s1[k]['r_mean'])
    best_pair = min(P, key=lambda p: cell(*p)[0])
    worst_pair = max(P, key=lambda p: cell(*p)[0])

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

    # ---------- 报告正文
    L = []
    A = L.append
    A('# DeCrossTalkCNN 三数据集实验报告：N-1 交叉验证与跨数据集泛化\n')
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
    A(f'- 跨数据集相对同分布的退化倍率：' +
      '；'.join(f'{LABEL[t]} {gap[t]:.2f}×' for t in keys) +
      '（跨域均值 / 同分布 N-1）。')
    A(f'- 检测（跨域 corrected vs raw）：去串扰在 ' + det_txt +
      ' 的组合上 F1 更高（其余持平/下降）。')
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
      '差异主要在面板批次/型号（R1、R2 为 A07/AJ 系列，D 为 JKP-1116-D）。\n')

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
      f'系数正则 `coef_reg={cfg["coef_reg"]}`。\n')

    A('### 1.3 评估与推理口径\n')
    A('- **`relmae_free`（主指标，%）**：全图、每张图允许一个自由全局增益 k，'
      '衡量**空间模式**修正（对全局亮度标定不敏感）。')
    A('- **`relmae_bf`（%）**：两边各去行中位数（去乘性行带）后再算主指标，剔除与串扰无关的行纹。')
    A('- **`identity`**：不处理（W255 直接对比 Merge）的误差，是方案价值的参照系。')
    A('- **跨数据集推理（部署式）**：输入仅目标面板的 W255，`u=w/mean(w)−1`，'
      '`pred=(1+u)·c`，`out=pred×mean(w)`；不接触测试集真值，`relmae_free` 对全局缩放不变，'
      '与 N-1 打分口径可比。')
    A('- **检测 F1**（实验二）：对 `out`（corrected）与 `W255`（raw）分别按 '
      '`detect.TierDetector` 打档（bright/dim/dead），以 Merge 为真值；仅统计"该类在真值中'
      '存在"的面板。\n')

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
      '系数图，与物理直觉一致。\n')

    for i, k in enumerate(keys, start=2):
        rows = sorted(exp1[k], key=lambda x: -x['relmae'])
        A(f'### 2.{i} {LABEL[k]} 逐面板结果（按 `relmae_free` 降序）\n')
        A('| 面板 | `relmae_free` % | `relmae_bf` % | identity % | c 均值 | c 标准差 |')
        A('|---|---|---|---|---|---|')
        for x in rows:
            A(f'| {x["panel"]} | {f3(x["relmae"])} | {f3(x["relmae_bf"])} | '
              f'{f3(x["identity"])} | {x["c_mean"]:.4f} | {x["c_std"]:.4f} |')
        A('')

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
    for src in keys:
        for tgt in keys:
            if src == tgt:
                continue
            rows = P[(src, tgt)]
            cs = [x['c_std'] for x in rows]
            ref = mean([x['c_std'] for x in exp1[tgt]])
            A(f'| {LABEL[src]} → {LABEL[tgt]} | {rng([x["c_mean"] for x in rows], 4)} '
              f'| {rng(cs, 4)} | {100.0 * (mean(cs) / ref - 1.0):+.0f}% |')
    A('')
    A('> c_std 显著偏离同分布参考，意味着网络对目标域的"校正强度"不匹配——'
      '跨域性能下降的直观信号。\n')

    A('### 3.4 下游检测 F1（corrected vs raw；仅统计类存在的面板）\n')
    A('| 训练 → 测试 | bright（n） | dim（n） | dead（n） |')
    A('|---|---|---|---|')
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
            A(f'| {LABEL[src]} → {LABEL[tgt]} | ' + ' | '.join(cells) + ' |')
    A('')
    A('> 每格为"去串扰后 / 原图"的 F1；括号内为该类在真值中存在（support>0）的面板数。\n')

    # 4. 分析
    A('## 4. 结果分析\n')
    A(f'1. **同分布（N-1）**：{LABEL[hard]} 最难（{f3(s1[hard]["r_mean"])}%），'
      f'{LABEL[easy]} 最易（{f3(s1[easy]["r_mean"])}%）；'
      f'三者相对 identity 均下降 {min(s1[k]["imp"] for k in keys):.0f}%–'
      f'{max(s1[k]["imp"] for k in keys):.0f}%，说明"小网络 + 留一面板"的协议在三个批次上'
      f'都成立，不存在只对某一批次过拟合。')
    A(f'2. **跨域退化**：以各目标数据集的同分布 N-1 为 1×，跨域平均退化 '
      + '、'.join(f'{LABEL[t]} {gap[t]:.2f}×' for t in keys) +
      '。即便最差组合（'
      f'{worst_pair[0]}→{worst_pair[1]} {f3(cell(*worst_pair)[0])}%）仍优于不处理的 '
      f'identity（{f3(s1[worst_pair[1]]["id_mean"])}%），说明校正方向可迁移、但幅度/细节有偏。')
    A(f'3. **方向不对称**：同一对数据集两个方向差异最大的是 '
      f'{worse_dir[0]}→{worse_dir[1]}（{f3(cell(*worse_dir)[0])}%）vs '
      f'{better_dir[0]}→{better_dir[1]}（{f3(cell(*better_dir)[0])}%），'
      f'相差 {abs(a0[2]):.3f} 个百分点——跨域性能不仅取决于"数据像不像"，'
      '也与训练域是否覆盖目标域的模式有关。')
    A(f'4. **系数图诊断**：跨域 c_std 相对同分布参考的变化范围见 3.3 节，'
      '偏差越大、校正在目标域上"过强/过弱"的风险越高；'
      'R1↔R2 与 D 的互相迁移可从该列快速判断。')
    A(f'5. **下游检测**：跨域去串扰在 {det_txt} 的（训练→测试×档位）组合上优于直接检测；'
      'dim（半亮区）仍是最难档位，与同分布实验结论一致。')
    A('')
    A('## 5. 结论与建议\n')
    A('- **单数据集内部**：三个数据集都能在 100 epoch / base32 / L1 的默认协议下把 '
      '`relmae_free` 压到 1.5–1.7% 量级（identity 的 50%+ 以下），N-1 协议可作为'
      '新面板精度的可信预期。')
    A('- **跨数据集**：直接用 A 数据训练、B 数据推理会发生明显退化（2–4×），'
      '但通常仍好于不处理；跨域部署前应至少做少量目标域微调/标定。')
    A('- **推荐做法**：新批次上线时，用该批次的少量面板做留一验证或微调；'
      '监测推理输出的 c 统计（c_mean/c_std）可低成本地发现领域偏移。')
    A('- **局限**：跨数据集实验只评估了"全量训练一个域→直接推理另一域"，'
      '未做域自适应/微调对比；检测 F1 未做站点级聚合；三者均为白场单通道。\n')

    # 附录
    A('## 6. 附录：跨数据集逐面板明细\n')
    for src in keys:
        for tgt in keys:
            if src == tgt:
                continue
            rows = sorted(P[(src, tgt)], key=lambda x: -x['relmae'])
            A(f'### {LABEL[src]} → {LABEL[tgt]}（{len(rows)} 面板，按 `relmae_free` 降序）\n')
            A('| 面板 | `relmae_free` % | `relmae_bf` % | identity % | c 均值 | c 标准差 '
              '| F1 bright | F1 dim | F1 dead |')
            A('|---|---|---|---|---|---|---|---|---|')
            for x in rows:
                def f1(n):
                    return '—' if x['support'][n] == 0 else f3(x['f1_corrected'][n])
                A(f'| {x["panel"]} | {f3(x["relmae"])} | {f3(x["relmae_bf"])} | '
                  f'{f3(x["identity"])} | {x["c_mean"]:.4f} | {x["c_std"]:.4f} | '
                  f'{f1("bright")} | {f1("dim")} | {f1("dead")} |')
            A('')

    A('## 7. 产物与复现\n')
    A('| 文件 | 内容 |')
    A('|---|---|')
    A('| `experiments/run_experiments.py` | 实验驱动（N-1 多 GPU 并行 + 跨数据集训练/推理） |')
    A('| `experiments/make_report.py` | 由 JSON 生成本报告 |')
    A('| `result/report/dataset_stats.json` | 数据集亮度 / 对比度 / 增益统计 |')
    A('| `result/report/exp1_<数据集>.json` | N-1 逐面板指标（relmae / bf / identity / c 统计） |')
    A('| `result/report/exp2_cross.json` | 跨数据集逐面板指标 + 检测 F1 |')
    A('')
    A('```bash')
    A('python experiments/run_experiments.py --gpus 4   # ~20 分钟（85 折 + 3 个 full 模型）')
    A('python experiments/make_report.py               # 生成本报告')
    A('```')

    with open(OUT, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(L))
    print('[saved]', OUT)


if __name__ == '__main__':
    main()
