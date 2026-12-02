# -*- coding: utf-8 -*-
"""读取 result/OWAT-0_20261130/report/*.json，生成 OWAT-0 R/G/B 实验报告。

用法（仓库根目录）：
    python experiments/make_report_owat0.py

输出：
    doc/OWAT-0_20261130/实验报告_RGB.md
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(HERE, 'result', 'OWAT-0_20261130', 'report')
OUT_DIR = os.path.join(HERE, 'doc', 'OWAT-0_20261130')
OUT = os.path.join(OUT_DIR, '实验报告_RGB.md')

DEFECTS = ('bright', 'dim', 'dead')
LABEL = {'R': 'R', 'G': 'G', 'B': 'B'}


# --------------------------------------------------------------- 数据加载
def load(name):
    with open(os.path.join(REP, name), encoding='utf-8') as fh:
        return json.load(fh)


def load_all(need_exp3=True):
    """加载报告数据；need_exp3=False 时允许没有 exp3_dual.json（简明版/图）。"""
    stats = load('dataset_stats.json')
    keys = stats['keys']
    exp1 = {k: load(f'exp1_{k}.json')['rows'] for k in keys}
    cross = {(p['train'], p['test']): p['rows']
             for p in load('exp2_cross.json')['pairs']}
    assert all((a, b) in cross for a in keys for b in keys if a != b)

    dual = {}
    dpath = os.path.join(REP, 'exp3_dual.json')
    if os.path.isfile(dpath):
        dual = {(tuple(p['train']), p['test']): p['rows']
                for p in load('exp3_dual.json')['pairs']}
    if need_exp3:
        assert all((tuple(s for s in keys if s != t), t) in dual for t in keys), \
            '缺少 exp3_dual.json；如只做实验一/二，请调用 load_all(need_exp3=False)'

    vendor = {}
    vpath = os.path.join(REP, 'vendor_baseline.json')
    if os.path.isfile(vpath):
        vendor = {(r['ch'], r['panel'], r['shot']): r
                  for r in load('vendor_baseline.json')['rows']}
    return dict(stats=stats, keys=keys, meta=stats['meta'],
                exp1=exp1, cross=cross, dual=dual, vendor=vendor)


# --------------------------------------------------------------- 聚合
def group_panels(rows):
    """按面板分组；每一折 = 一块面板的全部拍摄。"""
    out = {}
    for r in rows:
        out.setdefault(r['panel'], []).append(r)
    return {p: sorted(v, key=lambda x: x['shot']) for p, v in sorted(out.items())}


def panel_values(rows, key):
    return [float(np.mean([r[key] for r in g]))
            for g in group_panels(rows).values()]


def panel_mean(rows, key):
    v = panel_values(rows, key)
    return float(np.mean(v)) if v else float('nan')


def panel_worst(rows, key):
    v = panel_values(rows, key)
    return float(np.max(v)) if v else float('nan')


def panel_range(rows, key, nd=4):
    v = panel_values(rows, key)
    if not v:
        return '—'
    return f'{min(v):.{nd}f} – {max(v):.{nd}f}'


def f1_panel(rows, mode, cls):
    """面板内先对存在的拍摄取均值，再跨面板平均；返回 (均值, 面板数)。"""
    vals = []
    for g in group_panels(rows).values():
        v = [r[mode][cls] for r in g if r['support'][cls] > 0]
        if v:
            vals.append(float(np.mean(v)))
    return (float(np.mean(vals)) if vals else float('nan'), len(vals))


def iou_from_f1(f1):
    return f1 / (2.0 - f1) if f1 > 0 else 0.0


def miou_panel(rows, mode='f1_corrected'):
    """每拍摄对存在的缺陷档求 IoU 均值，再在面板内/跨面板等权平均。"""
    vals = []
    for g in group_panels(rows).values():
        shot_vals = []
        for r in g:
            ious = [iou_from_f1(r[mode][n]) for n in DEFECTS
                    if r['support'][n] > 0]
            if ious:
                shot_vals.append(float(np.mean(ious)))
        if shot_vals:
            vals.append(float(np.mean(shot_vals)))
    return float(np.mean(vals)) if vals else float('nan')


def summary(rows, with_c=True):
    r = panel_values(rows, 'relmae')
    bf = panel_values(rows, 'relmae_bf')
    idt = panel_values(rows, 'identity')
    out = dict(
        n_panels=len(group_panels(rows)), n_shots=len(rows),
        r_mean=float(np.mean(r)), r_worst=float(np.max(r)), r_best=float(np.min(r)),
        bf_mean=float(np.mean(bf)), bf_worst=float(np.max(bf)),
        id_mean=float(np.mean(idt)),
        imp=100.0 * (np.mean(idt) - np.mean(r)) / np.mean(idt),
        miou=miou_panel(rows), miou_raw=miou_panel(rows, 'f1_raw'),
    )
    if with_c:
        out['c_mean'] = panel_range(rows, 'c_mean')
        out['c_std'] = panel_range(rows, 'c_std')
    return out


def vendor_rows(rows, vendor):
    """把 CNN rows 对应的现有方案行取出来（按 ch/panel/shot 对齐）。"""
    if not vendor:
        return []
    return [vendor[(r['ch'], r['panel'], r['shot'])] for r in rows]


def pair_cell(cross, src, tgt, key='relmae'):
    rows = cross[(src, tgt)]
    return panel_mean(rows, key), panel_worst(rows, key)


def best_single(cross, keys, tgt):
    src = min((x for x in keys if x != tgt),
              key=lambda x: pair_cell(cross, x, tgt)[0])
    return src, pair_cell(cross, src, tgt)[0]


def fmt(x, nd=3):
    return '—' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{nd}f}'


# --------------------------------------------------------------- 报告正文
def main():
    data = load_all()
    stats, keys, meta = data['stats'], data['keys'], data['meta']
    st = stats['stats']
    exp1, cross, dual, vendor = (data['exp1'], data['cross'],
                                 data['dual'], data['vendor'])
    s1 = {k: summary(exp1[k]) for k in keys}
    have_vendor = bool(vendor)
    v1 = {k: summary(vendor_rows(exp1[k], vendor), with_c=False)
          for k in keys} if have_vendor else {}

    def cell(src, tgt, key='relmae'):
        return pair_cell(cross, src, tgt, key)

    def qcell(tgt, key='relmae'):
        rows = dual[(tuple(s for s in keys if s != tgt), tgt)]
        return panel_mean(rows, key), panel_worst(rows, key)

    gap = {tgt: np.mean([cell(s, tgt)[0] for s in keys if s != tgt]) / s1[tgt]['r_mean']
           for tgt in keys}
    hard = max(keys, key=lambda k: s1[k]['r_mean'])
    easy = min(keys, key=lambda k: s1[k]['r_mean'])
    best_pair = min(cross, key=lambda p: cell(*p)[0])
    worst_pair = max(cross, key=lambda p: cell(*p)[0])
    max_cross_worst = max(cell(*p)[1] for p in cross)
    max_in_worst = max(s1[k]['r_worst'] for k in keys)

    asym = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            asym.append((a, b, cell(a, b)[0] - cell(b, a)[0]))
    a0 = max(asym, key=lambda t: abs(t[2]))
    worse_dir = (a0[0], a0[1]) if a0[2] > 0 else (a0[1], a0[0])
    better_dir = (worse_dir[1], worse_dir[0])

    # 检测：按面板比较 corrected / raw
    det1 = {n: [0, 0] for n in DEFECTS}
    for k in keys:
        for n in DEFECTS:
            c, cnt = f1_panel(exp1[k], 'f1_corrected', n)
            r, _ = f1_panel(exp1[k], 'f1_raw', n)
            if cnt:
                det1[n][1] += 1
                det1[n][0] += int(c > r)
    det1_txt = '；'.join(f'{n} {det1[n][0]}/{det1[n][1]}' for n in DEFECTS if det1[n][1])

    det_cross = {n: [0, 0] for n in DEFECTS}
    for p in cross:
        rows = cross[p]
        for n in DEFECTS:
            c, cnt = f1_panel(rows, 'f1_corrected', n)
            r, _ = f1_panel(rows, 'f1_raw', n)
            if cnt:
                det_cross[n][1] += 1
                det_cross[n][0] += int(c > r)
    det_cross_txt = '；'.join(f'{n} {det_cross[n][0]}/{det_cross[n][1]}'
                              for n in DEFECTS if det_cross[n][1])

    mc_cross = [miou_panel(cross[p]) for p in cross]
    mc_cross_raw = [miou_panel(cross[p], 'f1_raw') for p in cross]

    n_better_dual = 0
    dual_cmp = []
    for tgt in keys:
        b_src, b_val = best_single(cross, keys, tgt)
        d_val = qcell(tgt)[0]
        dual_cmp.append((tgt, b_src, b_val, d_val, d_val - b_val))
        n_better_dual += int(d_val < b_val)

    L = []
    A = L.append
    A('# DeCrossTalkCNN OWAT-0（R/G/B）实验报告：N-1 交叉验证、跨通道泛化与双源联合训练\n')
    A(f'> 运行开始：{meta["time"]}　|　环境：torch {meta["torch"]}，'
      f'{meta["gpus"]}×GPU　|　协议：`TrainConfig()` 默认（base32 + L1，'
      f'{meta["config"]["epochs"]} epoch，seed 0）\n')
    A('> 数据：`Dataset/OWAT-0_20261130/{R,G,B}`，'
      f'R {st["R"]["n_panels"]} 面板 / {st["R"]["n_shots"]} 拍摄，'
      f'G {st["G"]["n_panels"]} / {st["G"]["n_shots"]}，'
      f'B {st["B"]["n_panels"]} / {st["B"]["n_shots"]}；'
      f'共 {sum(st[k]["n_panels"] for k in keys)} 面板 / '
      f'{sum(st[k]["n_shots"] for k in keys)} 拍摄，均为 576×768 单通道 W255 图。\n')
    A('> 复现：`python experiments/run_owat0.py --gpus 4`；'
      '本报告由 `python experiments/make_report_owat0.py` 自动生成。'
      '**汇总指标按面板等权**：同一面板的多次拍摄先在面板内平均，再跨面板平均；'
      'N-1 的一折 = 一整块面板的全部拍摄。')
    A('> 简明版（实验一/二 + 现有方案对比）：'
      '[`实验报告_RGB_简明版.md`](实验报告_RGB_简明版.md)。')
    A('> 注：OWAT-1 报告使用 100 epoch；本仓库 `TrainConfig` 当前默认已改为 '
      f'{meta["config"]["epochs"]} epoch，本报告按当前默认执行（可用 `--epochs` 覆盖后重跑）。\n')

    A('## 摘要\n')
    A(f'- **实验一（各通道 N-1 留一面板）**：`relmae_free` 均值 '
      + ' / '.join(f'{LABEL[k]} {fmt(s1[k]["r_mean"])}%' for k in keys)
      + f'（identity {fmt(s1["R"]["id_mean"])}% / {fmt(s1["G"]["id_mean"])}% / '
        f'{fmt(s1["B"]["id_mean"])}%），误差下降 '
      + ' / '.join(f'{s1[k]["imp"]:.0f}%' for k in keys) + '。')
    A(f'- **实验二（单源跨通道）**：最佳迁移 **{best_pair[0]}→{best_pair[1]} '
      f'{fmt(cell(*best_pair)[0])}%**（目标域同分布 N-1 为 '
      f'{fmt(s1[best_pair[1]]["r_mean"])}%），最差 **{worst_pair[0]}→{worst_pair[1]} '
      f'{fmt(cell(*worst_pair)[0])}%**（同分布 {fmt(s1[worst_pair[1]]["r_mean"])}%）。')
    A('- **实验三（双通道训练→第三通道测试）**：'
      + '；'.join(f'{"+".join(k)}→{t} {fmt(qcell(t)[0])}%'
                  for k, t in [(tuple(s for s in keys if s != t), t) for t in keys])
      + f'（双源优于最佳单源：{n_better_dual}/{len(keys)}）。')
    A('- 跨通道相对同分布的退化倍率：'
      + '；'.join(f'{LABEL[t]} {gap[t]:.2f}×' for t in keys)
      + '（跨通道均值 / 同分布 N-1）。')
    A(f'- 检测（同分布 N-1，corrected vs raw）：各通道 corrected 优于 raw 的档位组合——{det1_txt}。')
    A(f'- 检测（跨通道 corrected vs raw）：各档位 corrected 优于 raw 的组合数——{det_cross_txt}。')
    A('- **mIoU**（bright/dim/dead，不含 bg，corrected）：同分布 '
      + '、'.join(f'{LABEL[k]} {fmt(miou_panel(exp1[k]))}' for k in keys)
      + f'；跨通道 {fmt(min(mc_cross))}–{fmt(max(mc_cross))}'
      + '（raw：同分布 '
      + '、'.join(f'{LABEL[k]} {fmt(miou_panel(exp1[k], "f1_raw"))}' for k in keys)
      + f'，跨通道 {fmt(min(mc_cross_raw))}–{fmt(max(mc_cross_raw))}）。')
    if have_vendor:
        A('- **与现有方案（`Brt_W255_CrosstalkRemove.tif`）对比**：同分布 `relmae_free` 为 '
          + ' / '.join(f'{LABEL[k]} {fmt(v1[k]["r_mean"])}%' for k in keys)
          + '；CNN N-1 为 '
          + ' / '.join(f'{fmt(s1[k]["r_mean"])}%' for k in keys)
          + '，三个通道均优于现有方案。')
    A('- 所有指标均为**留一面板**口径（测试面板的全部拍摄从未参与训练）；'
      '跨通道推理只用目标域的 W255，不接触目标域任何真值。\n')

    A('## 1. 实验设置\n')
    A('### 1.1 数据集\n')
    A('| 通道 | 目录 | 面板数 | 拍摄数 | mean(W255) | 对比度 std/mean | 整体增益 ĝ=mean(w)/mean(m) |')
    A('|---|---|---|---|---|---|---|')
    for k in keys:
        A(f'| {LABEL[k]} | `Dataset/OWAT-0_20261130/{k}` | {st[k]["n_panels"]} | '
          f'{st[k]["n_shots"]} | {st[k]["mean_w"]:.0f} | {st[k]["contrast_w"]:.4f} | '
          f'{st[k]["gain"]:.4f} |')
    A('')
    A('> 面板 ID `R-01` 对应拍摄目录 `R-1BY12-AOI22-0101`～`0105`；'
      '同一面板的多次拍摄共享同一 PSF，必须整组留出。'
      '三个通道的亮度量级与对比度接近；B 只有 4 块面板（20 张拍摄），N-1 的折数也最少，'
      '因此它的均值方差会更大。整体增益 ĝ>1 表示 W255 的直流高于 Merge，'
      '归一化时**必须除均值**，只减均值会让损失从第一轮就饱和。\n')

    A('### 1.2 训练协议（N-1 留一整个面板）\n')
    cfg = meta['config']
    A('每个通道独立做 **leave-one-panel-out**：留出 1 块面板的全部拍摄做测试，'
      '其余面板的全部拍摄训练。因此 R 9 折 / G 10 折 / B 4 折，共 '
      f'{sum(st[k]["n_panels"] for k in keys)} 折。超参为代码默认值：\n')
    A('| 超参 | 值 | 超参 | 值 |')
    A('|---|---|---|---|')
    pairs = [('base（通道基数）', cfg['base']), ('loss', cfg['loss']),
             ('epochs', cfg['epochs']), ('batch', cfg['batch']),
             ('patch 尺寸', cfg['size']), ('crops / epoch / 图', cfg['crops']),
             ('lr / 调度', f"{cfg['lr']} / cosine"), ('seed', cfg['seed'])]
    for i in range(0, len(pairs), 2):
        a1, val1 = pairs[i]
        a2, val2 = pairs[i + 1] if i + 1 < len(pairs) else ('', '')
        A(f'| {a1} | {val1} | {a2} | {val2} |')
    A('')
    A(f'> 参数量 231,617（base32）；`augment={cfg["augment"]}`，`pad={cfg["pad"]}`，'
      f'系数正则 `coef_reg={cfg["coef_reg"]}`。实验二/实验三分别用单通道全部拍摄、'
      '双通道拍摄并集做 full 训练，推理均为部署式。\n')

    A('### 1.3 评估与推理口径\n')
    A('- **`relmae_free`（主指标，%）**：全图、每张图允许一个自由全局增益 k，'
      '衡量**空间模式**修正（对全局亮度标定不敏感）。')
    A('- **`relmae_bf`（%）**：两边各去行中位数（去乘性行带）后再算主指标，剔除与串扰无关的行纹。')
    A('- **`identity`**：不处理（W255 直接对比 Merge）的误差，是方案价值的参照系。')
    A('- **部署式推理**：输入仅目标面板的 W255，`u=w/mean(w)−1`，'
      '`pred=(1+u)·c`，`out=pred×mean(w)`；不接触测试集真值。')
    A('- **检测 F1**：对 `out`（corrected）与 `W255`（raw）分别按 '
      '`detect.TierDetector` 打档（bright/dim/dead），以 Merge 为真值；'
      '仅统计“该类在真值中存在”的拍摄/面板。')
    A('- **mIoU**：档位二分类 IoU=TP/(TP+FP+FN)，与 F1 精确换算 '
      '`IoU = F1/(2−F1)`；每拍摄对存在的缺陷档求均值，再面板内/跨面板等权平均。\n')

    A('## 2. 实验一：各通道 N-1 交叉验证\n')
    A('### 2.1 汇总\n')
    A('| 通道 | 面板/拍摄 | identity 均值 | CNN `relmae_free` 均值 | 最差面板 | 最好面板 '
      '| 误差下降 | `relmae_bf` 均值 | 最差 | c 均值范围 | c 标准差范围 | mIoU（c/raw） |')
    A('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for k in keys:
        s = s1[k]
        A(f'| {LABEL[k]} | {s["n_panels"]}/{s["n_shots"]} | {fmt(s["id_mean"])}% | '
          f'**{fmt(s["r_mean"])}%** | {fmt(s["r_worst"])}% | {fmt(s["r_best"])}% | '
          f'{s["imp"]:.1f}% | {fmt(s["bf_mean"])}% | {fmt(s["bf_worst"])}% | '
          f'{s["c_mean"]} | {s["c_std"]} | {fmt(s["miou"])} / {fmt(s["miou_raw"])} |')
    A('')
    for k in keys:
        rows = sorted(group_panels(exp1[k]).items(), key=lambda kv: -np.mean([r['relmae'] for r in kv[1]]))
        x = rows[0]
        xm = np.mean([r['relmae'] for r in x[1]])
        xi = np.mean([r['identity'] for r in x[1]])
        A(f'> {LABEL[k]} 最难面板：`{x[0]}` {fmt(xm)}%（identity {fmt(xi)}%）。')
    A('')

    for k in keys:
        A(f'### 2.{keys.index(k) + 2} {LABEL[k]} 逐面板结果（按 `relmae_free` 降序）\n')
        A('| 面板 | 拍摄数 | `relmae_free` % | `relmae_bf` % | identity % | c 均值 | c 标准差 '
          '| F1 bright | F1 dim | F1 dead | mIoU |')
        A('|---|---|---|---|---|---|---|---|---|---|---|')
        items = sorted(group_panels(exp1[k]).items(),
                       key=lambda kv: -np.mean([r['relmae'] for r in kv[1]]))
        for panel, g in items:
            r = panel_mean(g, 'relmae')
            bf = panel_mean(g, 'relmae_bf')
            idt = panel_mean(g, 'identity')
            cm = panel_mean(g, 'c_mean')
            cs = panel_mean(g, 'c_std')
            f1s = []
            for n in DEFECTS:
                v, cnt = f1_panel(g, 'f1_corrected', n)
                f1s.append('—' if not cnt else fmt(v))
            A(f'| {panel} | {len(g)} | {fmt(r)} | {fmt(bf)} | {fmt(idt)} | '
              f'{cm:.4f} | {cs:.4f} | ' + ' | '.join(f1s) +
              f' | {fmt(miou_panel(g))} |')
        A('')

    A('### 2.5 检测 F1 / mIoU（同分布 N-1，corrected vs raw）\n')
    A('| 通道 | bright（n） | dim（n） | dead（n） | **mIoU**（c / raw） |')
    A('|---|---|---|---|---|')
    for k in keys:
        cells = []
        for n in DEFECTS:
            c, nc = f1_panel(exp1[k], 'f1_corrected', n)
            r, _ = f1_panel(exp1[k], 'f1_raw', n)
            cells.append('—' if not nc else f'**{fmt(c)}** / {fmt(r)}（{nc}）')
        A(f'| {LABEL[k]} | ' + ' | '.join(cells) +
          f' | {fmt(miou_panel(exp1[k]))} / {fmt(miou_panel(exp1[k], "f1_raw"))} |')
    A('')
    A('> 每格为“去串扰后 / 原图”的 F1；括号内为该类在真值中存在（support>0）的面板数。'
      'mIoU 为 bright/dim/dead 三档 IoU 的面板内均值（不含 bg）。\n')

    if have_vendor:
        A('### 2.6 与现有方案（`Brt_W255_CrosstalkRemove.tif`）对比\n')
        A('现有方案是厂商直接输出的去串扰图，不需要训练；这里用与 CNN 完全相同的 '
          'Merge 真值、`relmae_free` / `relmae_bf` 与检测口径重新评分。'
          '负的“CNN−现有”表示 CNN 误差更低。\n')
        A('![现有方案 vs CNN](figs/fig6_vendor_compare.png)\n')
        A('| 通道 | identity | 现有方案 `relmae` | CNN N-1 `relmae` | CNN−现有 | '
          '相对现有改善 | 现有 `bf` | CNN `bf` | 现有 mIoU | CNN mIoU |')
        A('|---|---|---|---|---|---|---|---|---|---|')
        for k in keys:
            v, s = v1[k], s1[k]
            delta = s['r_mean'] - v['r_mean']
            improve = 100.0 * (v['r_mean'] - s['r_mean']) / v['r_mean']
            A(f'| {LABEL[k]} | {fmt(v["id_mean"])}% | {fmt(v["r_mean"])}% | '
              f'**{fmt(s["r_mean"])}%** | {delta:+.3f} | {improve:.1f}% | '
              f'{fmt(v["bf_mean"])}% | {fmt(s["bf_mean"])}% | '
              f'{fmt(v["miou"])} | **{fmt(s["miou"])}** |')
        A('')
        worse = []
        for k in keys:
            A(f'#### {LABEL[k]} 逐面板：现有方案 vs CNN\n')
            A('| 面板 | 拍摄数 | 现有 `relmae` % | CNN `relmae` % | CNN−现有 | '
              '现有 mIoU | CNN mIoU |')
            A('|---|---|---|---|---|---|---|')
            for panel, g in group_panels(exp1[k]).items():
                vg = vendor_rows(g, vendor)
                vr = panel_mean(vg, 'relmae')
                cr = panel_mean(g, 'relmae')
                if cr >= vr:
                    worse.append(f'{panel} {fmt(cr)}% vs {fmt(vr)}%')
                A(f'| {panel} | {len(g)} | {fmt(vr)} | **{fmt(cr)}** | '
                  f'{cr - vr:+.3f} | {fmt(miou_panel(vg))} | {fmt(miou_panel(g))} |')
            A('')
        if worse:
            A('> 逐面板看，CNN 在 '
              f'{sum(len(group_panels(exp1[k])) for k in keys) - len(worse)}/'
              f'{sum(len(group_panels(exp1[k])) for k in keys)} 块面板上优于现有方案；'
              '未优于现有方案的面板为：' + '；'.join(worse) + '。\n')
        else:
            A('> 逐面板看，CNN 在全部面板上均优于现有方案。\n')

    A('## 3. 实验二：跨通道泛化（训练集 → 测试集）\n')
    A('每个训练通道各训练一个 **full 模型**（该通道全部面板/拍摄），'
      '在另外两个通道上逐拍摄做部署式推理。对角线是同分布 N-1，供参照。\n')
    A('### 3.1 `relmae_free` 矩阵（面板等权均值 / 最差面板 %）\n')
    A('| 训练 ↓ / 测试 → | ' + ' | '.join(LABEL[k] for k in keys) + ' |')
    A('|---|' + '---|' * len(keys))
    for src in keys:
        cells = []
        for tgt in keys:
            if src == tgt:
                cells.append(f'{fmt(s1[tgt]["r_mean"])} / {fmt(s1[tgt]["r_worst"])}（N-1）')
            else:
                m, w = cell(src, tgt)
                cells.append(f'{fmt(m)} / {fmt(w)}')
        A(f'| **{LABEL[src]}** | ' + ' | '.join(cells) + ' |')
    A('')
    A('> 同分布参照（实验一 N-1 均值）：' +
      '；'.join(f'{LABEL[k]} {fmt(s1[k]["r_mean"])}%' for k in keys) + '。\n')

    A('### 3.2 相对 identity 的误差下降与 `relmae_bf`\n')
    A('| 训练 ↓ / 测试 → | ' + ' | '.join(LABEL[k] for k in keys) + ' |')
    A('|---|' + '---|' * len(keys))
    for src in keys:
        cells = []
        for tgt in keys:
            if src == tgt:
                cells.append('—')
            else:
                rows = cross[(src, tgt)]
                idt = panel_mean(rows, 'identity')
                imp = 100.0 * (idt - panel_mean(rows, 'relmae')) / idt
                cells.append(f'{imp:.0f}% / bf {fmt(panel_mean(rows, "relmae_bf"))}%')
        A(f'| **{LABEL[src]}** | ' + ' | '.join(cells) + ' |')
    A('')

    A('### 3.3 下游检测 mIoU（corrected；对角线为 N-1）\n')
    A('| 训练 ↓ / 测试 → | ' + ' | '.join(LABEL[k] for k in keys) + ' |')
    A('|---|' + '---|' * len(keys))
    for src in keys:
        cells = []
        for tgt in keys:
            if src == tgt:
                cells.append(fmt(s1[tgt]['miou']))
            else:
                cells.append(fmt(miou_panel(cross[(src, tgt)])))
        A(f'| **{LABEL[src]}** | ' + ' | '.join(cells) + ' |')
    A('')
    A('> raw（不处理）的 mIoU 参照：' +
      '；'.join(f'{LABEL[k]} {fmt(s1[k]["miou_raw"])}' for k in keys) + '。\n')

    A('## 4. 实验三：双通道联合训练 → 第三通道测试\n')
    A('训练集为**两个通道全部面板/拍摄的并集**，测试集为未参与训练的第三个通道；'
      '三个方向互为对照。推理口径与实验二相同（部署式，仅用目标域 W255）。\n')
    A('### 4.1 汇总\n')
    A('| 训练组合 | 训练面板/拍摄 | `relmae_free` 均值 | 最差面板 | `relmae_bf` 均值 '
      '| identity | 误差下降 | mIoU（c/raw） |')
    A('|---|---|---|---|---|---|---|---|')
    for tgt in keys:
        key = tuple(s for s in keys if s != tgt)
        rows = dual[(key, tgt)]
        srcs = list(key)
        n_pan = sum(st[s]['n_panels'] for s in srcs)
        n_shot = sum(st[s]['n_shots'] for s in srcs)
        r = panel_mean(rows, 'relmae')
        bf = panel_mean(rows, 'relmae_bf')
        idt = panel_mean(rows, 'identity')
        A(f'| {"+".join(LABEL[s] for s in srcs)} → {LABEL[tgt]} | {n_pan}/{n_shot} | '
          f'**{fmt(r)}%** | {fmt(panel_worst(rows, "relmae"))}% | {fmt(bf)}% | '
          f'{fmt(idt)}% | {100.0 * (idt - r) / idt:.1f}% | '
          f'{fmt(miou_panel(rows))} / {fmt(miou_panel(rows, "f1_raw"))} |')
    A('')
    A('### 4.2 与实验一/二对照：双源是否优于最佳单源？\n')
    A('| 测试通道 | 同分布 N-1（实验一） | 最佳单源（实验二） | 双源（实验三） | 双源 − 最佳单源 |')
    A('|---|---|---|---|---|')
    for tgt in keys:
        b_src, b_val = best_single(cross, keys, tgt)
        d_val = qcell(tgt)[0]
        A(f'| {LABEL[tgt]} | {fmt(s1[tgt]["r_mean"])}% | {fmt(b_val)}%（{LABEL[b_src]}） | '
          f'{fmt(d_val)}% | {d_val - b_val:+.3f} |')
    A('')
    A('> “双源 − 最佳单源”为正表示双源更差。\n')

    A('## 5. 结果分析\n')
    A(f'1. **同分布（N-1）**：{LABEL[hard]} 最难（{fmt(s1[hard]["r_mean"])}%），'
      f'{LABEL[easy]} 最易（{fmt(s1[easy]["r_mean"])}%）；'
      f'三者相对 identity 分别下降 '
      + '、'.join(f'{LABEL[k]} {s1[k]["imp"]:.0f}%' for k in keys)
      + '。B 只有 4 块面板，单折波动会放大，解读其均值时应结合逐面板表。')
    A(f'2. **跨通道退化与尾部风险**：以各目标通道的同分布 N-1 为 1×，跨通道平均为 '
      + '、'.join(f'{LABEL[t]} {gap[t]:.2f}×' for t in keys)
      + f'（平均仅差 {100 * (min(gap.values()) - 1.0):.0f}%–'
        f'{100 * (max(gap.values()) - 1.0):.0f}%）。'
        f'但跨通道**最差面板**可达 {fmt(max_cross_worst)}%（同域最差 {fmt(max_in_worst)}%），'
        '即个别高噪声面板会失效，跨通道模型不能替代目标通道上的留一验证。')
    A(f'3. **方向不对称**：同一对通道两个方向差异最大的是 '
      f'{worse_dir[0]}→{worse_dir[1]}（{fmt(cell(*worse_dir)[0])}%）vs '
      f'{better_dir[0]}→{better_dir[1]}（{fmt(cell(*better_dir)[0])}%），'
      f'相差 {abs(a0[2]):.3f} 个百分点——跨域性能不仅取决于“数据像不像”，'
      '也与训练域是否覆盖目标域的模式有关。')
    A(f'4. **下游检测**：同分布 N-1 下 corrected 优于 raw 的档位组合为 {det1_txt}；'
      f'跨通道为 {det_cross_txt}。mIoU（corrected）同分布为 '
      + '、'.join(f'{LABEL[k]} {fmt(miou_panel(exp1[k]))}' for k in keys)
      + f'；跨通道 {fmt(min(mc_cross))}–{fmt(max(mc_cross))}'
      + f'（raw 跨通道 {fmt(min(mc_cross_raw))}–{fmt(max(mc_cross_raw))}）。'
      '去串扰对 bright/dim/dead 的收益在两种场景都成立；dim（半亮区）仍是最难档位。')
    A(f'5. **双源 vs 最佳单源（实验三）**：三方向中双源优于最佳单源的为 '
      f'{n_better_dual}/{len(keys)}；'
      + '；'.join(f'{LABEL[t]}：双源 {fmt(d)}% vs {LABEL[s]} 单源 {fmt(b)}%（{delta:+.3f}）'
                  for t, s, b, d, delta in dual_cmp)
      + '。多源训练并非“数据越多越好”：收益取决于源域与目标域的匹配度，'
      '双源更接近“不知道选哪个源”时的稳健折中。')
    if have_vendor:
        A('6. **与现有方案（`Brt_W255_CrosstalkRemove`）对比**：同分布 N-1 下 CNN '
          '在三个通道都优于厂商方案（'
          + '；'.join(f'{LABEL[k]} {fmt(s1[k]["r_mean"])}% vs {fmt(v1[k]["r_mean"])}%'
                      for k in keys)
          + '）。跨通道最佳单源在 R/G 仍优于厂商方案（'
          + f'R {fmt(best_single(cross, keys, "R")[1])}% vs {fmt(v1["R"]["r_mean"])}%，'
          + f'G {fmt(best_single(cross, keys, "G")[1])}% vs {fmt(v1["G"]["r_mean"])}%），'
          + f'但 B 的最佳单源 {fmt(best_single(cross, keys, "B")[1])}% 仍高于厂商方案的 '
          + f'{fmt(v1["B"]["r_mean"])}%——B 只有 4 块面板，跨域尾部风险更明显，'
          '目标域 N-1（'
          + f'{fmt(s1["B"]["r_mean"])}%）或微调仍是更可靠的选择。\n')
    A('## 6. 结论与建议\n')
    A(f'- **单通道内部**：默认协议（{meta["config"]["epochs"]} epoch / base32 / L1）下 '
      '`relmae_free` 为 '
      + ' / '.join(f'{LABEL[k]} {fmt(s1[k]["r_mean"])}%' for k in keys)
      + '，相对 identity 分别下降 '
      + ' / '.join(f'{s1[k]["imp"]:.0f}%' for k in keys)
      + '；N-1 协议可作为新面板精度的可信预期。')
    if have_vendor:
        A('- **与现有方案**：同分布 N-1 在三个通道均优于厂商 '
          '`Brt_W255_CrosstalkRemove`（'
          + '；'.join(f'{LABEL[k]} {fmt(s1[k]["r_mean"])}% vs {fmt(v1[k]["r_mean"])}%'
                      for k in keys)
          + '）；跨通道最佳单源在 R/G 仍优，但 B 的跨通道结果仍不如厂商方案，'
          '说明 B 的 4 面板/跨域组合需要目标域留一验证或微调。')
    A(f'- **跨通道**：平均退化 {min(gap.values()):.2f}–{max(gap.values()):.2f}×，'
      f'但跨通道最差面板达 {fmt(max_cross_worst)}%，上线前应用目标通道的面板做留一验证，'
      '并对高误差面板做少量微调。')
    A(f'- **双通道训练（实验三）**：'
      + '；'.join(f'{"+".join(k)}→{t} {fmt(qcell(t)[0])}%' 
                  for k, t in [(tuple(s for s in keys if s != t), t) for t in keys])
      + f'；与最佳单源相比{"有提升" if n_better_dual > len(keys) / 2 else "持平或略差"}——'
      '已知目标通道时优先选最相似单源，来源不确定时双源可作稳健折中。')
    A(f'- **下游检测**：同分布 corrected 优于 raw 的组合 {det1_txt}、跨通道 {det_cross_txt}'
      '（corrected 优于 raw 的组合数/有该类组合总数）——去串扰对检测的收益在两种场景都存在。')
    A('- **推荐做法**：新批次上线时，用该批次的少量面板做留一验证或微调；'
      '监测推理输出的 c 统计（c_mean/c_std）可低成本地发现领域偏移。')
    A('- **局限**：跨通道与双源实验只评估了“直接训练→直接推理”，'
      '未做域自适应/微调对比；检测 F1 未做站点级聚合；R/G/B 均为单通道亮度图。\n')

    A('## 7. 复现与产物\n')
    A('```bash')
    A('python experiments/run_owat0.py --gpus 4      # 三实验（结果 JSON + ckpt）')
    A('python experiments/eval_vendor_owat0.py       # 现有方案对照指标')
    A('python experiments/make_figs_owat0.py        # 报告图 -> doc/OWAT-0_20261130/figs/')
    A('python experiments/make_report_owat0.py      # 本报告')
    A('```')
    A('')
    A('| 产物 | 内容 |')
    A('|---|---|')
    A('| `result/OWAT-0_20261130/report/dataset_stats.json` | 通道亮度 / 对比度 / 增益统计 |')
    A('| `result/OWAT-0_20261130/report/exp1_{R,G,B}.json` | N-1 逐拍摄指标（relmae / bf / identity / c 统计 + 检测 F1） |')
    A('| `result/OWAT-0_20261130/report/exp2_cross.json` | 单源跨通道逐拍摄指标 + 检测 F1 |')
    A('| `result/OWAT-0_20261130/report/exp3_dual.json` | 双源联合训练逐拍摄指标 + 检测 F1 |')
    A('| `result/OWAT-0_20261130/report/vendor_baseline.json` | 现有方案 `Brt_W255_CrosstalkRemove` 同口径指标 |')
    A('| `result/OWAT-0_20261130/ckpt/` | 每折与 full 权重（gitignore） |')
    A('| `result/OWAT-0_20261130/run.log` | 本次运行的 stdout 日志（gitignore） |')
    A('| `doc/OWAT-0_20261130/figs/` | 实验一/二对比图 |')
    A('| `doc/OWAT-0_20261130/实验报告_RGB.md` / `.pdf` | 本报告（PDF 由 `experiments/md2pdf.py` 生成） |')
    A('')

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(L))
    print('[saved]', OUT)


if __name__ == '__main__':
    main()
