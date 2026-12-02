# -*- coding: utf-8 -*-
"""生成简明实验报告所需的对比图 -> doc/figs/*.png

用法（在仓库根目录执行；只需 numpy + matplotlib）:
    python experiments/make_figs.py
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(HERE, 'result', 'report')
OUT = os.path.join(HERE, 'doc', 'figs')
os.makedirs(OUT, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

C = dict(raw='#90A4AE', cnn='#1E88E5', ident='#B0BEC5',
         n1='#43A047', single='#FB8C00', dual='#8E24AA', grid='#E0E0E0')
LABEL = {'R1': 'R1', 'R2': 'R2', 'D': 'D'}


def load(name):
    with open(os.path.join(REP, name), encoding='utf-8') as fh:
        return json.load(fh)


keys = load('dataset_stats.json')['keys']
exp1 = {k: load(f'exp1_{k}.json')['rows'] for k in keys}
exp2 = {(p['train'], p['test']): p['rows'] for p in load('exp2_cross.json')['pairs']}


def mean(v):
    return float(np.mean(v))


def iou_from_f1(f1):
    return f1 / (2.0 - f1) if f1 > 0 else 0.0


def miou(rows, mode='f1_corrected'):
    vals = []
    for r in rows:
        ious = [iou_from_f1(r[mode][n]) for n in ('bright', 'dim', 'dead') if r['support'][n] > 0]
        if ious:
            vals.append(float(np.mean(ious)))
    return float(np.mean(vals)) if vals else float('nan')


def det_agg(rows, mode, n):
    v = [r[mode][n] for r in rows if r['support'][n] > 0]
    return (float(np.mean(v)) if v else float('nan'), len(v))


def best_single(tgt):
    s = min((x for x in keys if x != tgt), key=lambda x: mean([r['relmae'] for r in exp2[(x, tgt)]]))
    return s, exp2[(s, tgt)]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('[fig]', name)


# ---------------------------------------------------------------- 图 1：实验一 relmae
def fig1():
    idt = [mean([r['identity'] for r in exp1[k]]) for k in keys]
    cnn = [mean([r['relmae'] for r in exp1[k]]) for k in keys]
    lo = [np.min([r['relmae'] for r in exp1[k]]) for k in keys]
    hi = [np.max([r['relmae'] for r in exp1[k]]) for k in keys]
    x = np.arange(len(keys))
    w = 0.34
    fig, ax = plt.subplots(figsize=(6.6, 3.8), dpi=180)
    b1 = ax.bar(x - w / 2, idt, w, color=C['ident'], label='identity（不处理）')
    b2 = ax.bar(x + w / 2, cnn, w, yerr=[np.array(cnn) - np.array(lo), np.array(hi) - np.array(cnn)],
                capsize=4, color=C['cnn'], label='DeCrossTalkCNN（N-1）',
                error_kw=dict(ecolor='#455A64', lw=1.0))
    for b, v in list(zip(b1, idt)) + list(zip(b2, cnn)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f'{v:.2f}%', ha='center', fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[k] for k in keys])
    ax.set_ylabel('relmae_free (%)')
    ax.set_ylim(0, max(idt) * 1.18)
    ax.set_title('实验一：各数据集留一面板（N-1），误差越低越好', fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc='upper center',
              bbox_to_anchor=(0.5, -0.14))
    save(fig, 'fig1_exp1_relmae.png')


# ---------------------------------------------------------------- 图 2：实验一 检测
def fig2():
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.6), dpi=180)
    x = np.arange(len(keys))
    w = 0.34
    for ax, (n, title) in zip(axes.flat[:3],
                              [('bright', '亮点 bright（≥1.6）'),
                               ('dim', '暗点 dim（0.4–0.8）'),
                               ('dead', '死点 dead（<0.4）')]):
        raw = [det_agg(exp1[k], 'f1_raw', n)[0] for k in keys]
        cor = [det_agg(exp1[k], 'f1_corrected', n)[0] for k in keys]
        cnt = [det_agg(exp1[k], 'f1_corrected', n)[1] for k in keys]
        ax.bar(x - w / 2, [0 if np.isnan(v) else v for v in raw], w,
               color=C['raw'], label='原图（raw）')
        ax.bar(x + w / 2, [0 if np.isnan(v) else v for v in cor], w,
               color=C['cnn'], label='去串扰后')
        for i, (r, c) in enumerate(zip(raw, cor)):
            if cnt[i] == 0:
                ax.text(i, 0.04, f'无该类真值', ha='center', fontsize=8, color='#616161')
            else:
                ax.text(i - w / 2, r + 0.02, f'{r:.2f}', ha='center', fontsize=8)
                ax.text(i + w / 2, c + 0.02, f'{c:.2f}', ha='center', fontsize=8,
                        color='#0D47A1')
        ax.set_xticks(x)
        ax.set_xticklabels(keys)
        ax.set_ylim(0, 1.1)
        ax.set_title(f'{title}  F1（n=存在该类面板数）', fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc='upper right')
    ax = axes[1, 1]
    raw = [miou(exp1[k], 'f1_raw') for k in keys]
    cor = [miou(exp1[k]) for k in keys]
    ax.bar(x - w / 2, raw, w, color=C['raw'], label='原图（raw）')
    ax.bar(x + w / 2, cor, w, color=C['cnn'], label='去串扰后')
    for i in range(len(keys)):
        ax.text(i - w / 2, raw[i] + 0.02, f'{raw[i]:.2f}', ha='center', fontsize=8)
        ax.text(i + w / 2, cor[i] + 0.02, f'{cor[i]:.2f}', ha='center', fontsize=8, color='#0D47A1')
    ax.set_xticks(x)
    ax.set_xticklabels(keys)
    ax.set_ylim(0, 0.85)
    ax.set_title('mIoU（bright/dim/dead 平均，不含 bg）', fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    fig.suptitle('实验一（同分布 N-1）：亮/暗/死点检测，去串扰前后对比', fontsize=12)
    save(fig, 'fig2_exp1_detection.png')


# ---------------------------------------------------------------- 图 3：实验二 矩阵
def fig3():
    M = np.full((len(keys), len(keys)), np.nan)
    for i, src in enumerate(keys):
        for j, tgt in enumerate(keys):
            if src != tgt:
                M[i, j] = mean([r['relmae'] for r in exp2[(src, tgt)]])
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad('#ECEFF1')
    fig, ax = plt.subplots(figsize=(5.8, 4.6), dpi=180)
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap,
                   vmin=np.nanmin(M) - 0.15, vmax=np.nanmax(M))
    for i, src in enumerate(keys):
        for j, tgt in enumerate(keys):
            raw = mean([r['identity'] for r in exp1[tgt]])
            if src == tgt:
                v = mean([r['relmae'] for r in exp1[tgt]])
                ax.text(j, i, f'{v:.2f}\nN-1 (raw {raw:.2f})', ha='center', va='center',
                        fontsize=8.5, color='#546E7A')
            else:
                ax.text(j, i, f'{M[i, j]:.2f}\n(raw {raw:.2f})', ha='center', va='center',
                        fontsize=9.5)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([LABEL[k] for k in keys])
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([LABEL[k] for k in keys])
    ax.set_xlabel('测试集')
    ax.set_ylabel('训练集')
    ax.set_title('实验二：单源训练 → 跨数据集测试（relmae_free 均值 %）', fontsize=11)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label('relmae_free (%)')
    save(fig, 'fig3_exp2_matrix.png')


# ---------------------------------------------------------------- 图 4：三实验对比
def fig4():
    idt = [mean([r['identity'] for r in exp1[k]]) for k in keys]
    n1 = [mean([r['relmae'] for r in exp1[k]]) for k in keys]
    single = []
    for tgt in keys:
        s, rows = best_single(tgt)
        single.append(mean([r['relmae'] for r in rows]))
    x = np.arange(len(keys))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.0, 3.9), dpi=180)
    series = [('identity（不处理）', idt, C['ident']),
              ('同分布 N-1（实验一）', n1, C['n1']),
              ('最佳单源（实验二）', single, C['single'])]
    for k, (name, vals, col) in enumerate(series):
        bars = ax.bar(x + (k - 1) * w, vals, w, color=col, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f'{v:.2f}',
                    ha='center', fontsize=8.2)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[k] for k in keys])
    ax.set_ylabel('relmae_free (%)')
    ax.set_ylim(0, max(idt) * 1.18)
    ax.set_title('实验一/二对比：identity / 同分布 N-1 / 最佳单源', fontsize=11)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc='upper center',
              bbox_to_anchor=(0.5, -0.12))
    save(fig, 'fig4_exp12_compare.png')


# ---------------------------------------------------------------- 图 5：检测 mIoU 对比
def fig5():
    raw = [miou(exp1[k], 'f1_raw') for k in keys]
    single = []
    for tgt in keys:
        s, rows = best_single(tgt)
        single.append(miou(rows))
    x = np.arange(len(keys))
    w = 0.3
    fig, ax = plt.subplots(figsize=(6.4, 3.7), dpi=180)
    series = [('原图 raw', raw, C['raw']),
              ('单源最优（实验二）', single, C['single'])]
    for k, (name, vals, col) in enumerate(series):
        bars = ax.bar(x + (k - 0.5) * w, vals, w, color=col, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f'{v:.2f}',
                    ha='center', fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[k] for k in keys])
    ax.set_ylim(0, 0.85)
    ax.set_ylabel('mIoU（bright/dim/dead，不含 bg）')
    ax.set_title('检测 mIoU：单源跨域去串扰 vs 原图', fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc='upper left')
    save(fig, 'fig5_detection_miou.png')


if __name__ == '__main__':
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    print('[done] ->', OUT)
