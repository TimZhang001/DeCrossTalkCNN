# -*- coding: utf-8 -*-
"""生成 OWAT-0 R/G/B 实验报告图表 -> doc/OWAT-0_20261130/figs/*.png

用法（仓库根目录）：
    python experiments/make_figs_owat0.py
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_report_owat0 as R  # noqa: E402

OUT = os.path.join(HERE, 'doc', 'OWAT-0_20261130', 'figs')
os.makedirs(OUT, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

C = dict(raw='#90A4AE', cnn='#1E88E5', ident='#B0BEC5',
         n1='#43A047', single='#FB8C00', dual='#8E24AA', vendor='#D81B60')


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('[fig]', name)


def main():
    data = R.load_all(need_exp3=False)
    keys, st = data['keys'], data['stats']['stats']
    exp1, cross, vendor = data['exp1'], data['cross'], data['vendor']
    labels = [R.LABEL[k] for k in keys]

    # ---------------------------------------------------------------- 图 1：实验一 relmae
    idt = [R.panel_mean(exp1[k], 'identity') for k in keys]
    cnn = [R.panel_mean(exp1[k], 'relmae') for k in keys]
    lo = [min(R.panel_values(exp1[k], 'relmae')) for k in keys]
    hi = [max(R.panel_values(exp1[k], 'relmae')) for k in keys]
    x = np.arange(len(keys))
    w = 0.34
    fig, ax = plt.subplots(figsize=(6.6, 3.8), dpi=180)
    b1 = ax.bar(x - w / 2, idt, w, color=C['ident'], label='identity（不处理）')
    b2 = ax.bar(x + w / 2, cnn, w, yerr=[np.array(cnn) - np.array(lo), np.array(hi) - np.array(cnn)],
                capsize=4, color=C['cnn'], label='DeCrossTalkCNN（N-1）',
                error_kw=dict(ecolor='#455A64', lw=1.0))
    for b, v in list(zip(b1, idt)) + list(zip(b2, cnn)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.06, f'{v:.2f}%', ha='center', fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('relmae_free (%)')
    ax.set_ylim(0, max(idt) * 1.18)
    ax.set_title('实验一：各通道留一面板（N-1），误差越低越好', fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc='upper center',
              bbox_to_anchor=(0.5, -0.14))
    save(fig, 'fig1_exp1_relmae.png')

    # ---------------------------------------------------------------- 图 1b：现有方案 vs CNN
    if vendor:
        ven = [R.panel_mean(R.vendor_rows(exp1[k], vendor), 'relmae')
               for k in keys]
        x = np.arange(len(keys))
        w = 0.26
        fig, ax = plt.subplots(figsize=(7.0, 3.8), dpi=180)
        series = [('identity', idt, C['ident'], None),
                  ('现有方案', ven, C['vendor'], None),
                  ('CNN N-1', cnn, C['cnn'],
                   [np.array(cnn) - np.array(lo), np.array(hi) - np.array(cnn)])]
        for k, (name, vals, col, err) in enumerate(series):
            bars = ax.bar(x + (k - 1) * w, vals, w, color=col, label=name,
                          yerr=err, capsize=4 if err is not None else 0,
                          error_kw=dict(ecolor='#455A64', lw=1.0))
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.06, f'{v:.2f}%',
                        ha='center', fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel('relmae_free (%)')
        ax.set_ylim(0, max(idt) * 1.18)
        ax.set_title('实验一：现有方案 vs CNN（N-1，误差越低越好）', fontsize=11)
        ax.legend(frameon=False, fontsize=8.5, ncol=3, loc='upper center',
                  bbox_to_anchor=(0.5, -0.14))
        save(fig, 'fig1_exp1_relmae_vendor.png')

    # ---------------------------------------------------------------- 图 2：实验一检测
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.6), dpi=180)
    x = np.arange(len(keys))
    w = 0.34
    for ax, (n, title) in zip(axes.flat[:3],
                              [('bright', '亮点 bright（≥1.6）'),
                               ('dim', '暗点 dim（0.4–0.8）'),
                               ('dead', '死点 dead（<0.4）')]):
        raw = [R.f1_panel(exp1[k], 'f1_raw', n)[0] for k in keys]
        cor = [R.f1_panel(exp1[k], 'f1_corrected', n)[0] for k in keys]
        cnt = [R.f1_panel(exp1[k], 'f1_corrected', n)[1] for k in keys]
        ax.bar(x - w / 2, [0 if np.isnan(v) else v for v in raw], w,
               color=C['raw'], label='原图（raw）')
        ax.bar(x + w / 2, [0 if np.isnan(v) else v for v in cor], w,
               color=C['cnn'], label='去串扰后')
        for i, (rv, cv) in enumerate(zip(raw, cor)):
            if cnt[i] == 0:
                ax.text(i, 0.04, '无该类真值', ha='center', fontsize=8, color='#616161')
            else:
                if not np.isnan(rv):
                    ax.text(i - w / 2, rv + 0.02, f'{rv:.2f}', ha='center', fontsize=8)
                if not np.isnan(cv):
                    ax.text(i + w / 2, cv + 0.02, f'{cv:.2f}', ha='center', fontsize=8,
                            color='#0D47A1')
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.1)
        ax.set_title(f'{title}  F1（n=存在该类面板数）', fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc='upper right')
    ax = axes[1, 1]
    raw = [R.miou_panel(exp1[k], 'f1_raw') for k in keys]
    cor = [R.miou_panel(exp1[k]) for k in keys]
    ax.bar(x - w / 2, raw, w, color=C['raw'], label='原图（raw）')
    ax.bar(x + w / 2, cor, w, color=C['cnn'], label='去串扰后')
    for i in range(len(keys)):
        ax.text(i - w / 2, raw[i] + 0.02, f'{raw[i]:.2f}', ha='center', fontsize=8)
        ax.text(i + w / 2, cor[i] + 0.02, f'{cor[i]:.2f}', ha='center', fontsize=8,
                color='#0D47A1')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 0.85)
    ax.set_title('mIoU（bright/dim/dead 平均，不含 bg）', fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    fig.suptitle('实验一（同分布 N-1）：亮/暗/死点检测，去串扰前后对比', fontsize=12)
    save(fig, 'fig2_exp1_detection.png')

    # ---------------------------------------------------------------- 图 2b：检测对比（含现有方案）
    if vendor:
        fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.8), dpi=180)
        x = np.arange(len(keys))
        w = 0.26
        for ax, (n, title) in zip(axes.flat[:3],
                                  [('bright', '亮点 bright（≥1.6）'),
                                   ('dim', '暗点 dim（0.4–0.8）'),
                                   ('dead', '死点 dead（<0.4）')]):
            raw = [R.f1_panel(exp1[k], 'f1_raw', n)[0] for k in keys]
            ven = [R.f1_panel(R.vendor_rows(exp1[k], vendor), 'f1_corrected', n)[0]
                   for k in keys]
            cor = [R.f1_panel(exp1[k], 'f1_corrected', n)[0] for k in keys]
            cnt = [R.f1_panel(exp1[k], 'f1_corrected', n)[1] for k in keys]
            for off, vals, col, name in [(-w, raw, C['raw'], '原图（raw）'),
                                         (0, ven, C['vendor'], '现有方案'),
                                         (w, cor, C['cnn'], 'CNN N-1')]:
                ax.bar(x + off, [0 if np.isnan(v) else v for v in vals], w,
                       color=col, label=name)
            for i, (rv, vv, cv) in enumerate(zip(raw, ven, cor)):
                if cnt[i] == 0:
                    ax.text(i, 0.04, '无该类真值', ha='center', fontsize=8, color='#616161')
                else:
                    for off, val in [(-w, rv), (0, vv), (w, cv)]:
                        if not np.isnan(val):
                            ax.text(i + off, val + 0.02, f'{val:.2f}', ha='center',
                                    fontsize=7.5)
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_ylim(0, 1.1)
            ax.set_title(f'{title}  F1（n=存在该类面板数）', fontsize=10)
            ax.legend(frameon=False, fontsize=7.5, loc='upper right')
        ax = axes[1, 1]
        raw = [R.miou_panel(exp1[k], 'f1_raw') for k in keys]
        ven = [R.miou_panel(R.vendor_rows(exp1[k], vendor)) for k in keys]
        cor = [R.miou_panel(exp1[k]) for k in keys]
        for off, vals, col, name in [(-w, raw, C['raw'], '原图（raw）'),
                                     (0, ven, C['vendor'], '现有方案'),
                                     (w, cor, C['cnn'], 'CNN N-1')]:
            ax.bar(x + off, vals, w, color=col, label=name)
            for i, val in enumerate(vals):
                ax.text(i + off, val + 0.02, f'{val:.2f}', ha='center', fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 0.9)
        ax.set_title('mIoU（bright/dim/dead 平均，不含 bg）', fontsize=10)
        ax.legend(frameon=False, fontsize=7.5, loc='upper left')
        fig.suptitle('实验一（同分布 N-1）：亮/暗/死点检测，现有方案 vs CNN', fontsize=12)
        save(fig, 'fig2_exp1_detection_vendor.png')

    # ---------------------------------------------------------------- 图 3：实验二矩阵
    M = np.full((len(keys), len(keys)), np.nan)
    for i, src in enumerate(keys):
        for j, tgt in enumerate(keys):
            if src != tgt:
                M[i, j] = R.panel_mean(cross[(src, tgt)], 'relmae')
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad('#ECEFF1')
    fig, ax = plt.subplots(figsize=(5.8, 4.6), dpi=180)
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap,
                   vmin=np.nanmin(M) - 0.15, vmax=np.nanmax(M))
    for i, src in enumerate(keys):
        for j, tgt in enumerate(keys):
            raw = R.panel_mean(exp1[tgt], 'identity')
            if src == tgt:
                v = R.panel_mean(exp1[tgt], 'relmae')
                ax.text(j, i, f'{v:.2f}\nN-1 (raw {raw:.2f})', ha='center', va='center',
                        fontsize=8.5, color='#546E7A')
            else:
                ax.text(j, i, f'{M[i, j]:.2f}\n(raw {raw:.2f})', ha='center', va='center',
                        fontsize=9.5)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(labels)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels(labels)
    ax.set_xlabel('测试通道')
    ax.set_ylabel('训练通道')
    ax.set_title('实验二：单源训练 → 跨通道测试（relmae_free 均值 %）', fontsize=11)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label('relmae_free (%)')
    save(fig, 'fig3_exp2_matrix.png')

    # ---------------------------------------------------------------- 图 4：三实验对比
    idt = [R.panel_mean(exp1[k], 'identity') for k in keys]
    n1 = [R.panel_mean(exp1[k], 'relmae') for k in keys]
    single = []
    for tgt in keys:
        s, _ = R.best_single(cross, keys, tgt)
        single.append(R.panel_mean(cross[(s, tgt)], 'relmae'))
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
    ax.set_xticklabels(labels)
    ax.set_ylabel('relmae_free (%)')
    ax.set_ylim(0, max(idt) * 1.18)
    ax.set_title('实验一/二对比：identity / 同分布 N-1 / 最佳单源', fontsize=11)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc='upper center',
              bbox_to_anchor=(0.5, -0.12))
    save(fig, 'fig4_exp12_compare.png')

    # ---------------------------------------------------------------- 图 5：检测 mIoU 对比
    raw = [R.miou_panel(exp1[k], 'f1_raw') for k in keys]
    single = []
    for tgt in keys:
        s, _ = R.best_single(cross, keys, tgt)
        single.append(R.miou_panel(cross[(s, tgt)]))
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
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel('mIoU（bright/dim/dead，不含 bg）')
    ax.set_title('检测 mIoU：单源跨通道去串扰 vs 原图', fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc='upper left')
    save(fig, 'fig5_detection_miou.png')

    # ---------------------------------------------------------------- 图 6：现有方案对比
    if vendor:
        idt = [R.panel_mean(exp1[k], 'identity') for k in keys]
        ven = [R.panel_mean(R.vendor_rows(exp1[k], vendor), 'relmae') for k in keys]
        cnn = [R.panel_mean(exp1[k], 'relmae') for k in keys]
        raw_m = [R.miou_panel(exp1[k], 'f1_raw') for k in keys]
        ven_m = [R.miou_panel(R.vendor_rows(exp1[k], vendor)) for k in keys]
        cnn_m = [R.miou_panel(exp1[k]) for k in keys]
        x = np.arange(len(keys))
        w = 0.26
        fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), dpi=180)
        ax = axes[0]
        series = [('identity', idt, C['ident']),
                  ('现有方案', ven, C['vendor']),
                  ('CNN N-1', cnn, C['cnn'])]
        for k, (name, vals, col) in enumerate(series):
            bars = ax.bar(x + (k - 1) * w, vals, w, color=col, label=name)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f'{v:.2f}',
                        ha='center', fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel('relmae_free (%)')
        ax.set_ylim(0, max(idt) * 1.18)
        ax.set_title('去串扰误差：现有方案 vs CNN N-1', fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc='upper center',
                  bbox_to_anchor=(0.5, -0.14))

        ax = axes[1]
        series = [('原图 raw', raw_m, C['raw']),
                  ('现有方案', ven_m, C['vendor']),
                  ('CNN N-1', cnn_m, C['cnn'])]
        for k, (name, vals, col) in enumerate(series):
            bars = ax.bar(x + (k - 1) * w, vals, w, color=col, label=name)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f'{v:.2f}',
                        ha='center', fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 0.9)
        ax.set_ylabel('mIoU（bright/dim/dead）')
        ax.set_title('检测 mIoU：现有方案 vs CNN N-1', fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc='upper left')
        fig.suptitle('与现有方案（Brt_W255_CrosstalkRemove）对比', fontsize=12)
        save(fig, 'fig6_vendor_compare.png')

    print('[done] ->', OUT)


if __name__ == '__main__':
    main()
