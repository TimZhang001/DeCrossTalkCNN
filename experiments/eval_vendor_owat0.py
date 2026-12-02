# -*- coding: utf-8 -*-
"""评估 OWAT-0 现有方案 Brt_W255_CrosstalkRemove.tif 的指标。

现有方案是厂商直接给出的去串扰图；本脚本按与 CNN 完全相同的口径计算：
  relmae_free / relmae_bf / identity（W255 对 Merge）
  以及 bright/dim/dead 检测 F1 / mIoU（以 Merge 为真值）

用法（仓库根目录）：
    python experiments/eval_vendor_owat0.py
输出：
    result/OWAT-0_20261130/report/vendor_baseline.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import detect as DET                 # noqa: E402
import model.dataset as D            # noqa: E402
from model.metrics import Metrics    # noqa: E402

DS_ROOT = os.path.join(HERE, 'Dataset', 'OWAT-0_20261130')
OUT = os.path.join(HERE, 'result', 'OWAT-0_20261130', 'report',
                   'vendor_baseline.json')


def main():
    ds = D.OWATDataset(DS_ROOT)
    det = DET.TierDetector()
    rows = []
    missing = 0
    for s in ds.samples:
        p = os.path.join(s.dir, 'Brt_W255_CrosstalkRemove.tif')
        if not os.path.isfile(p):
            missing += 1
            continue
        m = D.ImageIO.imread(s.merge)
        w = D.ImageIO.imread(s.w255)
        c = D.ImageIO.imread(p)
        per_c, _ = det.metrics(det.tier_map(c), det.tier_map(m))
        per_r, _ = det.metrics(det.tier_map(w), det.tier_map(m))
        rows.append(dict(
            ch=s.ch, panel=s.panel, shot=s.shot,
            relmae=Metrics.relmae_free(c, m),
            relmae_bf=Metrics.relmae_bf(c, m),
            identity=Metrics.relmae_free(w, m),
            f1_corrected={n: per_c[n]['f1'] for n in det.NAMES},
            f1_raw={n: per_r[n]['f1'] for n in det.NAMES},
            support={n: per_c[n]['support'] for n in det.NAMES},
        ))

    rows.sort(key=lambda r: (r['ch'], r['panel'], r['shot']))
    out = dict(
        meta=dict(source='Brt_W255_CrosstalkRemove.tif', n=len(rows),
                  missing=missing),
        rows=rows,
    )
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    for ch in sorted({r['ch'] for r in rows}):
        r = [x['relmae'] for x in rows if x['ch'] == ch]
        print(f'[vendor] {ch}: n={len(r)}  relmae={np.mean(r):.3f}%', flush=True)
    print('[saved]', OUT, f'(missing={missing})', flush=True)


if __name__ == '__main__':
    main()
