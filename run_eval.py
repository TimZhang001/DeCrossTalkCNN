# -*- coding: utf-8 -*-
"""去串扰 CNN —— 并行留一面板交叉验证（用满多块 GPU）。

    python run_eval.py            # 自动用可见的所有 GPU，每个进程绑一块
    python run_eval.py --gpus 4   # 显式指定进程数

等价于 train.py --mode eval（Experiment.run_eval），但把 29 折摊到多块 GPU 上并行，
约 7 分钟跑完（epochs=100）。每折直接用 TrainConfig() 默认值（冻结超参），保证与单卡版严格一致。
结果写 result/out/cnn_W.json，并在 stdout 汇总 relmae / relmae_bf / identity。
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, 'Dataset', 'OWAT-1_20261201', 'R1')   # 数据集随仓库：Dataset/ 在仓库根目录

sys.path.insert(0, HERE)
import train as T              # noqa: E402


def _worker(panel, gpu):
    """训练"留出 panel"的一折，返回该折的评估行。

    spawn 模式要求 worker 在模块顶层；每折独立构建 Experiment（超参 = 冻结默认值）。
    """
    torch.cuda.set_device(gpu)
    dev = torch.device(f'cuda:{gpu}')
    exp = T.Experiment(cfg=T.TrainConfig(), root=ROOT, device=dev, tag='cnn_W')
    return exp.run_fold(panel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=int, default=torch.cuda.device_count())
    a = ap.parse_args()
    gpus = max(1, min(a.gpus, torch.cuda.device_count()))

    exp0 = T.Experiment(root=ROOT, tag='cnn_W')      # 仅用于发现数据
    panels = [p for p, _, _ in T.D.PanelSplitter(exp0.samples).split()]
    print(f'[eval] {len(panels)} 折  用 {gpus} 块 GPU', flush=True)
    t0 = time.time()

    tasks = [(p, i % gpus) for i, p in enumerate(panels)]
    with mp.get_context('spawn').Pool(gpus) as pool:
        results = pool.starmap(_worker, tasks)

    rows = [r for sub in results for r in sub]
    os.makedirs(os.path.join(HERE, 'result', 'out'), exist_ok=True)   # json 落盘目录（默认不含）
    with open(os.path.join(HERE, 'result', 'out', 'cnn_W.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(rows=rows, args=dict(mode='eval', gpus=gpus)), fh,
                  ensure_ascii=False, indent=1)
    print(f'\n== cnn_W (eval, leave-one-panel-out) ==  n={len(rows)}  '
          f'{time.time() - t0:.0f}s')
    print(f'relmae_free = {np.mean([r["relmae"] for r in rows]):.3f}%  '
          f'(worst {max(r["relmae"] for r in rows):.3f}%)')
    print(f'relmae_bf   = {np.mean([r["relmae_bf"] for r in rows]):.3f}%  '
          f'(worst {max(r["relmae_bf"] for r in rows):.3f}%)')
    print(f'identity    = {np.mean([r["identity"] for r in rows]):.3f}%')


if __name__ == '__main__':
    main()
