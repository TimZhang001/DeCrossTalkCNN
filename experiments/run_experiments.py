# -*- coding: utf-8 -*-
"""三数据集 DeCrossTalkCNN 实验驱动（N-1 交叉验证 + 跨数据集泛化）。

用法（在仓库根目录执行）:
    python experiments/run_experiments.py --stage stats          # 仅数据集统计
    python experiments/run_experiments.py --gpus 4 --stage exp1  # 三数据集留一面板
    python experiments/run_experiments.py --gpus 4 --stage exp2  # 跨数据集
    python experiments/run_experiments.py --gpus 4               # 全部

输出（result/report/，已被 .gitignore 的 result/* 排除）:
    dataset_stats.json   数据集亮度 / 对比度 / 增益统计
    exp1_<key>.json      每数据集 N-1 交叉验证的逐面板指标（含检测 F1）
    exp2_cross.json      跨数据集（单源训练→目标域测试）的逐面板指标 + 检测 F1
    exp3_dual.json       双数据集联合训练→第三数据集测试（实验三）

协议：TrainConfig() 默认超参（base32 + l1，100 epoch，batch 8，192×192，crops 2，
lr 1e-3 cosine，seed 0）。N-1 = 按面板留一（防 PSF 泄漏）。
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from dataclasses import asdict

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 仓库根目录
sys.path.insert(0, HERE)

import detect as DET                 # noqa: E402
import model.dataset as D            # noqa: E402
import train as T                    # noqa: E402
from model.metrics import Metrics    # noqa: E402

DS_ROOT = os.path.join(HERE, 'Dataset', 'OWAT-1_20261201')
DATASETS = {
    'R1': 'R1',
    'R2': 'R2',
    'D': 'R026602A12-JKP-1116-D',
}
OUT_DIR = os.path.join(HERE, 'result', 'report')


def root_of(key):
    return os.path.join(DS_ROOT, DATASETS[key])


# --------------------------------------------------------------- 数据集统计
def dataset_stats(keys):
    out = {}
    for key in keys:
        ds = D.OWATDataset(root_of(key))
        w_means, m_means, w_cv, gains = [], [], [], []
        for s in ds.samples:
            m, w = ds.load_pair(s)
            wm, mm = float(w.mean()), float(m.mean())
            w_means.append(wm)
            m_means.append(mm)
            w_cv.append(float(w.std()) / wm)
            gains.append(wm / mm)
        out[key] = dict(
            n=len(ds.samples), panels=[s.panel for s in ds.samples],
            mean_w=float(np.mean(w_means)), mean_m=float(np.mean(m_means)),
            contrast_w=float(np.mean(w_cv)), gain=float(np.mean(gains)),
        )
        print(f"[stats] {key}: n={out[key]['n']}  mean_w={out[key]['mean_w']:.1f}  "
              f"contrast={out[key]['contrast_w']:.4f}  gain={out[key]['gain']:.4f}", flush=True)
    return out


# --------------------------------------------------------------- exp1: N-1 交叉验证
def _fold_worker(root, panel, gpu, epochs):
    """留出 panel 的一折：训练 + 评估（含 bright/dim/dead 检测 F1）。

    与 Experiment.run_fold 等价（训练集/测试集划分相同），额外对留出面板做
    部署式推理并统计各档位 P/R/F1（corrected vs raw，真值 Merge）。
    """
    torch.cuda.set_device(gpu)
    device = torch.device(f'cuda:{gpu}')
    exp = T.Experiment(cfg=T.TrainConfig(epochs=epochs), root=root,
                       device=device, tag='report')
    tr = te = None
    for p, tr_, te_ in D.PanelSplitter(exp.samples).split():
        if p == panel:
            tr, te = tr_, te_
            break
    net = exp.train([exp.samples[i] for i in tr])
    net.eval()
    return [_infer_panel(net, exp, exp.samples[te[0]], device)]


def run_exp1(keys, gpus, epochs):
    res = {}
    for key in keys:
        exp0 = T.Experiment(root=root_of(key), tag='report')      # 仅用于发现数据
        panels = [p for p, _, _ in D.PanelSplitter(exp0.samples).split()]
        tasks = [(root_of(key), p, i % gpus, epochs) for i, p in enumerate(panels)]
        print(f'[exp1] {key}: {len(panels)} 折 → {gpus} GPU', flush=True)
        t0 = time.time()
        with mp.get_context('spawn').Pool(gpus) as pool:
            results = pool.starmap(_fold_worker, tasks)
        rows = [r for sub in results for r in sub]       # 每折返回 1 行（测试面板只有 1 块）
        res[key] = rows
        r = [x['relmae'] for x in rows]
        bf = [x['relmae_bf'] for x in rows]
        print(f'[exp1] {key} done {time.time()-t0:.0f}s  '
              f'relmae={np.mean(r):.3f}%  bf={np.mean(bf):.3f}%  '
              f'identity={np.mean([x["identity"] for x in rows]):.3f}%', flush=True)
        with open(os.path.join(OUT_DIR, f'exp1_{key}.json'), 'w', encoding='utf-8') as fh:
            json.dump(dict(dataset=key, root=root_of(key),
                           n=len(panels), rows=rows), fh, ensure_ascii=False, indent=1)
    return res


# --------------------------------------------------------------- exp2: 跨数据集
def _infer_panel(net, exp, s, device):
    """单面板部署式推理（仅用 W255）并打分 + 亮暗点检测 F1。"""
    det = DET.TierDetector()
    m, w = exp.dataset.load_pair(s)
    u = w / float(w.mean()) - 1.0
    x = exp.builder.build(u)[None]
    xt = torch.from_numpy(np.ascontiguousarray(x)).to(device)
    uin = xt[:, 0:1] / 10.0
    with torch.no_grad():
        pred, c = net.output(xt, uin)
    out = pred[0, 0].cpu().numpy() * float(w.mean())      # 部署口径：输入自身均值
    per_c, _ = det.metrics(det.tier_map(out), det.tier_map(m))
    per_r, _ = det.metrics(det.tier_map(w), det.tier_map(m))
    return dict(
        panel=s.panel,
        relmae=Metrics.relmae_free(out, m),
        relmae_bf=Metrics.relmae_bf(out, m),
        identity=Metrics.relmae_free(w, m),
        c_mean=float(c.mean()), c_std=float(c.std()),
        f1_corrected={n: per_c[n]['f1'] for n in det.NAMES},
        f1_raw={n: per_r[n]['f1'] for n in det.NAMES},
        support={n: per_c[n]['support'] for n in det.NAMES},
    )


def run_exp2(keys, device_idx=0, epochs=None):
    device = torch.device(f'cuda:{device_idx}')
    cfg = T.TrainConfig(epochs=epochs) if epochs else T.TrainConfig()
    pairs = []
    for src in keys:
        t0 = time.time()
        exp_src = T.Experiment(cfg=cfg, root=root_of(src),
                               device=device, tag='report')
        net = exp_src.train(exp_src.samples)                  # full 训练（全部面板）
        net.eval()
        print(f'[exp2] train {src} done {time.time()-t0:.0f}s '
              f'({len(exp_src.samples)} panels)', flush=True)
        for tgt in keys:
            if tgt == src:
                continue
            exp_t = T.Experiment(root=root_of(tgt), device=device, tag='report')
            rows = [_infer_panel(net, exp_t, s, device) for s in exp_t.samples]
            pairs.append(dict(train=src, test=tgt, n=len(rows), rows=rows))
            r = [x['relmae'] for x in rows]
            print(f'[exp2]   {src}->{tgt}: relmae={np.mean(r):.3f}%  '
                  f'worst={max(r):.3f}%  c_mean={np.mean([x["c_mean"] for x in rows]):.3f}',
                  flush=True)
    with open(os.path.join(OUT_DIR, 'exp2_cross.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(pairs=pairs), fh, ensure_ascii=False, indent=1)
    return pairs


# --------------------------------------------------------------- exp3: 双源联合训练
def run_exp3(keys, device_idx=0, epochs=None):
    """实验三：两个数据集联合训练，第三个数据集测试（与实验二单源训练对照）。

    联合样本 = 两个源数据集的全部 PanelSample；`Experiment.train(samples)` 的
    `load_uv` 按每个样本自身的 merge/w255 路径读图，因此可以跨数据集拼接训练集。
    """
    device = torch.device(f'cuda:{device_idx}')
    cfg = T.TrainConfig(epochs=epochs) if epochs else T.TrainConfig()
    pairs = []
    for tgt in keys:
        srcs = [k for k in keys if k != tgt]
        t0 = time.time()
        exp_a = T.Experiment(cfg=cfg, root=root_of(srcs[0]), device=device, tag='report')
        exp_b = T.Experiment(root=root_of(srcs[1]), device=device, tag='report')
        combined = exp_a.samples + exp_b.samples              # 跨数据集的联合训练集
        net = exp_a.train(combined)
        net.eval()
        print(f'[exp3] train {srcs[0]}+{srcs[1]} done {time.time()-t0:.0f}s '
              f'({len(combined)} panels)', flush=True)
        exp_t = T.Experiment(root=root_of(tgt), device=device, tag='report')
        rows = [_infer_panel(net, exp_t, s, device) for s in exp_t.samples]
        pairs.append(dict(train=srcs, test=tgt, n=len(rows), rows=rows))
        r = [x['relmae'] for x in rows]
        print(f'[exp3]   {srcs[0]}+{srcs[1]}->{tgt}: relmae={np.mean(r):.3f}%  '
              f'worst={max(r):.3f}%  c_mean={np.mean([x["c_mean"] for x in rows]):.3f}',
              flush=True)
    with open(os.path.join(OUT_DIR, 'exp3_dual.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(pairs=pairs), fh, ensure_ascii=False, indent=1)
    return pairs


# --------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=int, default=torch.cuda.device_count())
    ap.add_argument('--stage', default='all',
                    choices=['all', 'stats', 'exp1', 'exp2', 'exp3'])
    ap.add_argument('--datasets', default='R1,R2,D')
    ap.add_argument('--epochs', type=int, default=None,
                    help='覆盖 TrainConfig.epochs；默认用其默认值（仅调试/冒烟用）')
    a = ap.parse_args()
    keys = [k.strip() for k in a.datasets.split(',') if k.strip()]
    os.makedirs(OUT_DIR, exist_ok=True)
    gpus = max(1, min(a.gpus, torch.cuda.device_count()))
    epochs = a.epochs or T.TrainConfig().epochs

    meta = dict(stage=a.stage, gpus=gpus, datasets=keys,
                config=asdict(T.TrainConfig()), epochs=epochs,
                torch=torch.__version__, time=time.strftime('%Y-%m-%d %H:%M:%S'))
    print('[meta]', json.dumps(meta, ensure_ascii=False), flush=True)

    if a.stage in ('all', 'stats'):
        stats = dataset_stats(keys)
        with open(os.path.join(OUT_DIR, 'dataset_stats.json'), 'w', encoding='utf-8') as fh:
            json.dump(dict(meta=meta, stats=stats, keys=keys), fh, ensure_ascii=False, indent=1)
    if a.stage in ('all', 'exp1'):
        run_exp1(keys, gpus, epochs)
    if a.stage in ('all', 'exp2'):
        run_exp2(keys, device_idx=0, epochs=epochs)
    if a.stage in ('all', 'exp3'):
        run_exp3(keys, device_idx=0, epochs=epochs)
    print('[done]', flush=True)


if __name__ == '__main__':
    main()
