# -*- coding: utf-8 -*-
"""OWAT-0（R/G/B 子数据集、每面板多次拍摄）实验驱动。

参考 experiments/run_experiments.py 的三实验协议：
  exp1  各通道 N-1 留一面板交叉验证（同一面板的全部拍摄一起留出）
  exp2  单源训练（某通道全部面板）-> 另外两个通道测试
  exp3  双源联合训练 -> 第三个通道测试

产物（均在本目录下）：
  result/OWAT-0_20261130/ckpt/    每折与 full 权重
  result/OWAT-0_20261130/report/  dataset_stats.json / exp1_{R,G,B}.json /
                                  exp2_cross.json / exp3_dual.json

用法（仓库根目录）：
  python experiments/run_owat0.py --gpus 4
  python experiments/run_owat0.py --stage stats
  python experiments/run_owat0.py --stage exp1 --channels R --epochs 1   # 冒烟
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

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import detect as DET                 # noqa: E402
import model.dataset as D            # noqa: E402
import train as T                    # noqa: E402
from model.metrics import Metrics    # noqa: E402

DS_ROOT = os.path.join(HERE, 'Dataset', 'OWAT-0_20261130')
OUT_ROOT = os.path.join(HERE, 'result', 'OWAT-0_20261130')
CKPT_DIR = os.path.join(OUT_ROOT, 'ckpt')
REPORT_DIR = os.path.join(OUT_ROOT, 'report')
CHANNELS = ('R', 'G', 'B')
DEFECTS = ('bright', 'dim', 'dead')


# --------------------------------------------------------------- 公共
def _write(name, obj):
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, name), 'w', encoding='utf-8') as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
    print('[save]', os.path.join(REPORT_DIR, name), flush=True)


def _cfg(epochs=None):
    return T.TrainConfig(epochs=epochs) if epochs else T.TrainConfig()


def _exp(ch, tag, device, cfg=None):
    """构造单通道 Experiment（数据自动按 OWAT-0 布局发现）。"""
    return T.Experiment(cfg=cfg or T.TrainConfig(), root=DS_ROOT,
                        out_dir=CKPT_DIR, tag=tag, channels=(ch,), device=device)


def _panel_ids(samples):
    return sorted({s.panel for s in samples})


def _infer_rows(net, exp, samples, device):
    """逐拍摄部署式推理 + relmae / 检测 F1。

    与 OWAT-1 实验一致：输入只用 W255；绝对亮度按输入自身均值还原，
    不接触测试集 Merge（Merge 只用于打分/检测真值）。
    """
    det = DET.TierDetector()
    net.eval()
    rows = []
    for s in samples:
        m, w = exp.dataset.load_pair(s)
        u = w / float(w.mean()) - 1.0
        x = exp.builder.build(u)[None]
        xt = torch.from_numpy(np.ascontiguousarray(x)).to(device)
        uin = xt[:, 0:1] / 10.0
        with torch.no_grad():
            pred, c = net.output(xt, uin)
        out = pred[0, 0].cpu().numpy() * float(w.mean())
        per_c, _ = det.metrics(det.tier_map(out), det.tier_map(m))
        per_r, _ = det.metrics(det.tier_map(w), det.tier_map(m))
        rows.append(dict(
            ch=s.ch, panel=s.panel, shot=s.shot,
            relmae=Metrics.relmae_free(out, m),
            relmae_bf=Metrics.relmae_bf(out, m),
            identity=Metrics.relmae_free(w, m),
            c_mean=float(c.mean()), c_std=float(c.std()),
            f1_corrected={n: per_c[n]['f1'] for n in det.NAMES},
            f1_raw={n: per_r[n]['f1'] for n in det.NAMES},
            support={n: per_c[n]['support'] for n in det.NAMES},
        ))
    rows.sort(key=lambda r: (r['panel'], r['shot']))
    return rows


# --------------------------------------------------------------- 统计
def dataset_stats(keys):
    out = {}
    for ch in keys:
        ds = D.OWATDataset(DS_ROOT, channels=(ch,))
        samples = ds.filter((ch,))
        w_means, m_means, w_cv, gains = [], [], [], []
        for s in samples:
            m, w = ds.load_pair(s)
            wm, mm = float(w.mean()), float(m.mean())
            w_means.append(wm)
            m_means.append(mm)
            w_cv.append(float(w.std()) / wm)
            gains.append(wm / mm)
        out[ch] = dict(
            n_panels=len({s.panel for s in samples}),
            n_shots=len(samples),
            panels=_panel_ids(samples),
            mean_w=float(np.mean(w_means)),
            mean_m=float(np.mean(m_means)),
            contrast_w=float(np.mean(w_cv)),
            gain=float(np.mean(gains)),
        )
        print(f"[stats] {ch}: {out[ch]['n_panels']} 面板 / {out[ch]['n_shots']} 拍摄  "
              f"mean_w={out[ch]['mean_w']:.1f}  contrast={out[ch]['contrast_w']:.4f}  "
              f"gain={out[ch]['gain']:.4f}", flush=True)
    return out


# --------------------------------------------------------------- exp1
def _fold_worker(task):
    ch, panel, gpu, epochs = task
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(gpu)
        device = torch.device(f'cuda:{gpu}')
    else:
        device = torch.device('cpu')

    exp = _exp(ch, f'cnn_{ch}', device, cfg=_cfg(epochs))
    tr = te = None
    for p, tr_, te_ in D.PanelSplitter(exp.samples).split():
        if p == panel:
            tr, te = tr_, te_
            break
    if tr is None:
        raise KeyError(f'fold {panel} 不存在')

    net = exp.train([exp.samples[i] for i in tr],
                    log=f'[eval {ch} {panel}]')
    net.save(os.path.join(CKPT_DIR, f'cnn_{ch}_{panel}.pt'))
    rows = _infer_rows(net, exp, [exp.samples[i] for i in te], device)
    r = np.mean([x['relmae'] for x in rows])
    print(f'  fold {ch} {panel}  n={len(rows)}  relmae={r:.3f}%', flush=True)
    return rows


def run_exp1(keys, gpus, epochs):
    for ch in keys:
        exp0 = _exp(ch, f'cnn_{ch}', 'cpu')
        panels = [p for p, _, _ in D.PanelSplitter(exp0.samples).split()]
        tasks = [(ch, p, i % gpus, epochs) for i, p in enumerate(panels)]
        print(f'[exp1] {ch}: {len(panels)} 折 → {gpus} GPU', flush=True)
        t0 = time.time()
        with mp.get_context('spawn').Pool(gpus) as pool:
            chunks = pool.map(_fold_worker, tasks)
        rows = [r for sub in chunks for r in sub]
        rows.sort(key=lambda r: (r['panel'], r['shot']))
        _write(f'exp1_{ch}.json', dict(
            dataset=ch, n_panels=len(panels), n_shots=len(rows),
            panels=panels, rows=rows,
        ))
        r = [x['relmae'] for x in rows]
        bf = [x['relmae_bf'] for x in rows]
        print(f'[exp1] {ch} done {time.time()-t0:.0f}s  '
              f'relmae={np.mean(r):.3f}%  bf={np.mean(bf):.3f}%  '
              f'identity={np.mean([x["identity"] for x in rows]):.3f}%', flush=True)


# --------------------------------------------------------------- exp2
def run_exp2(keys, device, epochs):
    cfg = _cfg(epochs)
    pairs = []
    for src in keys:
        t0 = time.time()
        exp_src = _exp(src, f'full_{src}', device, cfg=cfg)
        net = exp_src.train(exp_src.samples, log=f'[full {src}]')
        net.save(os.path.join(CKPT_DIR, f'full_{src}.pt'))
        net.eval()
        print(f'[exp2] train {src} done {time.time()-t0:.0f}s '
              f'({len(exp_src.samples)} 张 / {len(_panel_ids(exp_src.samples))} 面板)',
              flush=True)
        for tgt in keys:
            if tgt == src:
                continue
            exp_t = _exp(tgt, f'report_{tgt}', device)
            rows = _infer_rows(net, exp_t, exp_t.samples, device)
            pairs.append(dict(train=src, test=tgt,
                              n_panels=len(_panel_ids(exp_t.samples)),
                              n_shots=len(rows), rows=rows))
            _write('exp2_cross.json', dict(pairs=pairs))
            r = [x['relmae'] for x in rows]
            print(f'[exp2]   {src}->{tgt}: relmae={np.mean(r):.3f}%  '
                  f'worst={max(r):.3f}%  c_mean={np.mean([x["c_mean"] for x in rows]):.3f}',
                  flush=True)
    return pairs


# --------------------------------------------------------------- exp3
def run_exp3(keys, device, epochs):
    cfg = _cfg(epochs)
    pairs = []
    for tgt in keys:
        srcs = [k for k in keys if k != tgt]
        t0 = time.time()
        exp_a = _exp(srcs[0], f'full_{srcs[0]}{srcs[1]}', device, cfg=cfg)
        exp_b = _exp(srcs[1], f'report_{srcs[1]}', device)
        combined = exp_a.samples + exp_b.samples
        net = exp_a.train(combined, log=f'[full {srcs[0]}+{srcs[1]}]')
        net.save(os.path.join(CKPT_DIR, f'full_{srcs[0]}{srcs[1]}.pt'))
        net.eval()
        print(f'[exp3] train {srcs[0]}+{srcs[1]} done {time.time()-t0:.0f}s '
              f'({len(combined)} 张)', flush=True)
        exp_t = _exp(tgt, f'report_{tgt}', device)
        rows = _infer_rows(net, exp_t, exp_t.samples, device)
        pairs.append(dict(train=srcs, test=tgt,
                          n_panels=len(_panel_ids(exp_t.samples)),
                          n_shots=len(rows), rows=rows))
        _write('exp3_dual.json', dict(pairs=pairs))
        r = [x['relmae'] for x in rows]
        print(f'[exp3]   {srcs[0]}+{srcs[1]}->{tgt}: relmae={np.mean(r):.3f}%  '
              f'worst={max(r):.3f}%  c_mean={np.mean([x["c_mean"] for x in rows]):.3f}',
              flush=True)
    return pairs


# --------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=int, default=torch.cuda.device_count())
    ap.add_argument('--stage', default='all',
                    choices=['all', 'stats', 'exp1', 'exp2', 'exp3'])
    ap.add_argument('--channels', default='R,G,B')
    ap.add_argument('--epochs', type=int, default=None,
                    help='覆盖 TrainConfig.epochs；默认用其默认值（仅调试/冒烟用）')
    a = ap.parse_args()

    keys = [k.strip() for k in a.channels.split(',') if k.strip()]
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    gpus = max(1, min(a.gpus or 1, torch.cuda.device_count() or 1))
    epochs = a.epochs or T.TrainConfig().epochs
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    meta = dict(stage=a.stage, gpus=gpus, datasets=keys,
                config=asdict(_cfg(epochs)), epochs=epochs,
                torch=torch.__version__,
                time=time.strftime('%Y-%m-%d %H:%M:%S'))
    print('[meta]', json.dumps(meta, ensure_ascii=False), flush=True)

    if a.stage in ('all', 'stats'):
        stats = dataset_stats(keys)
        _write('dataset_stats.json', dict(meta=meta, stats=stats, keys=keys))
    if a.stage in ('all', 'exp1'):
        run_exp1(keys, gpus, epochs)
    if a.stage in ('all', 'exp2'):
        if len(keys) < 2:
            print('[skip] exp2 需要至少两个通道', flush=True)
        else:
            run_exp2(keys, device, epochs)
    if a.stage in ('all', 'exp3'):
        if len(keys) < 3:
            print('[skip] exp3 需要三个通道', flush=True)
        else:
            run_exp3(keys, device, epochs)
    print('[done]', flush=True)


if __name__ == '__main__':
    main()
