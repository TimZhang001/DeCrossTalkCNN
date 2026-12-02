# -*- coding: utf-8 -*-
"""去串扰 CNN —— 训练（适配 OWAT-1 新数据集），面向对象结构。

类一览（扩展点见各类 docstring）
--------------------------------
TrainConfig   超参 dataclass；**默认值 = result/out/ablation_report.md 推荐的精度优先口径
              （base32 + l1）**，run_eval 直接 TrainConfig() 复用。
              加字段即自动获得同名 CLI 参数（--in-ch 之类横线命名自动生成）。
PRESETS       消融报告第 5 节三种推荐口径（precision / balanced / detect），
              --preset 一键切换，显式 CLI 超参优先于预设。
LOSS_REGISTRY 损失已拆到 model/loss.py（BaseLoss 及子类，注册制 l1/wl1/softiou）；
              本文件 from model.loss import LOSS_REGISTRY 使用，加新损失改 model/loss.py。
Trainer       patch 采样 + 训练循环；扩展点：make_net / sample_batch / augment。
Evaluator     整幅推理 + 打分。
Experiment    串联 数据集 -> 训练 -> 评估 -> 落盘 的完整实验。

两种模式
--------
`--mode eval`  逐块面板留一，训练 result/ckpt/cnn_W_<面板>.pt，报每折精度。
               **这是判断"新面板能到多少"的唯一依据。**
`--mode full`  不划折，用全部数据训练一个最终模型 result/ckpt/full_W.pt —— **部署用这个**。

用法
----
    python train.py --mode full  --device cuda:0
    python train.py --mode eval  --device cuda:0
    python train.py --mode full  --preset balanced --device cuda:0   # 精度兼顾检测
"""
import argparse
import dataclasses
import json
import os
import time
from dataclasses import asdict, dataclass
from model.loss import LOSS_REGISTRY
from model.metrics import Metrics
import numpy as np
import torch

import model.dataset as D
import model.model as M

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, 'Dataset', 'OWAT-1_20261201', 'R1')   # 数据集随仓库：Dataset/ 在仓库根目录


# --------------------------------------------------------------- 配置
@dataclass
class TrainConfig:
    """训练超参。默认值 = 消融最优口径（base32 + l1，见 PRESETS 与 result/out/ablation_report.md）。"""
    seed: int = 0
    size: int = 192                  # patch 边长
    batch: int = 8
    crops: int = 2                   # 每 epoch 每张图的 patch 数
    epochs: int = 200
    lr: float = 1e-3
    base: int = 32                   # 网络通道基数（消融 base32 最优：relmae 1.617/1.458，IOU 也最稳）
    loss: str = 'l1'                 # l1 / wl1 / softiou
    class_weights: str = None        # wl1 用：bg,dim,dead,bright
    coef_reg: float = 0.02
    softiou_tau: float = 0.03
    augment: bool = False
    convs: int = 1                   # 每级卷积次数
    kernel: int = 3                  # 卷积核大小
    pad: str = 'circular'            # circular / zeros

    def __post_init__(self):
        if self.loss not in LOSS_REGISTRY:
            raise ValueError(f'loss {self.loss!r} 不合法，可选 {list(LOSS_REGISTRY)}')
        if self.kernel not in (3, 5):
            raise ValueError('kernel 仅支持 3/5')
        if self.convs not in (1, 2):
            raise ValueError('convs 仅支持 1/2')
        if self.pad not in ('circular', 'zeros'):
            raise ValueError('pad 仅支持 circular/zeros')


# --------------------------------------------------------------- 预设（消融报告推荐口径）
# 出处：result/out/ablation_report.md 第 5 节。--preset 选其一打底，显式 CLI 超参覆盖预设；
# 不带 --preset 时用 TrainConfig 默认值（即 precision 口径）。数值为 29 折实测。
PRESETS = {
    'precision': dict(base=32, loss='l1'),       # 纯去串扰精度优先：relmae 1.617/1.458，IOU 也最稳
    'balanced':  dict(base=16, loss='wl1'),      # 精度与检测兼顾：1.640，dead IOU 0.913
    'detect':    dict(base=16, loss='softiou'),  # 检测 IOU 优先（暗点 0.299）：接受 relmae 2.183
}



# --------------------------------------------------------------- 训练器
class Trainer:
    """patch 采样训练器。

    扩展点：make_net（换网络）、sample_batch（换采样策略）、augment（换增强）。
    """

    def __init__(self, cfg, device, builder=None, log=''):
        self.cfg = cfg
        self.device = device
        self.builder = builder or D.InputBuilder()
        self.log = log
        self.loss_fn = LOSS_REGISTRY[cfg.loss]()

    def make_net(self, cin):
        """按配置构建网络。"""
        c = self.cfg
        return M.Net(cin, c.base, convs=c.convs, kernel=c.kernel, pad=c.pad).to(self.device)

    def fit(self, xs, ts, net=None):
        """xs: (n,C,H,W) 或 (n,H,W) 的 u；ts: (n,H,W) 真值。返回训练好的 net。"""
        cfg = self.cfg
        if xs.ndim == 3:
            xs = self.builder.make_batch(xs)
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        if net is None:
            net = self.make_net(xs.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
        n, s = len(xs), cfg.size
        steps = max(30, (n * cfg.crops) // cfg.batch)

        for ep in range(cfg.epochs):
            net.train()
            tot = 0.0
            for _ in range(steps):
                ub, tb = self.sample_batch(xs, ts, rng)
                u_t = torch.from_numpy(ub).to(self.device, non_blocking=True)
                t_t = torch.from_numpy(tb).to(self.device, non_blocking=True)
                uin = u_t[:, 0:1] / 10.0                    # 还原真实 u
                pred, aux = net.output(u_t, uin)
                loss = self.loss_fn(pred, t_t, aux, cfg)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += float(loss.detach())
            sched.step()
            if ep == 0 or (ep + 1) % 20 == 0:
                print(f'{self.log} ep{ep + 1}/{cfg.epochs} loss={tot / steps:.5f}', flush=True)
        return net

    def sample_batch(self, xs, ts, rng):
        """随机取 batch 个 (图, 起点) 裁 192×192 patch。

        随机裁 patch 把每张 512×400 整图变成海量 patch，同时保证梯度多样性。
        注意：xs/ts 已按**整图**均值归一化（to_uv），patch 只是空间窗口，
        值本身保持全局比值域——此处不要按 patch 再归一化，否则档位阈值
        会随 patch 内容漂移，破坏与检测标准的口径一致（历史教训见 SoftIoULoss）。
        """
        cfg = self.cfg
        n   = len(xs)
        h, w = xs.shape[2], xs.shape[3]
        ys  = rng.integers(0, h - cfg.size, cfg.batch)
        x0s = rng.integers(0, w - cfg.size, cfg.batch)
        ii  = rng.integers(0, n, cfg.batch)
        ub  = np.empty((cfg.batch, xs.shape[1], cfg.size, cfg.size), np.float32)
        tb  = np.empty((cfg.batch, 1, cfg.size, cfg.size), np.float32)
        for b in range(cfg.batch):
            i, y0, x0 = ii[b], ys[b], x0s[b]
            patch = xs[i, :, y0:y0 + cfg.size, x0:x0 + cfg.size].copy()
            tp = ts[i, y0:y0 + cfg.size, x0:x0 + cfg.size].copy()
            if cfg.augment:
                patch, tp = self.augment(patch, tp, rng)
            ub[b] = patch
            tb[b, 0] = tp
        return ub, tb

    def augment(self, patch, tp, rng):
        """随机水平/垂直翻转；X/Y 坐标通道（1/2 通道）同步取负号——
        坐标是绝对坐标，图像翻过去之后坐标必须跟着变，否则"位置→增益"映射被破坏。"""
        if rng.random() < 0.5:
            patch = np.flip(patch, axis=2).copy()
            tp    = np.flip(tp, axis=1).copy()
            patch[1] *= -1.0
        if rng.random() < 0.5:
            patch = np.flip(patch, axis=1).copy()
            tp    = np.flip(tp, axis=0).copy()
            patch[2] *= -1.0
        return patch, tp


# --------------------------------------------------------------- 评估器
class Evaluator:
    """整幅推理 + 打分（评估口径：绝对亮度用真值均值还原，仅评估时）。

    部署口径见 infer.Predictor（只用输入自身均值）。
    """

    def __init__(self, dataset, device, builder=None, samples=None):
        self.dataset = dataset
        self.samples = list(dataset.samples if samples is None else samples)
        self.device = device
        self.builder = builder or D.InputBuilder(dataset.H, dataset.W)

    @torch.no_grad()
    def predict(self, net, x):
        """x 可以是 (3,H,W) 或旧的 (H,W) u；返回 (预测图, aux)。"""
        if x.ndim == 2:
            x = self.builder.build(x)
        xt = torch.from_numpy(np.ascontiguousarray(x[None])).to(self.device)
        uin = xt[:, 0:1] / 10.0
        pred, aux = net.output(xt, uin)
        return pred[0, 0].cpu().numpy(), aux[0, 0].cpu().numpy()

    def evaluate(self, net, idx=None, save_dir=None):
        """对 dataset.samples[idx]（默认全部）打分，返回行列表。

        save_dir 给定时把去串扰结果（绝对亮度域，pred×mean(m)）写成
        `<panel>_decnn.tif` —— 供下游亮暗点检测（detect.py）做 IOU 评估。
        检测口径对整图增益不变（tier_map 按自身均值归一化），
        故这里用真值均值还原与部署用输入均值还原的检测结果严格一致。
        """
        rows = []
        idx = range(len(self.samples)) if idx is None else idx
        for i in idx:
            s = self.samples[i]
            m, w = self.dataset.load_pair(s)
            u, _ = self.dataset.to_uv(m, w)
            pred, aux = self.predict(net, self.builder.build(u))
            out = pred * m.mean()      # 用真值均值（仅评估时；部署见 infer.Predictor）
            if save_dir:
                D.ImageIO.imwrite(out, os.path.join(save_dir, f'{s.panel}_decnn.tif'))
            rows.append(dict(i=i, ch=s.ch, panel=s.panel, shot=s.shot,
                             relmae=Metrics.relmae_free(out, m),
                             relmae_bf=Metrics.relmae_bf(out, m),
                             identity=Metrics.relmae_free(w, m),
                             c_std=float(aux.std()), c_mean=float(aux.mean())))
        return rows


# --------------------------------------------------------------- 实验流程
class Experiment:
    """完整实验：数据集 -> 训练 -> 评估 -> 落盘。

    mode='full'  全部面板训练一个部署模型 result/ckpt/full_W.pt（部署用这个）
    mode='eval'  按面板留一交叉验证（判断"新面板能到多少"的唯一依据）
    """

    def __init__(self, cfg=None, root=ROOT, out_dir=None, tag=None,
                 channels=('W',), device=None, builder=None):
        self.cfg = cfg or TrainConfig()
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.channels = tuple(channels)
        self.ch_str = ''.join(self.channels)
        self.dataset = D.OWATDataset(root, self.channels)
        self.samples = self.dataset.filter(self.channels)
        if not self.samples:
            raise SystemExit('没有找到数据，检查 root')
        self.out_dir = out_dir or os.path.join(HERE, 'result', 'ckpt')
        os.makedirs(self.out_dir, exist_ok=True)   # run_eval 的 worker 直接构造 Experiment，需自建目录
        self.tag = tag
        # 坐标通道按数据集实际尺寸生成（OWAT-1 512×400 / OWAT-0 576×768）。
        self.builder = builder or D.InputBuilder(self.dataset.H, self.dataset.W)

    def train(self, samples, log=''):
        """在给定样本上训练，返回 net。"""
        us, ts = self.dataset.load_uv(samples)
        xs = self.builder.make_batch(us)
        return Trainer(self.cfg, self.device, self.builder, log=log).fit(xs, ts)

    def run_full(self):
        """全部数据训练 -> result/ckpt/<tag>.pt；再对全部样本评估。"""
        tag = self.tag or f'full_{self.ch_str}'
        t0 = time.time()
        net = self.train(self.samples, log=f'[full {self.ch_str}]')
        fn = os.path.join(self.out_dir, tag + '.pt')
        net.save(fn)
        print(f'[save] {fn}  n_train={len(self.samples)}  params={M.n_params(net)}  '
              f'{time.time() - t0:.0f}s', flush=True)
        return Evaluator(self.dataset, self.device, self.builder,
                         samples=self.samples).evaluate(net)

    def run_fold(self, panel, save_dir=None, save_ckpt=True):
        """留一面板的一折：训练 + 评估（run_eval.py 并行调度也走这里）。

        save_dir 给定时把留出面板的去串扰结果写成 `<panel>_decnn.tif`（供检测 IOU 评估）；
        save_ckpt=False 时不落盘中间折权重（消融大批量跑时省磁盘）。
        """
        tag = self.tag or f'cnn_{self.ch_str}'
        tr = te = None
        for p, tr_, te_ in D.PanelSplitter(self.samples).split():
            if p == panel:
                tr, te = tr_, te_
                break
        if tr is None:
            raise KeyError(f'fold {panel} 不存在')
        t0 = time.time()
        net = self.train([self.samples[i] for i in tr], log=f'[eval {self.ch_str} {panel}]')
        if save_ckpt:
            net.save(os.path.join(self.out_dir, f'{tag}_{panel}.pt'))
        rows = Evaluator(self.dataset, self.device, self.builder,
                         samples=self.samples).evaluate(net, te, save_dir)
        print(f'  fold {panel}  {time.time() - t0:.0f}s  '
              f'relmae={np.mean([x["relmae"] for x in rows]):.3f}%  '
              f'bf={np.mean([x["relmae_bf"] for x in rows]):.3f}%', flush=True)
        return rows

    def run_eval(self):
        """串行跑全部折。"""
        rows = []
        for panel, _, _ in D.PanelSplitter(self.samples).split():
            rows += self.run_fold(panel)
        return rows

    def run(self, mode):
        """按模式分发：full / eval。"""
        if mode == 'full':
            return self.run_full()
        return self.run_eval()


# --------------------------------------------------------------- CLI
FIELD_HELP = {
    'base': '网络通道基数（消融 8/16/32，32 最优）',
    'class_weights': 'wl1 用：bg,dim,dead,bright；默认 1,4,16,8',
    'loss': '损失：l1 / wl1 / softiou',
    'augment': '随机水平/垂直翻转（X/Y 坐标通道同步变号）',
    'convs': '每级卷积次数',
    'kernel': '卷积核大小',
    'pad': '填充方式：circular / zeros',
}


def build_argparser():
    """命令行参数 = 固定项 + TrainConfig 字段自动生成。

    超参缺省值为 None，None 的字段回落到 TrainConfig 默认值——
    超参只在 TrainConfig 一处维护，CLI 自动跟随。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='full', choices=['full', 'eval'],
                    help='full=全部数据训练部署模型；eval=留一面板交叉验证')
    ap.add_argument('--channels', default='W', choices=['W', 'R', 'G', 'B'])
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--device', default=None)
    ap.add_argument('--out', default=os.path.join(HERE, 'result', 'ckpt'))
    ap.add_argument('--tag', default=None)
    ap.add_argument('--preset', default=None, choices=sorted(PRESETS),
                    help='消融报告推荐口径 precision/balanced/detect；'
                         '显式超参优先于预设（默认 = precision）')
    for f in dataclasses.fields(TrainConfig):
        name = f.name.replace('_', '-')
        help_ = FIELD_HELP.get(f.name, '')
        if f.type is bool:
            # default=None：不传参时回落到 TrainConfig 默认值（否则 store_true 的
            # False 默认会恒定覆盖 dataclass 默认）；BooleanOptionalAction 提供 --no-x
            ap.add_argument(f'--{name}', action=argparse.BooleanOptionalAction,
                            default=None, help=help_)
        else:
            ap.add_argument(f'--{name}', type=f.type, default=None, help=help_)
    return ap


def main():
    a = build_argparser().parse_args()
    names = {f.name for f in dataclasses.fields(TrainConfig)}
    vals = {k: v for k, v in vars(a).items() if k in names and v is not None}
    if a.preset:
        vals = {**PRESETS[a.preset], **vals}     # 预设打底，显式 CLI 覆盖
    cfg = TrainConfig(**vals)
    device = torch.device(a.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    tag = a.tag or (f'full_{a.channels}' if a.mode == 'full' else f'cnn_{a.channels}')
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(HERE, 'result', 'out'), exist_ok=True)   # json 落盘目录（默认不含）

    print(f'[cfg] preset={a.preset or "default"}  base={cfg.base} loss={cfg.loss} '
          f'coef_reg={cfg.coef_reg}', flush=True)
    exp = Experiment(cfg=cfg, root=a.root, out_dir=a.out, tag=tag,
                     channels=(a.channels,), device=device)
    print(f'[data] {len(exp.samples)} 组  ({a.channels})  in=3ch [10u,X,Y]  '
          f'HxW={exp.dataset.H}x{exp.dataset.W}  device={device}', flush=True)

    rows = exp.run(a.mode)

    args = dict(cfg=asdict(cfg), mode=a.mode, channels=a.channels, preset=a.preset,
                root=a.root, device=str(device), out=a.out, tag=tag)
    with open(os.path.join(HERE, 'result', 'out', f'{tag}.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(rows=rows, args=args), fh, ensure_ascii=False, indent=1)
    if rows:
        print(f'\n== {tag} ==  n={len(rows)}  '
              f'relmae={np.mean([r["relmae"] for r in rows]):.3f}%  '
              f'bf={np.mean([r["relmae_bf"] for r in rows]):.3f}%  '
              f'identity={np.mean([r["identity"] for r in rows]):.3f}%')


if __name__ == '__main__':
    main()
