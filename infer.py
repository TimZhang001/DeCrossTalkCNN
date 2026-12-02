# -*- coding: utf-8 -*-
"""去串扰 CNN —— 推理（部署），面向对象结构。

输入只要 **全亮图 W255**（不需要 Merge）。

    python infer.py --ckpt result/ckpt/full_W.pt --in <目录或单文件> --out <输出目录>
    python infer.py --ckpt result/ckpt/full_W.pt --in <目录> --out <目录> --save-c --score

流程（Predictor）
----------------
1. 读图 -> float32，(512, 400)
2. u = w / mean(w) - 1                      # 只用输入自身的统计量
3. 拼 [10u, X, Y]  ->  整幅一次前向  ->  c(x,y)
4. out = w * c                              # 绝对亮度用输入自身均值

输出
----
<原名>_decnn.tif    去串扰结果，512×400 float32，与输入同量级
<原名>_c.tif        系数图（加 --save-c 才输出）

`--score` 会去找同目录的 `*__Brt_Merge.tif` 当参考，报 relmae_free / relmae_bf —— 只用于验收。
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import model.dataset as D          # noqa: E402
import model.model as M            # noqa: E402
from model.metrics import Metrics  # noqa: E402


class Predictor:
    """部署推理器：加载 ckpt，对 W255 全亮图整幅前向，输出去串扰结果。

    扩展点：换输入通道（builder）、批量流程（run）、单张处理（process_file）。
    """

    def __init__(self, ckpt=None, device=None, channel='W', builder=None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.ckpt = ckpt or self.auto_ckpt(channel)
        if not self.ckpt:
            raise SystemExit('找不到权重，请用 --ckpt 指定')
        self.builder = builder or D.InputBuilder()
        self.net = M.Net.load(self.ckpt, self.device)
        self.net.eval()
        print(f'[load] {self.ckpt}  device={self.device}  params={M.n_params(self.net)}',
              flush=True)

    # ---- 文件发现
    @staticmethod
    def auto_ckpt(ch='W'):
        """缺省按通道自动选 result/ckpt/full_*。"""
        for tag in (f'full_{ch}', 'full_W'):
            p = os.path.join(HERE, 'result', 'ckpt', tag + '.pt')
            if os.path.isfile(p):
                return p
        return None

    @staticmethod
    def list_inputs(path):
        """目录（递归）或单文件 -> W255 列表。"""
        if os.path.isfile(path):
            return [path]
        out = [p for p in sorted(glob.glob(os.path.join(path, '**', '*.tif'), recursive=True))
               if 'W255' in os.path.basename(p)
               and 'CrosstalkRemove' not in os.path.basename(p)]
        if not out:
            raise SystemExit(f'{path} 下没有找到含 "W255" 的 tif')
        return out

    @staticmethod
    def merge_sibling(p):
        """同目录的 Brt_Merge 参考图（打分用；部署环境里没有真值）。"""
        d = os.path.dirname(p)
        c = [q for q in glob.glob(os.path.join(d, '*.tif'))
             if 'Merge' in os.path.basename(q)]
        return c[0] if c else None

    # ---- 推理
    @torch.no_grad()
    def predict(self, u):
        """整幅推理（与训练共用同一预测式：走 net.output，不是 net.forward）。

        返回 (预测图 pred, 系数图 c)；pred = (1+u)·c，c = 1 + 0.5·tanh(head)。
        坐标通道按输入实际尺寸生成，兼容 OWAT-0 的 576×768 与 OWAT-1 的 512×400。
        """
        h, w = u.shape
        builder = self.builder
        if (builder.h, builder.w) != (h, w):
            builder = D.InputBuilder(h, w)
        x = np.empty((1, builder.n_channels, h, w), np.float32)
        x[0] = builder.build(u)
        xt = torch.from_numpy(x).to(self.device)
        uin = xt[:, 0:1] / 10.0
        pred, c = self.net.output(xt, uin)
        return pred[0, 0].cpu().numpy(), c[0, 0].cpu().numpy()

    # ---- 单张 / 批量
    def process_file(self, path, out_dir, save_c=False, ref=None):
        """单张：读 -> 归一化 -> 前向 -> 还原亮度 -> 落盘。

        绝对亮度用输入自身均值还原（部署拿不到真值均值；relmae_free 对全局
        缩放不变，这一步的增益误差不影响指标）。返回 (relmae_free, relmae_bf) 或 None。
        """
        w = D.ImageIO.imread(path)
        mu = float(w.mean())
        u = w / mu - 1.0
        pred, c = self.predict(u)
        out = pred * mu
        b = os.path.basename(path)[:-4]
        D.ImageIO.imwrite(out, os.path.join(out_dir, b + '_decnn.tif'))
        if save_c:
            D.ImageIO.imwrite(c, os.path.join(out_dir, b + '_c.tif'))
        score = None
        if ref:
            m = D.ImageIO.imread(ref)
            score = (Metrics.relmae_free(out, m), Metrics.relmae_bf(out, m))
        print(f'  {os.path.basename(path)}  c mean={c.mean():.4f} std={c.std():.4f} '
              f'range=[{c.min():.3f},{c.max():.3f}]', flush=True)
        return score

    def run(self, input_path, out_dir, save_c=False, score=False):
        """批量入口：目录（递归找 W255）或单文件。返回 scores 列表。"""
        files = self.list_inputs(input_path)
        os.makedirs(out_dir, exist_ok=True)
        scores = []
        for p in files:
            ref = self.merge_sibling(p) if score else None
            s = self.process_file(p, out_dir, save_c, ref)
            if s:
                scores.append(s)
        print(f'[done] {len(files)} 张 -> {out_dir}')
        return scores


def print_scores(scores):
    """汇总打分结果。"""
    if not scores:
        return
    r = [x[0] for x in scores]
    bf = [x[1] for x in scores]
    print(f'[score] relmae_free={np.mean(r):.3f}%  relmae_bf={np.mean(bf):.3f}%  '
          f'worst={max(r):.3f}%')
    print(f'[score] 明细 {json.dumps([[round(v, 3) for v in x] for x in scores])}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=None, help='权重路径；缺省按通道自动选 full_*')
    ap.add_argument('--in', dest='input', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--channel', default=None, help='只影响自动选权重与指标分组')
    ap.add_argument('--device', default=None)
    ap.add_argument('--save-c', action='store_true')
    ap.add_argument('--score', action='store_true')
    a = ap.parse_args()

    pred = Predictor(ckpt=a.ckpt, device=a.device, channel=a.channel or 'W')
    scores = pred.run(a.input, a.out, save_c=a.save_c, score=a.score)
    print_scores(scores)


if __name__ == '__main__':
    main()
