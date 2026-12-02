# -*- coding: utf-8 -*-
"""亮暗点检测 —— 去串扰结果的下游应用。

检测标准（像素值相对整幅图自身均值 r = I / mean(I)）：
    亮点 bright : r >= 1.6
    暗点 dim    : 0.4 <= r < 0.8
    死点 dead   : r < 0.4
    背景 bg     : 0.8 <= r < 1.6（正常像素，不报）

**适用域**：标准定义在**绝对亮度域**（均值为正的物理亮度图，如 W255 / Merge /
out = pred×mean(w)）。零均值的中间量（u = w/mean(w)−1）不能直接用倍数阈值
（0×1.6=0 无意义）；若要在交流域检测，用 `tier_map_ac()`——阈值仿射平移 −1
（1.6→0.6 等），与绝对域结果严格一致。`tier_map()` 对均值 ≤0 的输入直接报错。

该标准与 train.py 的损失分档（wl1 / softiou）**共用同一套阈值常量**——
训练目标和下游检测口径一致。

用途
----
1. 对去串扰结果做亮/暗/死点标注与计数（像素级）；
2. --raw 对比去串扰前的 W255 原图：串扰会把暗点抬高、亮点压低，
   直接用原图检测会漏检死点/亮点，这里量化这个差距；
3. --score 用同目录 Brt_Merge 作真值，按档位报 precision/recall/F1，
   把"去串扰质量"翻译成"检测质量"。

用法
----
    # 检测已有的去串扰结果（infer.py 的输出目录，找 *_decnn.tif）
    python detect.py --in out_demo

    # 从 W255 现场去串扰 + 检测
    python detect.py --in <.../xxx_W255_cBrt_Org.tif> --ckpt result/ckpt/full_W.pt

    # 全套：现场去串扰 + 与原图对比 + 真值评分 + 导出档位图
    python detect.py --in <目录> --ckpt result/ckpt/full_W.pt --raw --score --save-tier
"""
import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import model.dataset as D          # noqa: E402

# --------------------------------------------------------------- 检测标准（唯一定义处）
TIER_BRIGHT = 1.6            # 亮点：r >= 1.6
TIER_DIM = (0.4, 0.8)        # 暗点：0.4 <= r < 0.8
TIER_DEAD = TIER_DIM[0]      # 死点：r < 0.4（与暗点下界同一条线）


def mask_iou(pred_mask, true_mask):
    """像素级检测 IoU（Jaccard）= |交集| / |并集|。

    两者皆空 → 1.0（都正确判为"无该缺陷"）；仅一侧为空 → 0.0。
    """
    pred = np.asarray(pred_mask, bool)
    true = np.asarray(true_mask, bool)
    inter = int((pred & true).sum())
    union = int((pred | true).sum())
    return inter / union if union else 1.0


class TierDetector:
    """像素级亮/暗/死点检测器（标准见模块 docstring）。

    扩展点：阈值可经构造参数调整；当前为像素级口径，
    若需聚合成"LED 站点"级检测，在 tier_map 之后加连通域/站点分组即可。
    """

    BG, BRIGHT, DIM, DEAD = 0, 1, 2, 3
    NAMES = ('bg', 'bright', 'dim', 'dead')

    def __init__(self, bright=TIER_BRIGHT, dim=TIER_DIM, dead=TIER_DEAD):
        self.bright, self.dim_lo, self.dim_hi, self.dead = bright, dim[0], dim[1], dead

    def _bin(self, r):
        """对相对亮度 r（均值 1 口径）做档位判决。"""
        m = np.full(r.shape, self.BG, np.int8)
        m[r >= self.bright] = self.BRIGHT
        m[(r >= self.dim_lo) & (r < self.dim_hi)] = self.DIM
        m[r < self.dead] = self.DEAD
        return m

    def tier_map(self, img):
        """亮度图 -> 档位标注图（int8，取值 0..3 = bg/bright/dim/dead）。

        检测标准是"相对整幅图均值的倍数"，**适用域是绝对亮度图**：
        均值必须是正的物理亮度（本数据 mean(W255) ≈ 3 万量级）。
        流水线中检测的输入永远在这个域（W255 / Merge / out = pred×mean(w)）。
        零均值图（如去直流后的 u）请用 tier_map_ac()，或先乘回均值。
        """
        img = np.asarray(img, np.float64)
        mu = float(img.mean())
        if not np.isfinite(mu) or mu <= 0:
            raise ValueError(
                f'检测标准定义在绝对亮度域：输入图均值必须为正，实际 {mu:.3g}。'
                '零均值/均值≤0 的图（如去直流后的 u）请用 tier_map_ac()，'
                '或先还原绝对亮度（乘回均值）。倍数阈值对 0 均值无意义（0×1.6=0）。')
        return self._bin(img / mu)

    def tier_map_ac(self, u):
        """零均值（交流）域 u = I/mean(I) − 1 的等效检测。

        关系式 r = 1 + u，倍数阈值要**仿射平移 −1**（1.6→0.6、0.8→−0.2、0.4→−0.6），
        而不是用 0×1.6=0。结果与对还原后的绝对亮度图 tier_map() 严格一致。
        """
        u = np.asarray(u, np.float64)
        return self._bin(1.0 + u)

    def counts(self, img):
        """各档位像素计数。"""
        m = self.tier_map(img)
        return {n: int((m == i).sum()) for i, n in enumerate(self.NAMES)}

    def class_mask(self, tier_img, which):
        """从档位标注图取某类缺陷的二值 mask。

        which: 'bright'（r>=1.6）/ 'dim'（0.4<=r<0.8）/ 'dead'（r<0.4）/
               'dark'（dim ∪ dead，即 r<0.8）。
        """
        tm = np.asarray(tier_img)
        if which == 'bright':
            return tm == self.BRIGHT
        if which == 'dim':
            return tm == self.DIM
        if which == 'dead':
            return tm == self.DEAD
        if which == 'dark':
            return (tm == self.DIM) | (tm == self.DEAD)
        raise ValueError(f'which 仅支持 bright/dim/dead/dark，实际 {which!r}')

    def metrics(self, pred_map, true_map):
        """按档位的 precision/recall/F1 + 混淆矩阵（行=真值档, 列=预测档）。"""
        k = len(self.NAMES)
        cm = np.zeros((k, k), np.int64)
        for a in range(k):
            for b in range(k):
                cm[a, b] = int(((true_map == a) & (pred_map == b)).sum())
        per = {}
        for i, n in enumerate(self.NAMES):
            tp, col, row = cm[i, i], cm[:, i].sum(), cm[i, :].sum()
            p = tp / col if col else 0.0
            r = tp / row if row else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) else 0.0
            per[n] = dict(precision=p, recall=r, f1=f1, support=int(row))
        return per, cm


# --------------------------------------------------------------- 文件发现
def list_decnn(path):
    """目录（递归）或单文件 -> *_decnn.tif 列表（infer.py 的输出）。"""
    if os.path.isfile(path):
        return [path]
    out = [p for p in sorted(glob.glob(os.path.join(path, '**', '*.tif'), recursive=True))
           if '_decnn' in os.path.basename(p)]
    if not out:
        raise SystemExit(f'{path} 下没有找到含 "_decnn" 的 tif；'
                         f'或改用 --ckpt 从 W255 现场去串扰')
    return out


def raw_sibling(decnn_path):
    """对应的 W255 原图（同目录、去掉 _decnn 后缀），不存在返回 None。"""
    b = os.path.basename(decnn_path)[:-4]
    if not b.endswith('_decnn'):
        return None
    cand = os.path.join(os.path.dirname(decnn_path), b[:-len('_decnn')] + '.tif')
    return cand if os.path.isfile(cand) else None


def _merge_sibling(p):
    """p 同目录下的 Brt_Merge 真值图，没有则 None。"""
    d = os.path.dirname(p)
    c = [q for q in glob.glob(os.path.join(d, '*.tif'))
         if 'Brt_Merge' in os.path.basename(q)]
    return c[0] if c else None


# --------------------------------------------------------------- 汇总打印
def _fmt_metrics(per):
    return '  '.join(f"{n}: P={per[n]['precision']:.3f} R={per[n]['recall']:.3f} "
                     f"F1={per[n]['f1']:.3f}" for n in TierDetector.NAMES if per[n]['support'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='input', required=True,
                    help='W255 或 *_decnn.tif（单文件/目录）')
    ap.add_argument('--ckpt', default=None,
                    help='给定则先去串扰（--in 为 W255）；缺省时 --in 应为 *_decnn.tif')
    ap.add_argument('--device', default=None)
    ap.add_argument('--raw', action='store_true', help='同时检测去串扰前的 W255 并对比')
    ap.add_argument('--score', action='store_true', help='用同目录 Brt_Merge 作真值报 P/R/F1')
    ap.add_argument('--save-tier', action='store_true', help='导出档位标注图 <原名>_tier.tif')
    a = ap.parse_args()

    det = TierDetector()

    # 组装 (name, w255_path 或 None, corrected) 列表
    pairs = []
    if a.ckpt:
        from infer import Predictor          # 延迟导入：只在需要去串扰时才拉模型
        pr = Predictor(ckpt=a.ckpt, device=a.device)
        for p in pr.list_inputs(a.input):
            w = D.ImageIO.imread(p)
            mu = float(w.mean())
            pred, _c = pr.predict(w / mu - 1.0)
            pairs.append((os.path.basename(p)[:-4], p, pred * mu))
    else:
        for p in list_decnn(a.input):
            pairs.append((os.path.basename(p)[:-4], raw_sibling(p),
                          D.ImageIO.imread(p)))

    agg = {mode: {n: [] for n in det.NAMES} for mode in ('raw', 'corrected')}
    for name, w255_path, corr in pairs:
        raw = D.ImageIO.imread(w255_path) if (a.raw and w255_path) else None
        truth = None
        if a.score:
            tp = _merge_sibling(w255_path) if w255_path else None
            if tp:
                truth = D.ImageIO.imread(tp)
            else:
                print(f'  [warn] {name}: 找不到 Brt_Merge 真值，跳过评分')
        if truth is None:
            a.score = False

        print(f'  {name}  ' + '  '.join(f'{n}={v}' for n, v in det.counts(corr).items()))
        if raw is not None:
            print('    raw    ' + '  '.join(f'{n}={v}' for n, v in det.counts(raw).items()))
        if truth is not None:
            per_c, _cm = det.metrics(det.tier_map(corr), det.tier_map(truth))
            print('    vs 真值 corrected  ' + _fmt_metrics(per_c))
            for n in det.NAMES:
                if per_c[n]['support']:            # 该档位在真值中存在才计入汇总
                    agg['corrected'][n].append(per_c[n]['f1'])
            if raw is not None:
                per_r, _ = det.metrics(det.tier_map(raw), det.tier_map(truth))
                print('    vs 真值 raw       ' + _fmt_metrics(per_r))
                for n in det.NAMES:
                    if per_r[n]['support']:
                        agg['raw'][n].append(per_r[n]['f1'])
        if a.save_tier:
            D.ImageIO.imwrite(det.tier_map(corr).astype(np.float32),
                              os.path.join(os.path.dirname(os.path.abspath(a.input)),
                                           name + '_tier.tif'))

    # 汇总
    used = {m: any(agg[m][n]) for m in agg}
    if any(used.values()):
        print('\n== 检测 F1 汇总（对真值 Merge，跨文件平均）==')
        for mode in ('corrected', 'raw'):
            if not used[mode]:
                continue
            cells = []
            for n in det.NAMES:
                v = agg[mode][n]
                cells.append(f'{n}={np.mean(v):.3f}' if v else f'{n}=--')
            print(f'  {mode:9s}: ' + '  '.join(cells))


if __name__ == '__main__':
    main()
