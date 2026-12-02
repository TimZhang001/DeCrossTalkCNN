# -*- coding: utf-8 -*-
"""去串扰 CNN —— 评估指标（relmae 家族）。

类一览
------
Metrics   relmae_free（主指标，允许自由全局增益 k）
          relmae_bf（band-free，去掉乘性行带后再算）
          corr（去直流皮尔逊相关）；辅助 ac / rowdrop

原先放在 dataset.py，按"数据 / 指标"职责拆出本模块；
train.Evaluator（打分）与 infer.Predictor（--score 打分）共用。
"""
import numpy as np

# --------------------------------------------------------------- 指标
class Metrics:
    """评估指标。

    relmae_free 允许一个自由全局增益 k：部署端拿不到真值均值，全局标定误差不应
    惩罚"空间模式修正"这一本职。relmae_bf 再去掉乘性行带。
    扩展点：加静态方法即可。
    """

    @staticmethod
    def ac(a):
        """去直流。"""
        return a - a.mean()

    @staticmethod
    def relmae_free(out, ref):
        """主指标（%）。全图、不裁边，每张图允许一个自由标量 k 吸收整体增益差。

            a = out - mean(out), bb = ref - mean(ref)
            k = (a·bb) / (a·a)
            relmae = 100 * mean(|k·a + mean(ref) - ref|) / mean(ref)
        """
        a = Metrics.ac(out.astype(np.float64))
        bb = Metrics.ac(ref.astype(np.float64))
        den = float((a * a).sum())
        k = float((a * bb).sum()) / den if den > 0 else 0.0
        return 100.0 * float(np.abs(k * a + ref.mean() - ref).mean()) / float(ref.mean())

    @staticmethod
    def rowdrop(a):
        """逐行减行中位数 —— 去掉乘性行带（band-free 口径的第一步）。"""
        a = np.asarray(a, np.float64)
        return a - np.median(a, axis=1, keepdims=True)

    @staticmethod
    def relmae_bf(out, ref):
        """band-free 指标（%）：两边各去行带后再算，**把原均值加回去**保证分母正常。"""
        ref = np.asarray(ref, np.float64)
        out = np.asarray(out, np.float64)
        return Metrics.relmae_free(Metrics.rowdrop(out) + (out.mean() - Metrics.rowdrop(out).mean()),
                                   Metrics.rowdrop(ref) + (ref.mean() - Metrics.rowdrop(ref).mean()))

    @staticmethod
    def corr(a, b):
        a = Metrics.ac(a.ravel().astype(np.float64))
        b = Metrics.ac(b.ravel().astype(np.float64))
        d = np.sqrt((a * a).sum() * (b * b).sum())
        return float((a * b).sum() / d) if d > 0 else 0.0

