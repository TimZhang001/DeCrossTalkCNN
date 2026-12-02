# -*- coding: utf-8 -*-
"""去串扰 CNN —— 损失体系（注册制，便于扩充）。

类一览（扩展点见各类 docstring）
--------------------------------
BaseLoss          抽象基类：__call__ 统一叠加系数正则，数据项由子类实现 _data_loss
L1Loss            默认数据项 mean|pred − t|（鲁棒、与 relmae 同构）
WeightedL1Loss    按亮度分档加权 L1（bg,dim,dead,bright → 1,4,16,8）
SoftIoULoss       L1 + 0.5·soft-IoU（bright/dim/dead 档位区域一致性）
LOSS_REGISTRY     {'l1': L1Loss, 'wl1': WeightedL1Loss, 'softiou': SoftIoULoss}

分档阈值从根目录 detect.py import（TIER_* 常量）——训练损失与下游亮暗点检测共用同一套口径。
train.py 通过 `from model.loss import LOSS_REGISTRY` 使用；
加新损失 = 实现 _data_loss + 在 LOSS_REGISTRY 注册一行（CLI --loss 自动出现新选项）。
"""
import torch

from detect import TIER_BRIGHT, TIER_DIM, TIER_DEAD   # 亮暗点检测标准（与 detect.py 共用口径）

# --------------------------------------------------------------- 损失（注册制，便于扩充）
class BaseLoss:
    """损失基类（抽象）：__call__ 统一叠加系数正则，数据项由子类实现 _data_loss。

    coef_reg·mean|aux| 惩罚系数偏离 1 的总量——"没有证据就不要乱校正"，
    网络必须靠真正降低数据项才能把 c 推离 1。
    """

    def __call__(self, pred, t, aux, cfg):
        return self._data_loss(pred, t, cfg) + float(cfg.coef_reg) * aux.abs().mean()

    def _data_loss(self, pred, t, cfg):
        raise NotImplementedError('损失子类必须实现 _data_loss(pred, t, cfg)')


class L1Loss(BaseLoss):
    """默认：普通 L1。对离群像素（坏点、突变）比 L2 鲁棒，且与验收指标
    relmae（相对 MAE）同构——训练目标和验收口径一致。"""

    def _data_loss(self, pred, t, cfg):
        return (pred - t).abs().mean()


class WeightedL1Loss(BaseLoss):
    """按亮度分档加权 L1：bg / dim / dead / bright。更在意暗点/死点检测精度时用。

    分档阈值即亮暗点检测标准（detect.py）：dead <0.4 / dim 0.4~0.8 / bright >=1.6，
    权重按"档位重要性"分配——dead 稀有但被串扰污染最重，给最大权重。
    """

    DEFAULT_WEIGHTS = (1.0, 4.0, 16.0, 8.0)   # bg, dim, dead, bright

    def _data_loss(self, pred, t, cfg):
        vals = self.DEFAULT_WEIGHTS
        if cfg.class_weights:
            vals = tuple(float(x) for x in str(cfg.class_weights).split(','))
            if len(vals) != 4:
                raise ValueError('class_weights 需要 bg,dim,dead,bright 四个数')
        w_bg, w_dim, w_dead, w_bright = vals
        w = torch.full_like(t, w_bg)
        w = torch.where(t < TIER_DEAD, torch.full_like(w, w_dead), w)
        w = torch.where((t >= TIER_DIM[0]) & (t < TIER_DIM[1]), torch.full_like(w, w_dim), w)
        w = torch.where(t >= TIER_BRIGHT, torch.full_like(w, w_bright), w)
        return (w * (pred - t).abs()).sum() / w.sum().clamp_min(1.0)


class SoftIoULoss(L1Loss):
    """L1 + 0.5·soft-IoU：对 bright/dim/dead 三档做软分割一致性，
    借鉴分割任务思想保证"档位区域"不出错——与下游亮暗点检测（detect.py）同口径。

    软隶属用 sigmoid(τ=softiou_tau) 软化硬阈值，真值侧仍是硬 mask。
    阈值直接施加在 pred 与 t 上——两者都在"相对整图均值"的比值域
    （pred=(1+u)·c，u 是整图零均值量）。**不要按 patch 均值再归一化**
    （早期实现的做法，已修正）：那会把整图比值域压回 patch 域，预测侧有效阈值
    随 patch 内容漂移，与真值侧（整图口径 = 检测标准）错位——完美预测的
    均匀亮 patch 也会被 IoU 项罚 ~0.5（实测）。
    """

    def _data_loss(self, pred, t, cfg):
        l1 = super()._data_loss(pred, t, cfg)
        tau = float(cfg.softiou_tau)
        p_b = torch.sigmoid((pred - TIER_BRIGHT) / tau)
        p_di = torch.sigmoid((pred - TIER_DIM[0]) / tau) * torch.sigmoid((TIER_DIM[1] - pred) / tau)
        p_de = torch.sigmoid((TIER_DEAD - pred) / tau)
        y_b = (t >= TIER_BRIGHT).float()
        y_di = ((t >= TIER_DIM[0]) & (t < TIER_DIM[1])).float()
        y_de = (t < TIER_DEAD).float()
        ious, masks = [], []
        for p, y in ((p_b, y_b), (p_di, y_di), (p_de, y_de)):
            inter = (p * y).sum(dim=(1, 2, 3))
            union = (p + y - p * y).sum(dim=(1, 2, 3))
            ious.append(inter / union.clamp_min(1e-6))
            masks.append((y.sum(dim=(1, 2, 3)) > 0).float())
        iou = torch.stack(ious, 1)
        mask = torch.stack(masks, 1)
        soft = 1.0 - (iou * mask).sum() / mask.sum().clamp_min(1.0)
        return l1 + 0.5 * soft


LOSS_REGISTRY = {'l1': L1Loss, 'wl1': WeightedL1Loss, 'softiou': SoftIoULoss}
