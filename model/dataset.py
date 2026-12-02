# -*- coding: utf-8 -*-
"""去串扰 CNN —— 数据层（适配 OWAT-1 新数据集），面向对象结构。

类一览（扩展点见各类 docstring）
--------------------------------
ImageIO        float32 tif 读写（保留浮点，不做量化）
PanelSample    一块面板的一组图（dataclass）：ch / panel / shot / dir / merge / w255
OWATDataset    扫描目录发现样本、读图、归一化 -> u（输入）/ t（真值）
InputBuilder   把单通道 u 拼成网络输入 [10u, X, Y]
PanelSplitter  按**面板**留一划分折（防 PSF 泄漏）

（评估指标 relmae_free / relmae_bf / corr 已拆到 metrics.py；
 损失体系已拆到 loss.py，二者由 train / infer 直接 import。）

数据约定
--------
每块面板一个目录，`BrtImage/` 下 7 张图：
    20261008_080303_Main_0_0_WBY4-1_cBrt_Org.tif   四帧，每帧点亮 1/4 LED（四个同余类）
    20261008_080303_Main_0_1_WBY4-2_cBrt_Org.tif
    20261008_080303_Main_0_2_WBY4-3_cBrt_Org.tif
    20261008_080303_Main_0_3_WBY4-4_cBrt_Org.tif
    20261008_080303_Main_0_0__Brt_Merge.tif         四帧按 2 px 相位交织出的"每颗 LED 单测"图 → 监督真值
    20261008_080303_Main_0_4_W255_cBrt_Org.tif      全亮图（含串扰）                        → 模型输入
    20261008_080303_Main_0_5_G0_cBrt_Org.tif        黑电平（不参与训练/部署）
"""
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image

# 默认图像尺寸（OWAT-1：H = 行数，W = 列数）。
# OWAT-0 为 768×576，OWATDataset 会从首个样本推断实际 H/W 并写入实例。
H, W = 512, 400

CHANNELS = ('W',)
OWAT0_CHANNELS = ('R', 'G', 'B')


def parse_owat0_name(name):
    """从 'R-1BY12-AOI22-0603' 解析 (ch, panel, shot)。

    panel 取前两位并带通道前缀（如 'R-06'），这样 R/G/B 同号面板在
    跨通道合并样本时不会互相混淆；shot 为后两位拍摄号。
    """
    parts = name.split('-')
    if not parts or parts[0] not in OWAT0_CHANNELS:
        return None
    if len(name) < 4 or not name[-4:].isdigit():
        return None
    ch = parts[0]
    return ch, f'{ch}-{int(name[-4:-2]):02d}', int(name[-2:])


# --------------------------------------------------------------- 读写
class ImageIO:
    """float32 tif 读写。扩展点：子类覆写以支持其它格式（16bit / png / hdf5）。"""

    @staticmethod
    def imread(path):
        """读单通道 tif -> float32 ndarray，形状 (H, W)。"""
        return np.asarray(Image.open(path).convert('F'), dtype=np.float32)

    @staticmethod
    def imwrite(a, path):
        """写 float32 tif（保留浮点，不做量化）。"""
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        Image.fromarray(np.asarray(a, np.float32), mode='F').save(path)


# --------------------------------------------------------------- 样本
@dataclass
class PanelSample:
    """一块面板的一次拍摄（每面板一个样本）。"""
    ch: str      # 通道（当前只有白场 'W'）
    panel: str   # 面板目录名（如 'R026608A07AL08'）
    shot: int    # 拍摄序号（当前每面板 1 次）
    dir: str     # BrtImage 目录
    merge: str   # __Brt_Merge.tif 路径（无串扰，监督真值）
    w255: str    # _W255_cBrt_Org.tif 路径（含串扰，模型/部署输入）


# --------------------------------------------------------------- 数据集
class OWATDataset:
    """扫描 root 下的面板目录，读图并归一化成 u（输入）/ t（真值）。

    扩展点：子类覆写 discover() 可适配新的目录/文件命名约定。
    """

    H, W = H, W

    def __init__(self, root, channels=CHANNELS):
        self.root = root
        self.channels = tuple(channels)
        self.samples = self.discover()
        # 尺寸由数据推断：OWAT-1 为 512×400，OWAT-0 为 576×768。
        # InputBuilder / Trainer / Evaluator 都从实例 H/W 取坐标与 patch 范围。
        if self.samples:
            m, _w = self.load_pair(self.samples[0])
            self.H, self.W = m.shape

    # ---- 发现
    def discover(self):
        """自动识别两种目录布局，返回 PanelSample 列表（Merge 与 W255 都齐全）。

        OWAT-1: <root>/<panel>/BrtImage/*__Brt_Merge.tif + *_W255_cBrt_Org.tif
        OWAT-0: <root>/<ch>/<name>/0/Brt_1BY4_Merge.tif + Brt_W255.tif
                也支持直接传 <root>/<ch> 作为 root。
        排除推理/检测产生的旁路文件（*_decnn.tif / *_c.tif / *_tier.tif）——
        它们同样含 "W255"/"Brt_Merge" 字样，误选会导致输入/真值错位。
        """
        out = self._discover_owat1()
        if out:
            return out
        return self._discover_owat0()

    def _discover_owat1(self):
        out = []
        if not os.path.isdir(self.root):
            return out
        for name in sorted(os.listdir(self.root)):
            d = os.path.join(self.root, name, 'BrtImage')
            if not os.path.isdir(d):
                continue
            files = [f for f in os.listdir(d)
                     if not any(k in f for k in ('_decnn', '_tier'))   # 检测/推理旁路文件
                     and not f.endswith('_c.tif')]                      # 系数图旁路文件
            merges = [f for f in files if 'Brt_Merge' in f]
            w255s = [f for f in files if 'W255' in f and 'CrosstalkRemove' not in f]
            if merges and w255s:
                out.append(PanelSample(ch='W', panel=name, shot=1, dir=d,
                                       merge=os.path.join(d, merges[0]),
                                       w255=os.path.join(d, w255s[0])))
        out.sort(key=lambda s: s.panel)
        return out

    def _discover_owat0(self):
        """OWAT-0：R/G/B 子目录，每块面板多次拍摄（同一 panel 预留整折）。"""
        out = []
        if not os.path.isdir(self.root):
            return out

        # 布局 1：root 是数据集根目录（root/R|G|B/<name>/0）
        for ch in OWAT0_CHANNELS:
            ch_dir = os.path.join(self.root, ch)
            if not os.path.isdir(ch_dir):
                continue
            for name in sorted(os.listdir(ch_dir)):
                s = self._owat0_sample(os.path.join(ch_dir, name, '0'), name)
                if s is not None:
                    out.append(s)

        # 布局 2：root 直接指向某个通道目录（root/<name>/0）
        if not out:
            for name in sorted(os.listdir(self.root)):
                s = self._owat0_sample(os.path.join(self.root, name, '0'), name)
                if s is not None:
                    out.append(s)

        out.sort(key=lambda s: (s.ch, s.panel, s.shot))
        return out

    @staticmethod
    def _owat0_sample(d, name):
        if not os.path.isdir(d):
            return None
        parsed = parse_owat0_name(name)
        if parsed is None:
            return None
        ch, panel, shot = parsed
        merge = os.path.join(d, 'Brt_1BY4_Merge.tif')
        w255 = os.path.join(d, 'Brt_W255.tif')
        if not (os.path.isfile(merge) and os.path.isfile(w255)):
            return None
        return PanelSample(ch=ch, panel=panel, shot=shot, dir=d,
                           merge=merge, w255=w255)

    def filter(self, channels=None):
        """按通道筛选样本（默认用构造时给的通道）。"""
        chs = tuple(channels or self.channels)
        return [s for s in self.samples if s.ch in chs]

    # ---- 读取 / 归一化
    def load_pair(self, s):
        """读出一组的 (merge, w255)，float32。"""
        return ImageIO.imread(s.merge), ImageIO.imread(s.w255)

    @staticmethod
    def to_uv(m, w):
        """监督目标 t 与网络输入 u。

            t = merge / mean(merge)          # 均值 1，保留绝对亮度结构
            u = w255  / mean(w255) - 1       # 纯交流，均值 0，量级 ±0.1

        必须"既减均值又除均值"：两幅图直流有差异，只减不除会让 L1 从第一轮就饱和。
        """
        return (w.astype(np.float32) / w.mean() - 1.0,
                m.astype(np.float32) / m.mean())

    def load_uv(self, samples=None):
        """整批读图 + 归一化 -> (us, ts)，各 (n,H,W)。"""
        samples = self.samples if samples is None else samples
        us = np.empty((len(samples), self.H, self.W), np.float32)
        ts = np.empty((len(samples), self.H, self.W), np.float32)
        for i, s in enumerate(samples):
            m, w = self.load_pair(s)
            us[i], ts[i] = self.to_uv(m, w)
        return us, ts


# --------------------------------------------------------------- 输入拼装
class InputBuilder:
    """把单通道 u 拼成网络输入 (3,H,W) = [10u, X, Y]。

    10u 与 X/Y 同量级（u 只有 ±0.1）；X/Y 是**整幅图绝对坐标**而不是 patch 内坐标 ——
    串扰增益与位置相关（面板边缘和中心不同），patch 坐标会让网络学到一个平均增益。

    扩展点：子类覆写 channels(u) 增删通道。
    （历史上曾有 uxybox/uxyrow/uxyhp/uxycol 等消融拼装，结论是位置坐标 + 当点值
    已经足够，均已删除；要加回类似通道，覆写本方法即可。）
    """

    n_channels = 3

    def __init__(self, h=H, w=W):
        self.h, self.w = h, w
        self.x, self.y = self.xy_channels()

    def xy_channels(self, h=None, w=None):
        """位置通道：整幅图的绝对归一化坐标，范围 [-1, 1]。"""
        h = self.h if h is None else h
        w = self.w if w is None else w
        x = np.linspace(-1, 1, w, dtype=np.float32)[None, :].repeat(h, 0)
        y = np.linspace(-1, 1, h, dtype=np.float32)[:, None].repeat(w, 1)
        return x, y

    def channels(self, u):
        """返回通道列表；子类在此扩展。"""
        u = np.asarray(u, np.float32)
        return [u * 10.0, self.x, self.y]

    def build(self, u):
        """单张 -> (C,H,W)。"""
        return np.stack(self.channels(u), 0).astype(np.float32)

    def make_batch(self, us):
        """整批 (n,H,W) u -> (n,C,H,W)。"""
        return np.stack([self.build(u) for u in us], 0).astype(np.float32)


# --------------------------------------------------------------- 划分
class PanelSplitter:
    """按**面板**留一划分。同一面板必须整块留出，避免 PSF 泄漏。

    扩展点：子类覆写 split() 换划分策略；
    返回 [(test_key, train_idx, test_idx), ...]，下标指向传入的 samples 列表。
    """

    def __init__(self, samples):
        self.samples = list(samples)

    def split(self):
        panels = sorted({s.panel for s in self.samples})
        return [(p,
                 [i for i, s in enumerate(self.samples) if s.panel != p],
                 [i for i, s in enumerate(self.samples) if s.panel == p])
                for p in panels]

