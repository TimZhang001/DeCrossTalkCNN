# -*- coding: utf-8 -*-
"""绘制 DeCrossTalkCNN (model.py / Net) 网络结构图 -> doc/net_structure.png

用法: python doc/draw_net.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ---------------------------------------------------------------- 画布
X0, X1 = -2.7, 15.0
Y0, Y1 = -1.0, 7.6
SCALE = 0.95
fig, ax = plt.subplots(figsize=((X1 - X0) * SCALE, (Y1 - Y0) * SCALE), dpi=180)
ax.set_xlim(X0, X1)
ax.set_ylim(Y0, Y1)
ax.set_aspect('equal')
ax.axis('off')

# ---------------------------------------------------------------- 配色
C = {
    'io':   ('#ECEFF1', '#546E7A'),
    'enc':  ('#90CAF9', '#1565C0'),
    'pool': ('#80DEEA', '#00838F'),
    'dec':  ('#FFCC80', '#E65100'),
    'up':   ('#A5D6A7', '#2E7D32'),
    'cat':  ('#FFF59D', '#F9A825'),
    'head': ('#CE93D8', '#6A1B9A'),
}
ARROW = '#263238'
SKIP = '#2E7D32'

boxes = {}


def box(key, cx, cy, w, h, title, sub, kind):
    fc, ec = C[kind]
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle='round,pad=0,rounding_size=0.14',
                                fc=fc, ec=ec, lw=1.4, zorder=2))
    if sub:
        ax.text(cx, cy + 0.30, title, ha='center', va='center',
                fontsize=10.5, fontweight='bold', color='#212121', zorder=3)
        ax.text(cx, cy - 0.30, sub, ha='center', va='center',
                fontsize=8.8, color='#37474F', linespacing=1.35, zorder=3)
    else:
        ax.text(cx, cy, title, ha='center', va='center',
                fontsize=10.5, fontweight='bold', color='#212121', zorder=3)
    boxes[key] = dict(cx=cx, cy=cy, w=w, h=h)


def h_arrow(k1, k2, color=ARROW, lw=1.9, dashed=False, shrink=0.06):
    """水平箭头: k1 右边 -> k2 左边（k1 在左）"""
    a, b = boxes[k1], boxes[k2]
    ax.add_patch(FancyArrowPatch((a['cx'] + a['w'] / 2 + shrink, a['cy']),
                                 (b['cx'] - b['w'] / 2 - shrink, b['cy']),
                                 arrowstyle='-|>', mutation_scale=17, lw=lw,
                                 color=color, zorder=3,
                                 linestyle='--' if dashed else '-'))


def h_arrow_rev(k1, k2, color=ARROW, lw=1.9, shrink=0.06):
    """水平箭头: k1 左边 -> k2 右边（k1 在右，向左流）"""
    a, b = boxes[k1], boxes[k2]
    ax.add_patch(FancyArrowPatch((a['cx'] - a['w'] / 2 - shrink, a['cy']),
                                 (b['cx'] + b['w'] / 2 + shrink, b['cy']),
                                 arrowstyle='-|>', mutation_scale=17, lw=lw,
                                 color=color, zorder=3))


def path_arrow(points, color=ARROW, lw=1.9, dashed=False):
    """正交折线箭头，最后一段带箭头"""
    for i in range(len(points) - 1):
        last = i == len(points) - 2
        ax.add_patch(FancyArrowPatch(points[i], points[i + 1],
                                     arrowstyle='-|>' if last else '-',
                                     mutation_scale=17 if last else 0,
                                     lw=lw, color=color, zorder=3,
                                     linestyle='--' if dashed else '-'))


# ---------------------------------------------------------------- 分区背景
ax.add_patch(FancyBboxPatch((-0.35, 4.30), 14.8, 1.85,
                            boxstyle='round,pad=0,rounding_size=0.2',
                            fc='#E3F2FD', ec='#90CAF9', lw=1.0, alpha=0.55, zorder=0))
ax.text(-0.35, 6.45, '编码器 Encoder（2 次下采样，提取多尺度特征）',
        fontsize=11, fontweight='bold', color='#0D47A1', ha='left', va='center')
ax.add_patch(FancyBboxPatch((-2.65, 0.50), 17.55, 2.10,
                            boxstyle='round,pad=0,rounding_size=0.2',
                            fc='#FFF3E0', ec='#FFCC80', lw=1.0, alpha=0.55, zorder=0))
ax.text(-2.65, 0.18, '解码器 Decoder（2 次最近邻上采样 + skip 跳连，恢复逐像素细节）',
        fontsize=11, fontweight='bold', color='#E65100', ha='left', va='center')

# ---------------------------------------------------------------- 上排：编码器
T = 5.20
box('in',   0.90, T, 1.7, 1.5, '输入 x', '(3,192,192)\n[10u, X, Y]', 'io')
box('e1',   3.20, T, 2.3, 1.5, 'e1  Conv 3→16 k3', 'circular+ReLU\n(16,192,192)  448', 'enc')
box('p1',   5.50, T, 1.6, 1.5, 'AvgPool 2×', '(16,96,96)', 'pool')
box('e2',   7.70, T, 2.3, 1.5, 'e2  Conv 16→32 k3', 'circular+ReLU\n(32,96,96)  4640', 'enc')
box('p2',  10.00, T, 1.6, 1.5, 'AvgPool 2×', '(32,48,48)', 'pool')
box('e3',  12.20, T, 2.3, 1.5, 'e3  Conv 32→64 k3', 'circular+ReLU\n(64,48,48)  18496', 'enc')

h_arrow('in', 'e1')
h_arrow('e1', 'p1')
h_arrow('p1', 'e2')
h_arrow('e2', 'p2')
h_arrow('p2', 'e3')

# ---------------------------------------------------------------- 下排：解码器（自右向左）
B = 1.60
box('up2', 13.90, B, 1.6, 1.5, 'Interp ×2', 'nearest\n(64,96,96)', 'up')
box('cat2', 12.00, B, 1.4, 1.5, 'cat', 'u3+x2\n96ch', 'cat')
box('d2',   9.75, B, 2.3, 1.5, 'd2  Conv 96→32 k3', 'circular+ReLU\n(32,96,96)  27680', 'dec')
box('up1',  7.40, B, 1.6, 1.5, 'Interp ×2', 'nearest\n(32,192,192)', 'up')
box('cat1', 5.45, B, 1.5, 1.5, 'cat', 'u2+x1\n48ch', 'cat')
box('d1',   3.15, B, 2.3, 1.5, 'd1  Conv 48→16 k3', 'circular+ReLU\n(16,192,192)  6928', 'dec')
box('head', 0.75, B, 1.7, 1.5, 'head 1×1', '零初始化\n(1,192,192)  17', 'head')
box('out', -1.55, B, 2.1, 1.5, '输出 pred', 'coef 模式\npred=(1+u)·c\nc=1+0.5·tanh d', 'io')

h_arrow_rev('up2', 'cat2')
h_arrow_rev('cat2', 'd2')
h_arrow_rev('d2', 'up1')
h_arrow_rev('up1', 'cat1')
h_arrow_rev('cat1', 'd1')
h_arrow_rev('d1', 'head')
h_arrow_rev('head', 'out')

# ---------------------------------------------------------------- 编码器 -> 解码器 主干
# e3 -> Interp×2(up2) -> cat2
path_arrow([(13.35, T), (14.00, T), (14.00, 2.41)])

# ---------------------------------------------------------------- skip 跳连（绿色虚线）
# e1 (全分辨率) -> cat1
path_arrow([(3.20, 4.45), (3.20, 3.10), (5.45, 3.10), (5.45, 2.41)],
           color=SKIP, dashed=True)
ax.text(4.30, 3.32, 'skip  ×1 (16ch, 192×192)', fontsize=9.5, color=SKIP,
        fontweight='bold', ha='center', va='bottom')

# e2 (1/2 分辨率) -> cat2
path_arrow([(7.70, 4.45), (7.70, 3.62), (12.00, 3.62), (12.00, 2.41)],
           color=SKIP, dashed=True)
ax.text(9.85, 3.84, 'skip  ×2 (32ch, 96×96)', fontsize=9.5, color=SKIP,
        fontweight='bold', ha='center', va='bottom')

# ---------------------------------------------------------------- 标题 / 脚注
ax.text((X0 + X1) / 2, 7.25,
        'DeCrossTalkCNN 网络结构  —  model.py / Net（默认: base=16, kernel=3, circular pad, skip=True, convs=1）',
        fontsize=13, fontweight='bold', color='#000000', ha='center', va='center')

ax.text(X0 + 0.1, -0.55,
        '每级卷积: circular pad → Conv k×k → ReLU；参数量 448 + 4640 + 18496 + 27680 + 6928 + 17 = 58209',
        fontsize=9.5, color='#37474F', ha='left', va='center')
ax.text(X0 + 0.1, -0.88,
        'head 零初始化 => 训练起点 d=0 => pred = 1+u（恒等起点）；forward() 返回 raw d，output() 再做 coef/resid/log 变换',
        fontsize=9.5, color='#37474F', ha='left', va='center')

fig.tight_layout()
out = r'D:\zhangss\DeepSeek\MicroLED去串扰\DeCrossTalkCNN\doc\net_structure.png'
fig.savefig(out, dpi=180, bbox_inches='tight', facecolor='white')
print('saved:', out)
