# -*- coding: utf-8 -*-
"""去串扰 CNN —— 网络定义（支持消融变体）。

输入 3 通道 `[10·u, X, Y]`（由 model.dataset.InputBuilder 拼装）：
    u   = w255/mean(w255) - 1（±0.1 量级，乘 10 后与坐标同量级）
    X/Y = 整幅图绝对归一化坐标（±1）

输出参数化（`out_param`）：
    coef   c = 1 + 0.5·tanh(d)，pred = (1+u)·c；初始 c≡1（默认）
    resid  pred = 1 + u + 0.5·tanh(d)；初始 pred=1+u
    log    pred = exp(log1p(u) + 0.5·tanh(d))；初始 pred=1+u

结构（默认，每级 1 次 circular 卷积 + ReLU）：
    cin → 16 → pool → 32 → pool → 64 → up + skip → 32 → up + skip → 16 → 1×1 head
参数：cin=3 时 58209（这是 Net() 的 base=16 参考结构；训练默认 base=32，
见 train.TrainConfig，参数量 231617）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def cpad(x, p=1):
    """循环 padding。

    不用零填充：面板边缘本来没有黑边，零填充会让网络把边界当成"暗角"学进去。
    """
    return F.pad(x, (p, p, p, p), mode='circular')


class Net(nn.Module):
    def __init__(self, cin=3, base=16, out_param='coef', skip=True,
                 convs=1, kernel=3, pad='circular'):
        super().__init__()
        assert out_param in ('coef', 'resid', 'log')
        assert pad in ('circular', 'zeros')
        assert convs >= 1 and kernel in (3, 5)
        self.cin = int(cin)
        self.base = int(base)
        self.out_param = out_param
        self.skip = bool(skip)
        self.convs = int(convs)
        self.kernel = int(kernel)
        self.pad = pad
        c = base
        k = kernel
        self.e1 = nn.Conv2d(cin, c, k, padding=0)
        self.e2 = nn.Conv2d(c, 2 * c, k, padding=0)
        self.e3 = nn.Conv2d(2 * c, 4 * c, k, padding=0)
        self.d2 = nn.Conv2d(4 * c + (2 * c if skip else 0), 2 * c, k, padding=0)
        self.d1 = nn.Conv2d(2 * c + (c if skip else 0), c, k, padding=0)
        self.head = nn.Conv2d(c, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        # 额外卷积层。convs=1 时不注册任何模块，保证旧 ckpt 的 state_dict key 不变。
        self.e1b = nn.Conv2d(c, c, k, padding=0) if convs > 1 else None
        self.e2b = nn.Conv2d(2 * c, 2 * c, k, padding=0) if convs > 1 else None
        self.e3b = nn.Conv2d(4 * c, 4 * c, k, padding=0) if convs > 1 else None
        self.d2b = nn.Conv2d(2 * c, 2 * c, k, padding=0) if convs > 1 else None
        self.d1b = nn.Conv2d(c, c, k, padding=0) if convs > 1 else None

    def _pad(self, x):
        p = self.kernel // 2
        if self.pad == 'circular':
            return cpad(x, p)
        return F.pad(x, (p, p, p, p), mode='constant', value=0.0)

    def _conv(self, conv, x):
        return F.relu(conv(self._pad(x)))

    def forward(self, x):
        """返回 raw head 输出 d（未做 coef/resid/log 变换）。"""
        x1 = self._conv(self.e1, x)
        x2 = self._conv(self.e2, F.avg_pool2d(x1, 2))
        x3 = self._conv(self.e3, F.avg_pool2d(x2, 2))
        if self.e1b is not None:
            x1 = self._conv(self.e1b, x1)
            x2 = self._conv(self.e2b, x2)
            x3 = self._conv(self.e3b, x3)
        u3 = F.interpolate(x3, scale_factor=2, mode='nearest')
        y2 = self._conv(self.d2, torch.cat([u3, x2], 1) if self.skip else u3)
        if self.d2b is not None:
            y2 = self._conv(self.d2b, y2)
        u2 = F.interpolate(y2, scale_factor=2, mode='nearest')
        y1 = self._conv(self.d1, torch.cat([u2, x1], 1) if self.skip else u2)
        if self.d1b is not None:
            y1 = self._conv(self.d1b, y1)
        return self.head(y1)

    def output(self, x, uin=None):
        """把 raw d 变成 pred；返回 (pred, aux)。

        aux 对 coef 是 c，对 resid/log 是残差/对数增益，训练正则用。
        """
        if uin is None:
            uin = x[:, 0:1] / 10.0
        d = self.forward(x)
        if self.out_param == 'coef':
            aux = 1.0 + 0.5 * torch.tanh(d)
            pred = (1.0 + uin) * aux
        elif self.out_param == 'resid':
            aux = 0.5 * torch.tanh(d)
            pred = 1.0 + uin + aux
        else:  # log
            aux = 0.5 * torch.tanh(d)
            pred = torch.exp(torch.log1p(uin.clamp(min=-0.999)) + aux)
        return pred, aux

    # ------------------------------------------------- 存取
    @classmethod
    def load(cls, path, device=None, **kw):
        """从 ckpt 加载网络并放到 device（缺省 cpu）；kw 可覆盖结构参数
        （cin/base/out_param/skip/convs/kernel/pad）。

        新格式 ckpt 由 save() 内嵌 arch，加载时自动还原结构（base32 等无需手填）；
        旧格式是裸 state_dict——base 按 e1 输出通道推断，其余结构取 kw/类默认。
        """
        dev = torch.device(device or 'cpu')
        obj = torch.load(path, map_location=dev)
        if isinstance(obj, dict) and 'state_dict' in obj and 'arch' in obj:
            arch = dict(obj['arch'])
            arch.update(kw)
            net = cls(**arch)
            net.load_state_dict(obj['state_dict'])
            return net.to(dev)
        base = kw.pop('base', int(obj['e1.weight'].shape[0]))
        net = cls(base=base, **kw)
        net.load_state_dict(obj)
        return net.to(dev)

    def save(self, path):
        """保存 ckpt（state_dict + 结构 arch）到 path；旧版裸 state_dict 仍可被 load 读取。"""
        arch = dict(cin=self.cin, base=self.base, out_param=self.out_param,
                    skip=self.skip, convs=self.convs, kernel=self.kernel, pad=self.pad)
        torch.save(dict(state_dict=self.state_dict(), arch=arch), path)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


if __name__ == '__main__':
    net = Net()
    with torch.no_grad():
        y, aux = net.output(torch.zeros(1, 3, 192, 192))
    print('params', n_params(net), 'pred', tuple(y.shape),
          'init pred', round(float(y.min()), 4), round(float(y.max()), 4),
          'aux', round(float(aux.min()), 4), round(float(aux.max()), 4))
