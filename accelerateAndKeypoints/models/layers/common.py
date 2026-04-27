#!/usr/bin/env python3
# encoding: utf-8
# @author: firstelfin
# @time: 2026/04/26 21:36:10

import math
import torch
import torch.nn as nn
from typing import Tuple, Union, Optional


def make_divisible(v: float, divisor: int, min_value: Optional[int] = None) -> int:
    """确保通道数能被divisor整除, 防止硬件算力出现碎片化."""
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # 开启防护机制, 防止通道数丢失超10%
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def round_channels(channels: int, width_mult: float = 1.0, divisor: int = 8) -> int:
    """计算通道数, 确保能被divisor整除, 防止硬件算力出现碎片化."""
    return make_divisible(channels * max(1.0, width_mult), divisor=divisor)

class DropPath(nn.Module):
    """Drop paths (随机深度) per sample
    (when applied in main path of residual blocks).

    DropPath和Dropout的区别与联系.

        1. nn.Dropout将元素独立随机丢弃; DropPath在这一层随机丢失样本.\n
            a. nn.Dropout是丢弃元素, 
            b. nn.Dropout1d是丢整个通道序列(单个像素点的特征值), 
            c. nn.Dropout2d是丢某个通道特征图.
        2. nn.Dropout常用于linear或Conv层之后; DropPath常用于残差块的shortcut连接(恒等映射分支可以对特征兜底).
        3. nn.Dropout适合在CNN浅层或者MLP层, DropPath适合残差网络、VIT、Swin、HRNet等极深网络\n
            a. 浅层深度较小, 即使部位元素置0, 后续层仍能通过邻近像素重建信息, 较深的层就失去这样的机制了.
            b. 浅层边缘、纹理、颜色过于局部, 信息冗余度很高, 所以丢的起.
            c. 目前工程上主流CNN已经不使用nn.Dropout了, 因为BN+权重衰减已经足够正则化浅层与中层. 
            更多是在分类头回归头的MLP中使用.
        4. nn.Dropout是局部噪声注入; DropPath是模块级结构扰动, 更强鲁棒性.

    """

    def __init__(self, drop_prob: float = 0.0):
        """随机裁切深度

        :param float drop_prob: 随机裁切的概率, defaults to 0.0
        """        
        super().__init__()
        self.drop_prob = drop_prob
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob  # 计算保留概率数值
        # 生成drop的掩码张量random_tensor, shape是其形状, 只指定batch维度大小, 其他维度全为1自动广播
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()  # 二值化, 概率值大于1的发生概率为keep_prob
        if keep_prob > 0.0:
            random_tensor.div_(keep_prob)  # 除以保留概率, 使DropPath的输入输出数学期望不变
            # E[out] = E[keep_prob * (x / keep_prob) + drop_prob * 0] = E[x]
        output = x * random_tensor
        return output





