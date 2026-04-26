#!/usr/bin/env python3
# encoding: utf-8
# @author: firstelfin
# @time: 2026/04/22 22:19:11

import os
import sys
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')
FILE = Path(__file__).resolve()
ROOT = FILE.parents[3]  # project root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH

from accelerateAndKeypoints.models.registry import register_model, MODEL_REGISTRY
from accelerateAndKeypoints.models.builder import build_model
import torch.nn as nn


@register_model("hrnet_w32")
class HRNetW32(nn.Module):
    def forward(self, x): return x
    def get_stages(self): ...  # 自定义方法

