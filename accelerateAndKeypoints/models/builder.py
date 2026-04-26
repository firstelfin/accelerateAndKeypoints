#!/usr/bin/env python3
# encoding: utf-8
# @author: firstelfin
# @time: 2026/04/22 22:11:12

from typing import Any, Type, cast, TypeVar
from omegaconf import DictConfig
from torch import nn
from .registry import MODEL_REGISTRY


def build_model(cfg: DictConfig):
    name = cfg.model.name
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Model {name} is not registered in MODEL_REGISTRY.")
    model_cls = MODEL_REGISTRY[name]
    return model_cls(cfg)
