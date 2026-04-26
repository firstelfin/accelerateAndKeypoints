#!/usr/bin/env python3
# encoding: utf-8
# @author: firstelfin
# @time: 2026/04/22 21:46:49

from typing import Dict, Type, Callable, TypeVar
from torch import nn


T = TypeVar("T", bound=nn.Module)
MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {}


def register_model(name: str) -> Callable[[Type[T]], Type[T]]:
    """模型注册器, 将模型注册到MODEL_REGISTRY, 返回对象自身.

    :param str name: 注册对象的名字
    """
    def decorator(cls: Type[T]) -> Type[T]:
        if name in MODEL_REGISTRY:
            raise ValueError(f"Model with name {name} already registered.")
        MODEL_REGISTRY[name] = cls  # type: ignore[arg-type]
        return cls
    return decorator
