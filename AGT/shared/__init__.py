#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT shared package exports

只导出最基础、最安全的公共符号，避免在包初始化阶段引发
重量级依赖加载和循环导入问题。
"""

from __future__ import annotations

from .config_loader import load_config, load_single_config, ConfigLoader

__all__ = [
    "load_config",
    "load_single_config",
    "ConfigLoader",
]


