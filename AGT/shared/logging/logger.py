#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
logger.py

AGT 统一日志模块

功能：
1. 提供统一的 logging 初始化入口
2. 支持控制台输出
3. 支持文件输出
4. 避免重复添加 handler
5. 便于后续 branch / tool / workflow 统一复用
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


_DEFAULT_FORMAT = "[%(asctime)s][%(levelname)s][%(name)s] %(message)s"
_DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    logger_name: Optional[str] = None,
    fmt: str = _DEFAULT_FORMAT,
    datefmt: str = _DEFAULT_DATEFMT,
    force: bool = False,
) -> logging.Logger:
    """
    初始化 logger

    参数：
    - level: 日志等级
    - log_file: 可选日志文件路径
    - logger_name: 指定 logger 名称；默认 root logger
    - fmt: 日志格式
    - datefmt: 时间格式
    - force: 是否强制清空现有 handlers 重新配置
    """
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False

    if force:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass

    if logger.handlers:
        return logger

    formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(
    name: str,
    level: int = logging.INFO,
    log_file: Optional[str] = None,
) -> logging.Logger:
    """
    获取指定名称的 logger
    """
    return setup_logging(
        level=level,
        log_file=log_file,
        logger_name=name,
    )


if __name__ == "__main__":
    print("=== logger.py Demo ===")

    logger = setup_logging(
        level=logging.INFO,
        logger_name="agt.demo",
        force=True,
    )

    logger.debug("This is a debug message.")
    logger.info("This is an info message.")
    logger.warning("This is a warning message.")
    logger.error("This is an error message.")

    print("\n--- get_logger demo ---")
    another_logger = get_logger("agt.branch.gene")
    another_logger.info("Gene branch logger initialized.")

    print("\n--- file logger demo ---")
    file_logger = setup_logging(
        level=logging.INFO,
        logger_name="agt.file_demo",
        log_file="/tmp/agt_demo.log",
        force=True,
    )
    file_logger.info("This line should also be written to /tmp/agt_demo.log")

    print("\nDone.")