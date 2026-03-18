#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
time_utils.py

AGT 时间工具

用途：
1. 获取当前时间
2. 获取时间戳
3. 格式化时间
4. ISO 时间格式
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# 兼容单文件运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[3]))


def now() -> datetime:
    """
    返回当前 UTC datetime
    """
    return datetime.now(timezone.utc)


def now_iso() -> str:
    """
    返回 ISO8601 时间
    """
    return now().isoformat()


def now_timestamp() -> float:
    """
    返回 UNIX timestamp (seconds)
    """
    return time.time()


def now_millis() -> int:
    """
    返回 UNIX timestamp (milliseconds)
    """
    return int(time.time() * 1000)


def format_time(
    dt: Optional[datetime] = None,
    fmt: str = "%Y-%m-%d %H:%M:%S",
) -> str:
    """
    格式化 datetime
    """
    if dt is None:
        dt = now()

    return dt.strftime(fmt)


def parse_iso_time(iso_string: str) -> datetime:
    """
    解析 ISO 时间
    """
    return datetime.fromisoformat(iso_string)


def elapsed_seconds(start_ts: float) -> float:
    """
    计算经过时间
    """
    return time.time() - start_ts


if __name__ == "__main__":
    print("=== time_utils.py Demo ===")

    print("\n--- now() ---")
    print(now())

    print("\n--- now_iso() ---")
    print(now_iso())

    print("\n--- now_timestamp() ---")
    print(now_timestamp())

    print("\n--- now_millis() ---")
    print(now_millis())

    print("\n--- format_time() ---")
    print(format_time())

    print("\n--- parse_iso_time() ---")
    iso = now_iso()
    print(parse_iso_time(iso))

    print("\n--- elapsed_seconds() ---")
    start = now_timestamp()
    time.sleep(1)
    print(elapsed_seconds(start))