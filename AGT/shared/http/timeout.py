#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
timeout.py

定义 HTTP 请求的超时配置。

说明：
- connect: 建立连接超时
- read: 读取响应超时

requests 一般支持 timeout=(connect, read)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TimeoutConfig:
    connect: float = 5.0
    read: float = 20.0

    @property
    def as_tuple(self) -> tuple[float, float]:
        """
        返回 requests 可直接使用的 timeout tuple
        """
        return (self.connect, self.read)

    def to_dict(self) -> dict:
        return {
            "connect": self.connect,
            "read": self.read,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TimeoutConfig":
        return cls(
            connect=float(data.get("connect", 5.0)),
            read=float(data.get("read", 20.0)),
        )


if __name__ == "__main__":
    print("=== TimeoutConfig Demo ===")

    cfg = TimeoutConfig()
    print("Default config:", cfg)
    print("As tuple:", cfg.as_tuple)
    print("As dict:", cfg.to_dict())

    cfg2 = TimeoutConfig(connect=2.5, read=15.0)
    print("\nCustom config:", cfg2)
    print("As tuple:", cfg2.as_tuple)

    cfg3 = TimeoutConfig.from_dict({"connect": 3, "read": 12})
    print("\nFrom dict:", cfg3)
    print("As tuple:", cfg3.as_tuple)