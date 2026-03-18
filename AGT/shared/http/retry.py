#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
retry.py

定义 HTTP 请求的重试配置。

用于 requests + urllib3 Retry。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class RetryConfig:
    """
    HTTP 重试配置
    """

    # 最大重试次数
    total: int = 3

    # 指数退避系数
    backoff_factor: float = 0.5

    # 需要重试的 HTTP 状态码
    status_forcelist: Tuple[int, ...] = (
        429,  # Too Many Requests
        500,
        502,
        503,
        504,
    )

    # 允许重试的 HTTP 方法
    allowed_methods: Tuple[str, ...] = (
        "GET",
        "POST",
        "PUT",
        "DELETE",
    )

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "backoff_factor": self.backoff_factor,
            "status_forcelist": self.status_forcelist,
            "allowed_methods": self.allowed_methods,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RetryConfig":
        return cls(
            total=int(data.get("total", 3)),
            backoff_factor=float(data.get("backoff_factor", 0.5)),
            status_forcelist=tuple(data.get("status_forcelist", (429, 500, 502, 503, 504))),
            allowed_methods=tuple(data.get("allowed_methods", ("GET", "POST", "PUT", "DELETE"))),
        )


if __name__ == "__main__":

    print("=== RetryConfig Demo ===")

    cfg = RetryConfig()
    print("Default config:")
    print(cfg)

    print("\nConfig as dict:")
    print(cfg.to_dict())

    print("\nCustom config:")
    cfg2 = RetryConfig(total=5, backoff_factor=1.0)
    print(cfg2)

    print("\nLoad from dict:")
    cfg3 = RetryConfig.from_dict(
        {
            "total": 2,
            "backoff_factor": 0.3,
            "status_forcelist": [500, 503],
        }
    )
    print(cfg3)