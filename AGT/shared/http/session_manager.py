#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
session_manager.py

负责创建和管理 HTTP Session。

功能：
1. 基于 RetryConfig 构建带自动重试能力的 requests.Session
2. 统一挂载 http / https adapter
3. 设置默认 headers
4. 便于后续 BaseHTTPClient 复用
"""

from __future__ import annotations

from typing import Dict, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from AGT.shared.http.retry import RetryConfig


class HTTPSessionManager:
    """
    构建标准化 requests.Session
    """

    @staticmethod
    def build_retry(retry_config: Optional[RetryConfig] = None) -> Retry:
        """
        根据 RetryConfig 构建 urllib3 Retry 对象
        """
        retry_config = retry_config or RetryConfig()

        return Retry(
            total=retry_config.total,
            backoff_factor=retry_config.backoff_factor,
            status_forcelist=retry_config.status_forcelist,
            allowed_methods=retry_config.allowed_methods,
            raise_on_status=False,
        )

    @classmethod
    def build_session(
        cls,
        retry_config: Optional[RetryConfig] = None,
        default_headers: Optional[Dict[str, str]] = None,
    ) -> requests.Session:
        """
        构建带重试能力的 requests.Session
        """
        session = requests.Session()

        retry = cls.build_retry(retry_config)
        adapter = HTTPAdapter(max_retries=retry)

        session.mount("http://", adapter)
        session.mount("https://", adapter)

        session.headers.update(
            {
                "User-Agent": "AGT/0.1 (+shared-http-client)",
                "Accept": "application/json",
            }
        )

        if default_headers:
            session.headers.update(default_headers)

        return session


if __name__ == "__main__":
    print("=== HTTPSessionManager Demo ===")

    session = HTTPSessionManager.build_session()
    print("Session created:", session)

    print("\nDefault headers:")
    for k, v in session.headers.items():
        print(f"{k}: {v}")

    print("\nCustom headers session:")
    session2 = HTTPSessionManager.build_session(
        default_headers={
            "Authorization": "Bearer demo-token",
            "X-Trace-Id": "agt-test-001",
        }
    )
    for k, v in session2.headers.items():
        print(f"{k}: {v}")

    print("\nRetry object:")
    retry_obj = HTTPSessionManager.build_retry()
    print(retry_obj)