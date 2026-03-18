#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
base_client.py

AGT 通用 HTTP Client 基类。

功能：
1. 统一 base_url 拼接
2. 统一 GET / POST 请求入口
3. 统一 timeout / retry / session
4. 统一异常处理
5. 统一 JSON / text 响应兼容
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import requests

from AGT.shared.errors import HTTPClientError, HTTPTimeoutError
from AGT.shared.http.retry import RetryConfig
from AGT.shared.http.session_manager import HTTPSessionManager
from AGT.shared.http.timeout import TimeoutConfig


class BaseHTTPClient:
    """
    通用 HTTP Client。
    后续各类 API Client 可以直接继承本类。
    """

    def __init__(
        self,
        base_url: str,
        timeout: Optional[TimeoutConfig] = None,
        retry: Optional[RetryConfig] = None,
        default_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout or TimeoutConfig()
        self.retry = retry or RetryConfig()
        self.session = HTTPSessionManager.build_session(
            retry_config=self.retry,
            default_headers=default_headers,
        )

    def _build_url(self, path: str) -> str:
        """
        构建完整 URL。
        """
        if path.startswith("http://") or path.startswith("https://"):
            return path
        return f"{self.base_url}/{path.lstrip('/')}"

    def get(
        self,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Any:
        """
        发送 GET 请求。
        """
        url = self._build_url(path)

        try:
            response = self.session.get(
                url,
                params=params,
                headers=headers,
                timeout=self.timeout.as_tuple,
            )
            response.raise_for_status()
            return self._safe_response(response)

        except requests.Timeout as e:
            raise HTTPTimeoutError(
                message=f"GET request timed out: {url}",
                details={
                    "method": "GET",
                    "url": url,
                    "params": params,
                    "timeout": self.timeout.to_dict(),
                },
            ) from e

        except requests.RequestException as e:
            raise HTTPClientError(
                message=f"GET request failed: {url}",
                details={
                    "method": "GET",
                    "url": url,
                    "params": params,
                    "error": str(e),
                },
            ) from e

    def post(
        self,
        path: str,
        json_body: Optional[Dict[str, Any]] = None,
        data: Optional[Any] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Any:
        """
        发送 POST 请求。
        """
        url = self._build_url(path)

        try:
            response = self.session.post(
                url,
                json=json_body,
                data=data,
                headers=headers,
                timeout=self.timeout.as_tuple,
            )
            response.raise_for_status()
            return self._safe_response(response)

        except requests.Timeout as e:
            raise HTTPTimeoutError(
                message=f"POST request timed out: {url}",
                details={
                    "method": "POST",
                    "url": url,
                    "json_body": json_body,
                    "timeout": self.timeout.to_dict(),
                },
            ) from e

        except requests.RequestException as e:
            raise HTTPClientError(
                message=f"POST request failed: {url}",
                details={
                    "method": "POST",
                    "url": url,
                    "json_body": json_body,
                    "error": str(e),
                },
            ) from e

    @staticmethod
    def _safe_response(response: requests.Response) -> Any:
        """
        优先尝试解析 JSON；
        若失败，则返回文本与状态码。
        """
        content_type = response.headers.get("Content-Type", "")

        if "application/json" in content_type.lower():
            try:
                return response.json()
            except Exception:
                pass

        try:
            return response.json()
        except Exception:
            return {
                "status_code": response.status_code,
                "content_type": content_type,
                "text": response.text,
            }


if __name__ == "__main__":
    print("=== BaseHTTPClient Demo ===")

    client = BaseHTTPClient(
        base_url="https://httpbin.org",
        timeout=TimeoutConfig(connect=3.0, read=10.0),
        retry=RetryConfig(total=2, backoff_factor=0.2),
    )

    print("\n1. URL build demo")
    print(client._build_url("/get"))
    print(client._build_url("get"))
    print(client._build_url("https://example.com/api/test"))

    print("\n2. GET demo")
    try:
        result = client.get("/get", params={"name": "agt", "type": "demo"})
        print(result)
    except Exception as e:
        print("GET failed:", e)

    print("\n3. POST demo")
    try:
        result = client.post("/post", json_body={"gene": "TP53", "source": "AGT"})
        print(result)
    except Exception as e:
        print("POST failed:", e)