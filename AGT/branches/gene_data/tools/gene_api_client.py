#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
gene_api_client.py

Gene API client for AGT gene_data branch

职责
----
1. 从 config 读取 gene_api.yaml
2. 根据 endpoint_map 获取 endpoint config
3. 使用 shared.http.BaseHTTPClient 发送请求
4. 使用 payload_builder 构造 payload
5. 返回统一 raw result

支持
----
- endpoint registry / alias resolution
- payload template + endpoint-aware payload patch
- timeout / retry 基础配置
- debug healthcheck
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

# allow standalone execution
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[4]))

from AGT.shared.errors import HTTPClientError
from AGT.shared.http import BaseHTTPClient, TimeoutConfig

from AGT.branches.gene_data.tools.endpoint_map import get_endpoint_config
from AGT.branches.gene_data.tools.payload_builders import build_payload


class GeneAPIClient:
    """
    Gene API client

    负责统一调用 gene_api.yaml 中定义的所有 API。
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        if not config:
            raise ValueError("GeneAPIClient config cannot be empty")

        self.config = config

        self.service_name: str = config.get("service_name", "gene_data_service")
        self.base_url: str = config.get("base_url", "")
        self.default_method: str = str(config.get("default_method", "POST")).upper()
        self.timeout_seconds: int = int(config.get("timeout", 10))
        self.headers: Dict[str, str] = config.get("headers", {})
        self.endpoints: Dict[str, Dict[str, Any]] = config.get("endpoints", {})

        if not self.base_url:
            raise ValueError("gene_api.base_url is missing")

        self.http_client = BaseHTTPClient(
            base_url=self.base_url,
            timeout=TimeoutConfig(
                connect=float(self.timeout_seconds),
                read=float(self.timeout_seconds),
            ),
            default_headers=self.headers,
        )

    # ------------------------------------------------------------
    # endpoint
    # ------------------------------------------------------------

    def get_endpoint(self, endpoint_name: str) -> Dict[str, Any]:
        """
        获取 endpoint config
        """
        return get_endpoint_config(self.config, endpoint_name)

    # ------------------------------------------------------------
    # payload
    # ------------------------------------------------------------

    def build_payload(
        self,
        endpoint_name: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        根据 payload_template 构造 payload
        """
        endpoint = self.get_endpoint(endpoint_name)
        template = endpoint.get("payload_template", {})

        payload = build_payload(
            template=template,
            params=params or {},
            endpoint_name=endpoint_name,
            drop_none_fields=True,
        )
        return payload

    # ------------------------------------------------------------
    # request dispatch
    # ------------------------------------------------------------

    def _dispatch_request(
        self,
        method: str,
        path: str,
        payload: Dict[str, Any],
    ) -> Any:
        """
        根据 method 调用 BaseHTTPClient.get/post
        """
        method = str(method or self.default_method).upper()

        if method == "GET":
            return self.http_client.get(
                path=path,
                params=payload,
            )

        if method == "POST":
            return self.http_client.post(
                path=path,
                json_body=payload,
            )

        raise HTTPClientError(
            message="Unsupported HTTP method",
            details={
                "method": method,
                "path": path,
            },
        )

    # ------------------------------------------------------------
    # request
    # ------------------------------------------------------------

    def request(
        self,
        endpoint_name: str,
        params: Optional[Dict[str, Any]] = None,
        method: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        调用 gene api

        兼容 executor 调用：
            request(endpoint_name=..., params=..., method=...)
        """
        endpoint = self.get_endpoint(endpoint_name)

        final_method = str(endpoint.get("method", method or self.default_method)).upper()
        path = endpoint.get("path")

        if not path:
            raise ValueError(f"endpoint path missing: {endpoint_name}")

        payload = self.build_payload(endpoint_name, params or {})

        try:
            response = self._dispatch_request(
                method=final_method,
                path=path,
                payload=payload,
            )

        except HTTPClientError:
            raise

        except Exception as e:
            raise HTTPClientError(
                message="Gene API request failed",
                details={
                    "endpoint": endpoint_name,
                    "method": final_method,
                    "path": path,
                    "payload": payload,
                    "error": str(e),
                },
            ) from e

        return {
            "success": True,
            "endpoint": endpoint_name,
            "method": final_method,
            "path": path,
            "request_payload": payload,
            "response": response,
        }

    # ------------------------------------------------------------
    # convenience methods
    # ------------------------------------------------------------

    def gene_search(self, genename: str) -> Dict[str, Any]:
        return self.request(
            endpoint_name="gene_obscure_search",
            params={"gene_symbol": genename},
        )

    def gene_alias(self, genename: str) -> Dict[str, Any]:
        return self.request(
            endpoint_name="gene_alias_search",
            params={"gene_symbol": genename},
        )

    def gene_position(self, genename: str) -> Dict[str, Any]:
        return self.request(
            endpoint_name="gene_position",
            params={"gene_symbol": genename},
        )

    def gene_summary(self, genename: str) -> Dict[str, Any]:
        return self.request(
            endpoint_name="gene_summary",
            params={"gene_symbol": genename},
        )

    def gene_pubmed(
        self,
        gene: str,
        disease: str = "",
        limit: int = 10,
        offset: int = 0,
    ) -> Dict[str, Any]:
        return self.request(
            endpoint_name="gene_literature",
            params={
                "gene_symbol": gene,
                "disease": disease,
                "limit": limit,
                "offset": offset,
            },
        )

    def gene_disease(self, genename: str) -> Dict[str, Any]:
        return self.request(
            endpoint_name="gene_associated_diseases",
            params={"gene_symbol": genename},
        )

    def gene_phenotype(self, genename: str) -> Dict[str, Any]:
        return self.request(
            endpoint_name="gene_related_phenotypes",
            params={"gene_symbol": genename},
        )

    def gene_lof_score(self, genename: str) -> Dict[str, Any]:
        return self.request(
            endpoint_name="gene_lof_score",
            params={"gene_symbol": genename},
        )

    def gene_drug(
        self,
        genename: str,
        type_: int = 1,
        label: str = "snp",
    ) -> Dict[str, Any]:
        return self.request(
            endpoint_name="gene_drug_connection",
            params={
                "gene_symbol": genename,
                "type": type_,
                "label": label,
            },
        )

    # ------------------------------------------------------------
    # healthcheck
    # ------------------------------------------------------------

    def healthcheck(self) -> Dict[str, Any]:
        return {
            "service_name": self.service_name,
            "base_url": self.base_url,
            "default_method": self.default_method,
            "timeout_seconds": self.timeout_seconds,
            "endpoint_count": len(self.endpoints),
            "available_endpoints": sorted(self.endpoints.keys()),
        }

    # ------------------------------------------------------------
    # debug
    # ------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"GeneAPIClient("
            f"service_name={self.service_name!r}, "
            f"base_url={self.base_url!r}, "
            f"default_method={self.default_method!r}, "
            f"endpoints={len(self.endpoints)})"
        )


# ------------------------------------------------------------
# demo
# ------------------------------------------------------------

if __name__ == "__main__":
    from AGT.shared.config_loader import ConfigLoader

    print("=== GeneAPIClient Demo ===")

    project_root = "/cluster/home/gw/Backend_project/AGT"
    loader = ConfigLoader(project_root=project_root)
    config = loader.load_all()
    gene_api_config = config["gene_api"]

    client = GeneAPIClient(gene_api_config)

    print("\nClient:")
    print(client)

    print("\nHealthcheck:")
    print(json.dumps(client.healthcheck(), indent=2, ensure_ascii=False))

    print("\nTest summary:")
    try:
        result = client.gene_summary("TP53")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except Exception as e:
        print("Request failed:", e)