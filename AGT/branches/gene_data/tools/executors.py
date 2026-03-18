#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Gene Data Tool Executor

executors.py

职责
----
1. 接收 runtime / execute_tools_node 传入的任务调用信息
2. 解析 canonical task name / requested endpoint / resolved endpoint
3. 根据 endpoint config + payload template 构造请求体
4. 调用 GeneAPIClient
5. 返回统一 dict 结果，供 ExecuteToolsNode 再封装为 ToolResult

设计原则
--------
- executor 负责“执行”
- payload_builders 负责“构造 payload”
- registry / endpoint_map 负责“名称解析”
- 不在 executor 里做 normalize_results

兼容调用方式
------------
支持以下常见调用：
1. execute(endpoint_name, params)
2. execute(endpoint_name=..., params=...)
3. execute(task_name=..., params=...)
4. execute(tool_name=..., parameters=..., action=..., endpoint_name=...)
5. execute(canonical_task_name=..., requested_endpoint_name=..., resolved_endpoint_name=..., parameters=...)
6. execute(tool_call=...)

返回格式
--------
统一返回 dict:
{
    "success": bool,
    "status": "completed" | "failed",
    "endpoint": "...",
    "method": "...",
    "path": "...",
    "request_payload": {...},
    "response": ...,
    "http_status": ...,
    "error_type": ...,
    "error_message": ...,
    "latency_ms": ...,
    "metadata": {...}
}
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

from .endpoint_map import get_endpoint_config, resolve_endpoint_name
from .payload_builders import build_payload
from .registry import (
    get_canonical_task_name,
    get_endpoint_for_task,
    has_task,
)


class GeneToolExecutor:
    """
    Gene data branch tool executor.
    """

    def __init__(self, api_client: Any, config: Optional[Dict[str, Any]] = None) -> None:
        if api_client is None:
            raise ValueError("GeneToolExecutor requires a non-empty api_client.")

        self.api_client = api_client
        self.config = config or {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """
        Unified execution entry.

        Supported signatures:
        - execute(endpoint_name, params)
        - execute(endpoint_name=..., params=...)
        - execute(task_name=..., params=...)
        - execute(tool_name=..., parameters=..., action=..., endpoint_name=...)
        - execute(canonical_task_name=..., requested_endpoint_name=..., resolved_endpoint_name=..., parameters=...)
        - execute(tool_call=...)
        """
        parsed = self._parse_execute_inputs(*args, **kwargs)

        canonical_task_name = parsed.get("canonical_task_name")
        requested_endpoint_name = parsed.get("requested_endpoint_name")
        resolved_endpoint_name = parsed.get("resolved_endpoint_name")
        parameters = parsed.get("parameters") or {}
        tool_name = parsed.get("tool_name")
        action = parsed.get("action")
        tool_call = parsed.get("tool_call")

        if not resolved_endpoint_name:
            resolved_endpoint_name = self._resolve_endpoint_name(
                canonical_task_name=canonical_task_name,
                requested_endpoint_name=requested_endpoint_name,
                tool_name=tool_name,
                action=action,
            )

        if not resolved_endpoint_name:
            return self._build_failed_result(
                endpoint_name=requested_endpoint_name or canonical_task_name or tool_name or action,
                parameters=parameters,
                error_type="EndpointResolutionError",
                error_message="Failed to resolve endpoint name for execution.",
                metadata={
                    "canonical_task_name": canonical_task_name,
                    "requested_endpoint_name": requested_endpoint_name,
                    "resolved_endpoint_name": resolved_endpoint_name,
                    "tool_name": tool_name,
                    "action": action,
                },
            )

        return self._execute_resolved(
            canonical_task_name=canonical_task_name,
            requested_endpoint_name=requested_endpoint_name,
            resolved_endpoint_name=resolved_endpoint_name,
            parameters=parameters,
            tool_name=tool_name,
            action=action,
            tool_call=tool_call,
        )

    def run(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """
        Alias of execute().
        """
        return self.execute(*args, **kwargs)

    def invoke(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """
        Alias of execute().
        """
        return self.execute(*args, **kwargs)

    # ------------------------------------------------------------------
    # Input parsing
    # ------------------------------------------------------------------

    def _parse_execute_inputs(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """
        Parse multiple compatible invocation styles into a canonical dict.
        """
        parsed: Dict[str, Any] = {
            "canonical_task_name": None,
            "requested_endpoint_name": None,
            "resolved_endpoint_name": None,
            "parameters": {},
            "tool_name": None,
            "action": None,
            "tool_call": None,
        }

        # --------------------------------------------------------------
        # Pattern 1: execute(endpoint_name, params)
        # --------------------------------------------------------------
        if len(args) >= 1 and isinstance(args[0], str):
            parsed["requested_endpoint_name"] = args[0]
            if len(args) >= 2 and isinstance(args[1], dict):
                parsed["parameters"] = args[1]

        # --------------------------------------------------------------
        # Pattern 2: keyword styles
        # --------------------------------------------------------------
        parsed["requested_endpoint_name"] = (
            kwargs.get("endpoint_name")
            or parsed["requested_endpoint_name"]
        )
        parsed["canonical_task_name"] = kwargs.get("canonical_task_name") or kwargs.get("task_name")
        parsed["resolved_endpoint_name"] = kwargs.get("resolved_endpoint_name")
        parsed["tool_name"] = kwargs.get("tool_name")
        parsed["action"] = kwargs.get("action")

        parameters = kwargs.get("parameters")
        if parameters is None:
            parameters = kwargs.get("params")
        if parameters is not None:
            parsed["parameters"] = parameters

        # --------------------------------------------------------------
        # Pattern 3: execute(tool_call=...)
        # --------------------------------------------------------------
        tool_call = kwargs.get("tool_call")
        if tool_call is not None:
            parsed["tool_call"] = tool_call
            parsed["tool_name"] = getattr(tool_call, "tool_name", None)
            parsed["action"] = getattr(tool_call, "action", None)
            parsed["parameters"] = getattr(tool_call, "parameters", {}) or {}

            metadata = getattr(tool_call, "metadata", {}) or {}
            parsed["canonical_task_name"] = metadata.get("canonical_task_name") or parsed["canonical_task_name"]
            parsed["requested_endpoint_name"] = metadata.get("requested_endpoint_name") or parsed["requested_endpoint_name"]
            parsed["resolved_endpoint_name"] = metadata.get("resolved_endpoint_name") or parsed["resolved_endpoint_name"]

        # --------------------------------------------------------------
        # Fill canonical_task_name from registry if possible
        # --------------------------------------------------------------
        if not parsed["canonical_task_name"]:
            candidate_names = [
                parsed["requested_endpoint_name"],
                parsed["resolved_endpoint_name"],
                parsed["tool_name"],
                parsed["action"],
            ]
            for name in candidate_names:
                canonical = self._safe_get_canonical_task_name(name)
                if canonical:
                    parsed["canonical_task_name"] = canonical
                    break

        return parsed

    # ------------------------------------------------------------------
    # Core execution
    # ------------------------------------------------------------------

    def _execute_resolved(
        self,
        canonical_task_name: Optional[str],
        requested_endpoint_name: Optional[str],
        resolved_endpoint_name: str,
        parameters: Dict[str, Any],
        tool_name: Optional[str] = None,
        action: Optional[str] = None,
        tool_call: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Execute resolved endpoint against api_client.
        """
        start = time.perf_counter()

        try:
            gene_api_cfg = self._get_gene_api_config()
            endpoint_cfg = get_endpoint_config(gene_api_cfg, resolved_endpoint_name)

            if not isinstance(endpoint_cfg, dict):
                return self._build_failed_result(
                    endpoint_name=resolved_endpoint_name,
                    parameters=parameters,
                    error_type="EndpointConfigError",
                    error_message=f"Endpoint config not found or invalid: {resolved_endpoint_name}",
                    latency_ms=(time.perf_counter() - start) * 1000.0,
                    metadata={
                        "canonical_task_name": canonical_task_name,
                        "requested_endpoint_name": requested_endpoint_name,
                        "resolved_endpoint_name": resolved_endpoint_name,
                        "tool_name": tool_name,
                        "action": action,
                    },
                )

            payload_template = endpoint_cfg.get("payload_template") or {}
            method = endpoint_cfg.get("method") or self._get_default_method() or "POST"
            path = endpoint_cfg.get("path")

            request_payload = build_payload(
                template=payload_template,
                params=parameters,
                endpoint_name=resolved_endpoint_name,
                drop_none_fields=True,
            )

            raw_response = self._call_api_client(
                endpoint_name=resolved_endpoint_name,
                params=request_payload,
                method=method,
            )

            latency_ms = (time.perf_counter() - start) * 1000.0

            if isinstance(raw_response, dict):
                # 若 api_client 已返回标准结构，则尽量保留
                success = bool(raw_response.get("success", True))
                status = raw_response.get("status", "completed" if success else "failed")

                result = {
                    "success": success,
                    "status": status,
                    "endpoint": raw_response.get("endpoint", resolved_endpoint_name),
                    "method": raw_response.get("method", method),
                    "path": raw_response.get("path", path),
                    "request_payload": raw_response.get("request_payload", request_payload),
                    "response": raw_response.get("response", raw_response),
                    "http_status": raw_response.get("http_status"),
                    "error_type": raw_response.get("error_type"),
                    "error_message": raw_response.get("error_message"),
                    "latency_ms": raw_response.get("latency_ms", latency_ms),
                    "metadata": {
                        **(raw_response.get("metadata", {}) or {}),
                        "canonical_task_name": canonical_task_name,
                        "requested_endpoint_name": requested_endpoint_name,
                        "resolved_endpoint_name": resolved_endpoint_name,
                        "tool_name": tool_name,
                        "action": action,
                        "executor": self.__class__.__name__,
                    },
                }
                return result

            return {
                "success": True,
                "status": "completed",
                "endpoint": resolved_endpoint_name,
                "method": method,
                "path": path,
                "request_payload": request_payload,
                "response": raw_response,
                "http_status": None,
                "error_type": None,
                "error_message": None,
                "latency_ms": latency_ms,
                "metadata": {
                    "canonical_task_name": canonical_task_name,
                    "requested_endpoint_name": requested_endpoint_name,
                    "resolved_endpoint_name": resolved_endpoint_name,
                    "tool_name": tool_name,
                    "action": action,
                    "executor": self.__class__.__name__,
                },
            }

        except Exception as exc:
            return self._build_failed_result(
                endpoint_name=resolved_endpoint_name,
                parameters=parameters,
                error_type=exc.__class__.__name__,
                error_message=str(exc),
                latency_ms=(time.perf_counter() - start) * 1000.0,
                metadata={
                    "canonical_task_name": canonical_task_name,
                    "requested_endpoint_name": requested_endpoint_name,
                    "resolved_endpoint_name": resolved_endpoint_name,
                    "tool_name": tool_name,
                    "action": action,
                    "executor": self.__class__.__name__,
                },
            )

    def _call_api_client(
        self,
        endpoint_name: str,
        params: Dict[str, Any],
        method: Optional[str] = None,
    ) -> Any:
        """
        Call api_client with multiple compatible signatures.
        """
        candidate_methods = ["request", "execute", "run", "invoke"]

        for method_name in candidate_methods:
            fn = getattr(self.api_client, method_name, None)
            if not callable(fn):
                continue

            call_patterns = [
                lambda: fn(endpoint_name=endpoint_name, params=params, method=method),
                lambda: fn(endpoint_name=endpoint_name, params=params),
                lambda: fn(endpoint_name, params, method),
                lambda: fn(endpoint_name, params),
            ]

            for pattern in call_patterns:
                try:
                    return pattern()
                except TypeError:
                    continue

        raise RuntimeError(
            f"api_client '{self.api_client.__class__.__name__}' has no compatible request method."
        )

    # ------------------------------------------------------------------
    # Resolution helpers
    # ------------------------------------------------------------------

    def _resolve_endpoint_name(
        self,
        canonical_task_name: Optional[str],
        requested_endpoint_name: Optional[str],
        tool_name: Optional[str],
        action: Optional[str],
    ) -> Optional[str]:
        """
        Resolve actual endpoint key using:
        1. requested_endpoint_name -> endpoint_map
        2. canonical_task_name -> registry -> endpoint_map
        3. tool_name / action -> registry -> endpoint_map
        4. direct endpoint_map fallback
        """
        gene_api_cfg = self._get_gene_api_config()

        candidate_names = []

        if requested_endpoint_name:
            candidate_names.append(requested_endpoint_name)

        if canonical_task_name:
            endpoint_from_task = self._safe_get_endpoint_for_task(canonical_task_name)
            if endpoint_from_task:
                candidate_names.append(endpoint_from_task)

        for name in [tool_name, action]:
            endpoint_from_task = self._safe_get_endpoint_for_task(name)
            if endpoint_from_task:
                candidate_names.append(endpoint_from_task)

        candidate_names.extend([tool_name, action])

        seen = set()
        uniq_candidates = []
        for x in candidate_names:
            if x and x not in seen:
                seen.add(x)
                uniq_candidates.append(x)

        for name in uniq_candidates:
            try:
                return resolve_endpoint_name(gene_api_cfg, name)
            except Exception:
                continue

        return None

    def _safe_get_canonical_task_name(self, name: Optional[str]) -> Optional[str]:
        if not name:
            return None
        try:
            if has_task(name):
                return get_canonical_task_name(name)
        except Exception:
            pass
        return None

    def _safe_get_endpoint_for_task(self, name: Optional[str]) -> Optional[str]:
        if not name:
            return None
        try:
            if has_task(name):
                return get_endpoint_for_task(name)
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # Config helpers
    # ------------------------------------------------------------------

    def _get_gene_api_config(self) -> Dict[str, Any]:
        """
        Compatible with both:
        - full runtime config: {"gene_api": {...}}
        - direct gene_api config
        """
        if not isinstance(self.config, dict):
            if isinstance(getattr(self.api_client, "config", None), dict):
                return self.api_client.config
            return {}

        if "gene_api" in self.config and isinstance(self.config["gene_api"], dict):
            return self.config["gene_api"]

        if "endpoints" in self.config:
            return self.config

        if isinstance(getattr(self.api_client, "config", None), dict):
            return self.api_client.config

        return {}

    def _get_default_method(self) -> Optional[str]:
        gene_api_cfg = self._get_gene_api_config()
        if isinstance(gene_api_cfg, dict):
            return gene_api_cfg.get("default_method")
        return None

    # ------------------------------------------------------------------
    # Result helpers
    # ------------------------------------------------------------------

    def _build_failed_result(
        self,
        endpoint_name: Optional[str],
        parameters: Optional[Dict[str, Any]],
        error_type: str,
        error_message: str,
        latency_ms: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return {
            "success": False,
            "status": "failed",
            "endpoint": endpoint_name,
            "method": None,
            "path": None,
            "request_payload": parameters or {},
            "response": None,
            "http_status": None,
            "error_type": error_type,
            "error_message": error_message,
            "latency_ms": latency_ms,
            "metadata": metadata or {},
        }


# ----------------------------------------------------------------------
# Local test
# ----------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 80)
    print("GeneToolExecutor local test")
    print("=" * 80)

    class DemoAPIClient:
        def __init__(self, config: Dict[str, Any]) -> None:
            self.config = config

        def request(
            self,
            endpoint_name: str,
            params: Dict[str, Any],
            method: Optional[str] = None,
        ) -> Dict[str, Any]:
            endpoint_cfg = self.config.get("endpoints", {}).get(endpoint_name, {})
            return {
                "success": True,
                "endpoint": endpoint_name,
                "method": method or endpoint_cfg.get("method", "POST"),
                "path": endpoint_cfg.get("path"),
                "request_payload": params,
                "response": {
                    "echo": True,
                    "endpoint_name": endpoint_name,
                    "params": params,
                },
                "http_status": 200,
            }

    demo_gene_api_cfg = {
        "default_method": "POST",
        "endpoint_aliases": {
            "search_alias": "gene_alias_search",
            "search_association": "gene_associated_diseases",
            "search_evidence": "gene_literature",
            "search_gene": "gene_obscure_search",
        },
        "endpoints": {
            "gene_alias_search": {
                "path": "/gene/ncbisymbols/test",
                "method": "POST",
                "payload_template": {
                    "genename": "{genename}",
                },
            },
            "gene_associated_diseases": {
                "path": "/demo/associated_conditions/panel",
                "method": "POST",
                "payload_template": {
                    "genename": "{genename}",
                },
            },
            "gene_literature": {
                "path": "/gene/pubmed/message",
                "method": "POST",
                "payload_template": {
                    "pubmedtype": "gene",
                    "gene": "{gene}",
                    "disease": "{disease}",
                    "year__gte": "{year__gte}",
                    "year__lte": "{year__lte}",
                    "dataorder": "{dataorder}",
                    "scoreorder": "{scoreorder}",
                    "limit": "{limit}",
                    "offset": "{offset}",
                },
            },
            "gene_obscure_search": {
                "path": "/test/gene/obscure/search",
                "method": "POST",
                "payload_template": {
                    "genename": "{genename}",
                },
            },
            "gene_drug_connection": {
                "path": "/gene2connection",
                "method": "POST",
                "payload_template": {
                    "genename": "{genename}",
                    "type": "{type}",
                    "label": "{label}",
                },
            },
        },
    }

    client = DemoAPIClient(config=demo_gene_api_cfg)
    executor = GeneToolExecutor(api_client=client, config=demo_gene_api_cfg)

    test_cases = [
        {
            "name": "alias via endpoint_name + params",
            "call": lambda: executor.execute(
                endpoint_name="gene_alias_search",
                params={"gene_symbol": "TP53"},
            ),
        },
        {
            "name": "disease via task_name + params",
            "call": lambda: executor.execute(
                task_name="gene.disease",
                params={"gene_symbol": "TP53", "focus": "乳腺癌"},
            ),
        },
        {
            "name": "evidence via resolved names",
            "call": lambda: executor.execute(
                canonical_task_name="gene.evidence",
                requested_endpoint_name="search_evidence",
                resolved_endpoint_name="gene_literature",
                parameters={"gene_symbol": "TP53", "focus": "乳腺癌", "limit": 10},
            ),
        },
        {
            "name": "generic search",
            "call": lambda: executor.execute(
                endpoint_name="gene_obscure_search",
                params={"query": "查 TP53 的别名和相关疾病", "gene_symbol": "TP53"},
            ),
        },
        {
            "name": "drug connection",
            "call": lambda: executor.execute(
                endpoint_name="gene_drug_connection",
                params={"gene_symbol": "TP53"},
            ),
        },
    ]

    for case in test_cases:
        print("\n" + "-" * 80)
        print(case["name"])
        result = case["call"]()
        print(result)