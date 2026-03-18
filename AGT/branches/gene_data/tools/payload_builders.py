#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
payload_builders.py

Build request payload from payload_template + canonical runtime params.

设计目标
--------
1. 兼容旧的 payload_template 渲染逻辑
2. 与新版 fill_slots_node 对齐：
   - 内部统一参数优先使用 gene_symbol
3. 按 endpoint_name 做 payload patch
4. 兼容老字段:
   - genename
   - gene
   - symbol
   - query
5. 自动补默认值，避免 payload 中出现关键字段为 None
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, Optional


# ----------------------------------------------------------------------
# Basic helpers
# ----------------------------------------------------------------------

def _is_empty(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _first_non_empty(*values: Any) -> Any:
    for v in values:
        if not _is_empty(v):
            return v
    return None


def _drop_none_fields(obj: Any) -> Any:
    """
    Recursively remove keys whose values are None from dict/list.
    Keep falsy but meaningful values like 0 / False / "" only if not None.
    """
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            vv = _drop_none_fields(v)
            if vv is not None:
                cleaned[k] = vv
        return cleaned

    if isinstance(obj, list):
        return [_drop_none_fields(x) for x in obj if _drop_none_fields(x) is not None]

    return obj


# ----------------------------------------------------------------------
# Param normalization
# ----------------------------------------------------------------------

def _normalize_params(params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Normalize incoming params to canonical internal keys.

    Canonical keys:
    - gene_symbol
    - gene_name
    - query
    - focus
    - disease_name
    - limit
    - offset
    - page
    - page_size
    - type
    - label
    """
    params = params or {}

    gene_symbol = _first_non_empty(
        params.get("gene_symbol"),
        params.get("symbol"),
        params.get("genename"),
        params.get("gene"),
        params.get("gene_name"),
        params.get("name"),
    )

    gene_name = _first_non_empty(
        params.get("gene_name"),
        params.get("genename"),
        params.get("name"),
        gene_symbol,
    )

    disease_name = _first_non_empty(
        params.get("disease_name"),
        params.get("disease"),
        params.get("focus"),
    )

    normalized = dict(params)

    normalized["gene_symbol"] = gene_symbol
    normalized["gene_name"] = gene_name
    normalized["genename"] = _first_non_empty(params.get("genename"), gene_symbol)
    normalized["gene"] = _first_non_empty(params.get("gene"), gene_symbol)
    normalized["symbol"] = _first_non_empty(params.get("symbol"), gene_symbol)
    normalized["query"] = _first_non_empty(params.get("query"), gene_symbol)
    normalized["focus"] = _first_non_empty(params.get("focus"), disease_name)
    normalized["disease_name"] = disease_name
    normalized["disease"] = _first_non_empty(params.get("disease"), disease_name)

    # numeric / paging defaults (do not force here; patch layer decides)
    normalized["limit"] = _first_non_empty(params.get("limit"), params.get("page_size"))
    normalized["page_size"] = _first_non_empty(params.get("page_size"), params.get("limit"))
    normalized["offset"] = _first_non_empty(params.get("offset"), 0)
    normalized["page"] = _first_non_empty(params.get("page"), 1)

    # drug connection defaults
    normalized["type"] = _first_non_empty(params.get("type"), 1)
    normalized["label"] = _first_non_empty(params.get("label"), "snp")

    return normalized


# ----------------------------------------------------------------------
# Template rendering
# ----------------------------------------------------------------------

def _render_value(value: Any, params: Dict[str, Any]) -> Any:
    """
    Render payload template value.

    Rules:
    - "{xxx}" -> params["xxx"]
    - nested dict/list recursively rendered
    """
    if isinstance(value, str):
        if value.startswith("{") and value.endswith("}"):
            key = value[1:-1].strip()
            return params.get(key)
        return value

    if isinstance(value, dict):
        return {k: _render_value(v, params) for k, v in value.items()}

    if isinstance(value, list):
        return [_render_value(v, params) for v in value]

    return value


def _render_template(template: Optional[Dict[str, Any]], params: Dict[str, Any]) -> Dict[str, Any]:
    if not template:
        return {}

    payload: Dict[str, Any] = {}
    for key, value in template.items():
        payload[key] = _render_value(value, params)
    return payload


# ----------------------------------------------------------------------
# Endpoint-specific payload patch
# ----------------------------------------------------------------------

def _patch_payload_for_endpoint(
    endpoint_name: Optional[str],
    payload: Dict[str, Any],
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Convert canonical params to actual endpoint payload.

    Important:
    - 内部统一字段是 gene_symbol
    - 外部真实 API 字段可能是 genename / gene
    """
    endpoint = (endpoint_name or "").strip().lower()
    payload = deepcopy(payload)

    gene_symbol = params.get("gene_symbol")
    query = params.get("query")
    focus = params.get("focus")
    disease = params.get("disease")
    limit = params.get("limit")
    offset = params.get("offset")
    conn_type = params.get("type")
    conn_label = params.get("label")

    # ------------------------------------------------------------------
    # 1) alias / disease / position / summary / phenotype / lof
    # ------------------------------------------------------------------
    if endpoint in {
        "gene_alias_search",
        "gene_associated_diseases",
        "gene_position",
        "gene_summary",
        "gene_related_phenotypes",
        "gene_lof_score",
    }:
        payload["genename"] = _first_non_empty(
            payload.get("genename"),
            gene_symbol,
        )

    # ------------------------------------------------------------------
    # 2) generic obscure gene search
    # API:
    #   {"genename": "TP53"}
    # 可优先用 query；如果 query 是整句自然语言，也允许 fallback 到 gene_symbol
    # 你当前系统更稳妥的是优先 gene_symbol
    # ------------------------------------------------------------------
    elif endpoint == "gene_obscure_search":
        payload["genename"] = _first_non_empty(
            payload.get("genename"),
            gene_symbol,
            query,
        )

    # ------------------------------------------------------------------
    # 3) literature
    # API:
    # {
    #   "pubmedtype": "gene",
    #   "gene": "TP53",
    #   "disease": "",
    #   "year__gte": 0,
    #   "year__lte": 0,
    #   "dataorder": "-PubDate",
    #   "scoreorder": "",
    #   "limit": 10,
    #   "offset": 0
    # }
    # ------------------------------------------------------------------
    elif endpoint == "gene_literature":
        payload["pubmedtype"] = _first_non_empty(
            payload.get("pubmedtype"),
            "gene",
        )
        payload["gene"] = _first_non_empty(
            payload.get("gene"),
            gene_symbol,
        )
        payload["disease"] = _first_non_empty(
            payload.get("disease"),
            focus,
            disease,
            "",
        )
        payload["year__gte"] = _first_non_empty(
            payload.get("year__gte"),
            0,
        )
        payload["year__lte"] = _first_non_empty(
            payload.get("year__lte"),
            0,
        )
        payload["dataorder"] = _first_non_empty(
            payload.get("dataorder"),
            "-PubDate",
        )
        payload["scoreorder"] = _first_non_empty(
            payload.get("scoreorder"),
            "",
        )
        payload["limit"] = _first_non_empty(
            payload.get("limit"),
            limit,
            10,
        )
        payload["offset"] = _first_non_empty(
            payload.get("offset"),
            offset,
            0,
        )

    # ------------------------------------------------------------------
    # 4) drug connection
    # API:
    #   {"genename":"TP53","type":1,"label":"snp"}
    # ------------------------------------------------------------------
    elif endpoint == "gene_drug_connection":
        payload["genename"] = _first_non_empty(
            payload.get("genename"),
            gene_symbol,
        )
        payload["type"] = _first_non_empty(
            payload.get("type"),
            conn_type,
            1,
        )
        payload["label"] = _first_non_empty(
            payload.get("label"),
            conn_label,
            "snp",
        )

    # ------------------------------------------------------------------
    # 5) unknown endpoint: compatibility patch
    # ------------------------------------------------------------------
    else:
        if "genename" in payload and _is_empty(payload.get("genename")):
            payload["genename"] = gene_symbol

        if "gene" in payload and _is_empty(payload.get("gene")):
            payload["gene"] = gene_symbol

    return payload


# ----------------------------------------------------------------------
# Public builder
# ----------------------------------------------------------------------

def build_payload(
    template: Optional[Dict[str, Any]],
    params: Optional[Dict[str, Any]],
    endpoint_name: Optional[str] = None,
    drop_none_fields: bool = True,
) -> Dict[str, Any]:
    """
    Build payload using template + params + endpoint-aware patch.

    Args:
        template:
            Endpoint payload_template from config.
        params:
            Runtime task parameters. Preferred canonical field is "gene_symbol".
        endpoint_name:
            Used for endpoint-specific payload patching.
        drop_none_fields:
            Whether to remove None-valued keys after rendering.

    Returns:
        Final request payload dict.
    """
    normalized_params = _normalize_params(params)

    if not template:
        payload = {}
    else:
        payload = _render_template(template, normalized_params)

    payload = _patch_payload_for_endpoint(
        endpoint_name=endpoint_name,
        payload=payload,
        params=normalized_params,
    )

    # 如果 template 为空，仍然给未知 endpoint 一个最基本兼容行为
    if not payload:
        if endpoint_name == "gene_literature":
            payload = {
                "pubmedtype": "gene",
                "gene": normalized_params.get("gene_symbol"),
                "disease": _first_non_empty(normalized_params.get("focus"), ""),
                "year__gte": 0,
                "year__lte": 0,
                "dataorder": "-PubDate",
                "scoreorder": "",
                "limit": _first_non_empty(normalized_params.get("limit"), 10),
                "offset": _first_non_empty(normalized_params.get("offset"), 0),
            }
        elif endpoint_name == "gene_drug_connection":
            payload = {
                "genename": normalized_params.get("gene_symbol"),
                "type": _first_non_empty(normalized_params.get("type"), 1),
                "label": _first_non_empty(normalized_params.get("label"), "snp"),
            }
        else:
            payload = {
                "genename": _first_non_empty(
                    normalized_params.get("gene_symbol"),
                    normalized_params.get("query"),
                )
            }

    if drop_none_fields:
        payload = _drop_none_fields(payload)

    return payload


# ----------------------------------------------------------------------
# Local test
# ----------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 80)
    print("payload_builders.py local test")
    print("=" * 80)

    test_cases = [
        {
            "name": "gene_alias_search",
            "endpoint_name": "gene_alias_search",
            "template": {
                "genename": "{genename}",
            },
            "params": {
                "gene_symbol": "TP53",
                "focus": "乳腺癌",
            },
        },
        {
            "name": "gene_associated_diseases",
            "endpoint_name": "gene_associated_diseases",
            "template": {
                "genename": "{genename}",
            },
            "params": {
                "gene_symbol": "TP53",
            },
        },
        {
            "name": "gene_obscure_search",
            "endpoint_name": "gene_obscure_search",
            "template": {
                "genename": "{genename}",
            },
            "params": {
                "query": "查 TP53 的别名和相关疾病，重点看乳腺癌",
                "gene_symbol": "TP53",
            },
        },
        {
            "name": "gene_literature",
            "endpoint_name": "gene_literature",
            "template": {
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
            "params": {
                "gene_symbol": "TP53",
                "focus": "乳腺癌",
                "limit": 10,
            },
        },
        {
            "name": "gene_drug_connection",
            "endpoint_name": "gene_drug_connection",
            "template": {
                "genename": "{genename}",
                "type": "{type}",
                "label": "{label}",
            },
            "params": {
                "gene_symbol": "TP53",
            },
        },
    ]

    for case in test_cases:
        print("\n" + "-" * 80)
        print(case["name"])
        payload = build_payload(
            template=case["template"],
            params=case["params"],
            endpoint_name=case["endpoint_name"],
        )
        print(payload)