#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.tools.endpoint_map

endpoint_map.py
===============

职责
----
1. 从 gene_api 配置中读取 endpoint 定义
2. 提供 endpoint 查询、别名解析与校验
3. 统一返回 endpoint config
4. 兼容当前工程中的多套 endpoint 命名
5. 支持从 YAML 中读取 endpoint_aliases 做动态别名映射
6. 避免一个实际 endpoint 同时被多个 canonical 名“反向归类”造成歧义

设计原则
--------
- 推荐 canonical endpoint 名：
    search_gene
    search_alias
    search_position
    search_summary
    search_pubmed
    search_association
    search_phenotype
    search_lof_score
    search_drug
    search_evidence

- 兼容旧命名：
    gene_search
    gene_alias
    gene_position
    gene_summary
    gene_pubmed
    gene_disease
    gene_phenotype
    gene_lof_score
    gene_drug

- 兼容当前 gene_api.yaml 中真实 endpoint 名：
    gene_obscure_search
    gene_alias_search
    gene_position
    gene_summary
    gene_literature
    gene_associated_diseases
    gene_related_phenotypes
    gene_lof_score
    gene_drug_connection

- 如果配置文件里定义了 endpoint_aliases，本模块会优先读取并使用
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# allow standalone execution
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[4]))

from AGT.shared.errors.exceptions import ConfigError


# ----------------------------------------------------------------------
# Built-in canonical endpoint aliases
# ----------------------------------------------------------------------
# 说明：
# key = canonical endpoint name
# value = 可兼容的旧命名 / 旧工具动作名 / 历史命名
#
# 注意：
# - 这里尽量避免把同一个 actual endpoint key 同时归入多个 canonical
# - 例如 gene_literature 不同时归到 search_pubmed 和 search_evidence
#   因为那会导致 canonical 反查歧义
# ----------------------------------------------------------------------
_BUILTIN_ENDPOINT_ALIASES: Dict[str, Tuple[str, ...]] = {
    "search_gene": (
        "gene_search",
        "gene_obscure_search",
    ),
    "search_alias": (
        "gene_alias",
        "gene_alias_search",
    ),
    "search_position": (
        "gene_position",
    ),
    "search_summary": (
        "gene_summary",
    ),
    "search_pubmed": (
        "gene_pubmed",
        "gene_literature",
    ),
    "search_association": (
        "gene_disease",
        "search_disease_association",
        "gene_associated_diseases",
    ),
    "search_phenotype": (
        "gene_phenotype",
        "gene_related_phenotypes",
    ),
    "search_lof_score": (
        "gene_lof_score",
    ),
    "search_drug": (
        "gene_drug",
        "gene_drug_connection",
        "search_drug_connection",
    ),
    "search_evidence": (
        "gene_evidence",
    ),
}


def _normalize_name(name: str) -> str:
    if not isinstance(name, str):
        raise ConfigError(
            message="Endpoint name must be a string",
            details={"received_type": str(type(name))},
        )
    normalized = name.strip().lower()
    if not normalized:
        raise ConfigError(
            message="Endpoint name cannot be empty",
            details={"endpoint_name": name},
        )
    return normalized


def _normalize_gene_api_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    兼容两种传入方式：
    1. 直接传 config["gene_api"]
    2. 传整个 load_config() 的结果，其中含有 "gene_api"
    """
    if not isinstance(config, dict):
        raise ConfigError(
            message="gene_api config must be a dictionary",
            details={"received_type": str(type(config))},
        )

    if "gene_api" in config and isinstance(config["gene_api"], dict):
        return config["gene_api"]

    return config


def get_all_endpoints(config: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    获取配置中原始定义的全部 endpoint。
    """
    cfg = _normalize_gene_api_config(config)
    endpoints = cfg.get("endpoints", {})

    if not isinstance(endpoints, dict):
        raise ConfigError(
            message="gene_api.endpoints must be a dictionary",
            details={"received_type": str(type(endpoints))},
        )

    return endpoints


def get_configured_endpoint_aliases(config: Dict[str, Any]) -> Dict[str, str]:
    """
    从 YAML 中读取 endpoint_aliases。

    期望格式：
        endpoint_aliases:
          search_alias: gene_alias_search
          search_gene: gene_obscure_search
    """
    cfg = _normalize_gene_api_config(config)
    alias_map = cfg.get("endpoint_aliases", {})

    if alias_map is None:
        return {}

    if not isinstance(alias_map, dict):
        raise ConfigError(
            message="gene_api.endpoint_aliases must be a dictionary",
            details={"received_type": str(type(alias_map))},
        )

    normalized_aliases: Dict[str, str] = {}
    for alias_name, actual_name in alias_map.items():
        alias_norm = _normalize_name(alias_name)
        actual_norm = _normalize_name(actual_name)
        normalized_aliases[alias_norm] = actual_norm

    return normalized_aliases


def _infer_canonical_from_actual_name(actual_name: str) -> Optional[str]:
    """
    根据 actual endpoint name 推断 canonical endpoint name。

    只做“单向、明确”的推断，避免一对多冲突。
    """
    actual = _normalize_name(actual_name)

    actual_to_canonical = {
        "gene_obscure_search": "search_gene",
        "gene_alias_search": "search_alias",
        "gene_position": "search_position",
        "gene_summary": "search_summary",
        "gene_literature": "search_pubmed",
        "gene_associated_diseases": "search_association",
        "gene_related_phenotypes": "search_phenotype",
        "gene_lof_score": "search_lof_score",
        "gene_drug_connection": "search_drug",
    }

    return actual_to_canonical.get(actual)


def get_effective_canonical_aliases(config: Dict[str, Any]) -> Dict[str, Tuple[str, ...]]:
    """
    返回有效的 canonical -> aliases 映射。

    规则：
    1. 先用内建别名
    2. 再把 YAML 中 endpoint_aliases 追加进去
    3. 若 YAML 中 alias 指向某个 actual endpoint，则把该 alias 归并到相应 canonical 下
    4. 对无法明确归类的 alias，保留为独立 canonical bucket
    """
    merged: Dict[str, set[str]] = {
        canonical: {canonical, *aliases}
        for canonical, aliases in _BUILTIN_ENDPOINT_ALIASES.items()
    }

    configured_aliases = get_configured_endpoint_aliases(config)

    for alias_name, actual_name in configured_aliases.items():
        canonical_name = None

        # 先按 actual endpoint 精确推断 canonical
        canonical_name = _infer_canonical_from_actual_name(actual_name)

        # 若没找到，则尝试 alias 自身是否已经是 canonical
        if canonical_name is None and alias_name in merged:
            canonical_name = alias_name

        # 若还没有，则用 built-in aliases 反查
        if canonical_name is None:
            for builtin_canonical, builtin_aliases in _BUILTIN_ENDPOINT_ALIASES.items():
                supported_names = {builtin_canonical, *map(_normalize_name, builtin_aliases)}
                if actual_name in supported_names:
                    canonical_name = builtin_canonical
                    break

        # 再不行，则新建一个 bucket
        if canonical_name is None:
            canonical_name = alias_name
            if canonical_name not in merged:
                merged[canonical_name] = {canonical_name}

        merged[canonical_name].add(alias_name)
        merged[canonical_name].add(actual_name)

    return {
        canonical: tuple(sorted(names))
        for canonical, names in merged.items()
    }


def _build_alias_index(config: Dict[str, Any]) -> Dict[str, str]:
    """
    Build lookup:
        any_supported_name -> actual_config_key

    优先级：
    1. 配置中真实存在的 endpoint key 自己可直接查
    2. YAML 中 endpoint_aliases 显式映射优先
    3. built-in canonical / aliases 自动匹配到真实 key
    """
    cfg = _normalize_gene_api_config(config)
    endpoints = get_all_endpoints(cfg)
    actual_keys = list(endpoints.keys())
    actual_keys_norm = {_normalize_name(k): k for k in actual_keys}

    alias_to_actual: Dict[str, str] = {}

    # 先把配置里真实存在的 key 注册进去
    for norm_key, raw_key in actual_keys_norm.items():
        alias_to_actual[norm_key] = raw_key

    # 再处理 YAML 中显式声明的 alias -> actual
    configured_aliases = get_configured_endpoint_aliases(cfg)
    for alias_name, actual_name_norm in configured_aliases.items():
        if actual_name_norm in actual_keys_norm:
            alias_to_actual[alias_name] = actual_keys_norm[actual_name_norm]

    # 再用 built-in / effective aliases 自动补齐
    effective_aliases = get_effective_canonical_aliases(cfg)

    for canonical, aliases in effective_aliases.items():
        canonical_norm = _normalize_name(canonical)
        alias_names_norm = {_normalize_name(x) for x in aliases}

        # 1) canonical 本身就在 config 中
        if canonical_norm in actual_keys_norm:
            matched_actual = actual_keys_norm[canonical_norm]
            alias_to_actual[canonical_norm] = matched_actual
            for alias_norm in alias_names_norm:
                alias_to_actual[alias_norm] = matched_actual
            continue

        # 2) aliases 中某一个刚好是 config 里的真实 key
        matched_actual: Optional[str] = None
        for alias_norm in alias_names_norm:
            if alias_norm in actual_keys_norm:
                matched_actual = actual_keys_norm[alias_norm]
                break

        if matched_actual is not None:
            alias_to_actual[canonical_norm] = matched_actual
            for alias_norm in alias_names_norm:
                alias_to_actual[alias_norm] = matched_actual

    return alias_to_actual


def list_endpoint_names(config: Dict[str, Any], include_aliases: bool = False) -> List[str]:
    """
    返回 endpoint 名称。

    Parameters
    ----------
    include_aliases:
        False -> 仅返回配置中真实存在的 endpoint key
        True  -> 返回支持查找的全部名字（canonical + old aliases + raw keys）
    """
    if not include_aliases:
        return sorted(get_all_endpoints(config).keys())

    alias_index = _build_alias_index(config)
    return sorted(alias_index.keys())


def has_endpoint(config: Dict[str, Any], endpoint_name: str) -> bool:
    """
    判断 endpoint 是否存在（支持别名）。
    """
    try:
        resolve_endpoint_name(config, endpoint_name)
        return True
    except ConfigError:
        return False


def resolve_endpoint_name(config: Dict[str, Any], endpoint_name: str) -> str:
    """
    将 canonical / alias / raw endpoint key 解析为配置中的真实 endpoint key。

    Examples
    --------
    resolve_endpoint_name(cfg, "search_alias") -> "gene_alias_search"
    resolve_endpoint_name(cfg, "gene_alias_search") -> "gene_alias_search"
    """
    alias_index = _build_alias_index(config)
    key = _normalize_name(endpoint_name)

    if key not in alias_index:
        raise ConfigError(
            message="Unknown gene API endpoint",
            details={
                "endpoint_name": endpoint_name,
                "available_endpoints": sorted(alias_index.keys()),
            },
        )

    return alias_index[key]


def get_canonical_endpoint_name(
    endpoint_name: str,
    config: Optional[Dict[str, Any]] = None,
) -> str:
    """
    返回 canonical endpoint 名。

    规则：
    1. 若传入本身就是 canonical，则直接返回
    2. 若传入旧名字 / YAML alias / 实际 endpoint 名，则反查对应 canonical
    3. 若没有定义 canonical alias，则返回归一化后的原值
    """
    key = _normalize_name(endpoint_name)

    effective_aliases = (
        get_effective_canonical_aliases(config)
        if config is not None
        else {
            canonical: tuple(sorted({canonical, *aliases}))
            for canonical, aliases in _BUILTIN_ENDPOINT_ALIASES.items()
        }
    )

    if key in effective_aliases:
        return key

    # 先用 actual endpoint 精确推断
    inferred = _infer_canonical_from_actual_name(key)
    if inferred is not None:
        return inferred

    # 再从 alias buckets 中反查
    for canonical, aliases in effective_aliases.items():
        alias_norms = {_normalize_name(x) for x in aliases}
        if key in alias_norms:
            return canonical

    return key


def get_endpoint_config(config: Dict[str, Any], endpoint_name: str) -> Dict[str, Any]:
    """
    获取单个 endpoint 配置，支持 canonical / alias / raw key。

    Returns
    -------
    Dict[str, Any]
        endpoint config，例如：
        {
            "path": "/test/getgene/summary",
            "method": "POST",
            "payload_template": {"genename": "{genename}"},
            "_resolved_endpoint_name": "gene_summary",
            "_requested_endpoint_name": "search_summary",
            "_canonical_endpoint_name": "search_summary",
        }
    """
    cfg = _normalize_gene_api_config(config)
    endpoints = get_all_endpoints(cfg)

    actual_name = resolve_endpoint_name(cfg, endpoint_name)
    endpoint = endpoints[actual_name]

    if not isinstance(endpoint, dict):
        raise ConfigError(
            message="Endpoint config must be a dictionary",
            details={
                "endpoint_name": endpoint_name,
                "resolved_endpoint_name": actual_name,
                "received_type": str(type(endpoint)),
            },
        )

    endpoint_copy = copy.deepcopy(endpoint)

    path = endpoint_copy.get("path")
    if not path:
        raise ConfigError(
            message="Endpoint path is missing",
            details={
                "endpoint_name": endpoint_name,
                "resolved_endpoint_name": actual_name,
            },
        )

    if "method" not in endpoint_copy or not endpoint_copy.get("method"):
        endpoint_copy["method"] = cfg.get("default_method", "POST")

    endpoint_copy["_resolved_endpoint_name"] = actual_name
    endpoint_copy["_requested_endpoint_name"] = endpoint_name
    endpoint_copy["_canonical_endpoint_name"] = get_canonical_endpoint_name(
        endpoint_name,
        config=cfg,
    )

    return endpoint_copy


def list_canonical_endpoint_names(config: Optional[Dict[str, Any]] = None) -> List[str]:
    """
    返回本模块支持的 canonical endpoint 名列表。
    """
    if config is None:
        return sorted(_BUILTIN_ENDPOINT_ALIASES.keys())

    effective_aliases = get_effective_canonical_aliases(config)
    return sorted(effective_aliases.keys())


def list_aliases_for_endpoint(
    endpoint_name: str,
    config: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """
    返回某个 endpoint 的 canonical + aliases。
    """
    canonical = get_canonical_endpoint_name(endpoint_name, config=config)

    effective_aliases = (
        get_effective_canonical_aliases(config)
        if config is not None
        else {
            canonical_name: tuple(sorted({canonical_name, *aliases}))
            for canonical_name, aliases in _BUILTIN_ENDPOINT_ALIASES.items()
        }
    )

    aliases = list(effective_aliases.get(canonical, (canonical,)))
    aliases.append(canonical)

    return sorted({_normalize_name(x) for x in aliases})


if __name__ == "__main__":
    from AGT.shared.config_loader import load_config

    print("=== endpoint_map demo ===")

    try:
        config = load_config()
        gene_api_cfg = config["gene_api"]

        print("\n--- Raw endpoint names from config ---")
        for name in list_endpoint_names(gene_api_cfg, include_aliases=False):
            print("-", name)

        print("\n--- Configured endpoint aliases from YAML ---")
        for k, v in sorted(get_configured_endpoint_aliases(gene_api_cfg).items()):
            print(f"- {k} -> {v}")

        print("\n--- Canonical endpoint names supported by code ---")
        for name in list_canonical_endpoint_names(gene_api_cfg):
            print("-", name)

        print("\n--- All resolvable names ---")
        for name in list_endpoint_names(gene_api_cfg, include_aliases=True):
            print("-", name)

        print("\n--- Check endpoint existence ---")
        for name in [
            "search_summary",
            "gene_summary",
            "search_alias",
            "gene_alias",
            "gene_alias_search",
            "search_association",
            "gene_disease",
            "gene_associated_diseases",
            "search_evidence",
            "gene_literature",
            "search_gene",
            "gene_obscure_search",
            "unknown_api",
        ]:
            print(f"{name}: {has_endpoint(gene_api_cfg, name)}")

        print("\n--- Resolve endpoint names ---")
        for name in [
            "search_summary",
            "gene_summary",
            "search_alias",
            "gene_alias",
            "gene_alias_search",
            "search_association",
            "gene_disease",
            "gene_associated_diseases",
            "search_evidence",
            "gene_literature",
            "search_gene",
            "gene_obscure_search",
            "search_drug",
            "gene_drug_connection",
        ]:
            try:
                resolved = resolve_endpoint_name(gene_api_cfg, name)
                canonical = get_canonical_endpoint_name(name, config=gene_api_cfg)
                print(f"{name} -> resolved={resolved}, canonical={canonical}")
            except Exception as e:
                print(f"{name} -> ERROR: {e}")

        print("\n--- Get endpoint config: search_summary ---")
        endpoint = get_endpoint_config(gene_api_cfg, "search_summary")
        print(endpoint)

        print("\n--- Aliases for search_association ---")
        print(list_aliases_for_endpoint("search_association", config=gene_api_cfg))

    except Exception as e:
        print(f"endpoint_map failed: {e}")
        raise