#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.tools.registry

registry.py
===========

职责
----
1. 统一管理 gene_data branch 的 task / tool -> endpoint 映射
2. 兼容当前工程中不同阶段使用过的多套命名
3. 为 execute_tools_node / executors 提供稳定查询接口
4. 提供 debug / listing / reverse lookup 能力
5. 明确区分：
   - canonical task name
   - requested endpoint alias
   - actual endpoint name in gene_api.yaml

设计原则
--------
- 语义任务名（推荐）:
    gene.search
    gene.alias
    gene.position
    gene.summary
    gene.pubmed
    gene.disease
    gene.phenotype
    gene.lof_score
    gene.drug
    gene.evidence

- registry 中的 endpoint_name 字段表示：
    “registry 推荐使用的 endpoint alias”
    而不是必须等于 gene_api.yaml 中真实 key

- 实际调用 gene_api.yaml 中真实 endpoint key 的工作，
  由 endpoint_map.resolve_endpoint_name(...) 负责最终解析

推荐调用
--------
from AGT.branches.gene_data.tools.registry import get_endpoint_for_task

endpoint = get_endpoint_for_task("gene.alias")
# -> "search_alias"

后续再通过 endpoint_map:
resolve_endpoint_name(gene_api_cfg, "search_alias")
# -> "gene_alias_search"
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple


# ----------------------------------------------------------------------
# Canonical task spec
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class ToolRegistryItem:
    """
    One canonical registry item.

    canonical_task_name:
        推荐使用的任务语义名

    endpoint_name:
        registry 推荐返回的 endpoint alias
        例如:
            search_alias
            search_association
            search_evidence

    aliases:
        历史命名 / planner / old tool names / endpoint-like names
    """

    canonical_task_name: str
    endpoint_name: str
    aliases: Tuple[str, ...] = ()
    description: str = ""
    actual_endpoint_candidates: Tuple[str, ...] = ()


# ----------------------------------------------------------------------
# Canonical registry table
# ----------------------------------------------------------------------
# endpoint_name:
#   registry-level recommended alias
#
# actual_endpoint_candidates:
#   likely actual endpoint keys in gene_api.yaml
#
# 注意：
#   actual_endpoint_candidates 必须保持“唯一归属”，避免 reverse lookup 冲突
# ----------------------------------------------------------------------
_CANONICAL_ITEMS: List[ToolRegistryItem] = [
    ToolRegistryItem(
        canonical_task_name="gene.search",
        endpoint_name="search_gene",
        aliases=(
            "gene_search_tool",
            "generic_gene_search",
            "gene_search",
            "search_gene",
            "gene_obscure_search",
        ),
        description="Generic gene lookup",
        actual_endpoint_candidates=(
            "gene_obscure_search",
        ),
    ),
    ToolRegistryItem(
        canonical_task_name="gene.alias",
        endpoint_name="search_alias",
        aliases=(
            "gene_alias_search_tool",
            "gene_alias_search",
            "alias_search",
            "gene_alias",
            "search_alias",
        ),
        description="Search gene aliases / synonyms",
        actual_endpoint_candidates=(
            "gene_alias_search",
        ),
    ),
    ToolRegistryItem(
        canonical_task_name="gene.position",
        endpoint_name="search_position",
        aliases=(
            "gene_position_tool",
            "gene_position_search",
            "gene_position",
            "search_position",
        ),
        description="Search gene genomic position",
        actual_endpoint_candidates=(
            "gene_position",
        ),
    ),
    ToolRegistryItem(
        canonical_task_name="gene.summary",
        endpoint_name="search_summary",
        aliases=(
            "gene_summary_tool",
            "gene_summary_search",
            "gene_summary",
            "search_summary",
        ),
        description="Search gene summary / description",
        actual_endpoint_candidates=(
            "gene_summary",
        ),
    ),
    ToolRegistryItem(
        canonical_task_name="gene.pubmed",
        endpoint_name="search_pubmed",
        aliases=(
            "gene_pubmed_tool",
            "gene_pubmed_search",
            "pubmed_search",
            "gene_pubmed",
            "search_pubmed",
            "gene_literature",
        ),
        description="Search literature / pubmed related to gene",
        actual_endpoint_candidates=(
            "gene_literature",
        ),
    ),
    ToolRegistryItem(
        canonical_task_name="gene.disease",
        endpoint_name="search_association",
        aliases=(
            "gene_disease_association_tool",
            "gene_disease_search",
            "gene_disease_association_search",
            "disease_association",
            "gene_disease",
            "search_association",
            "search_disease_association",
            "gene_associated_diseases",
        ),
        description="Search gene-disease associations",
        actual_endpoint_candidates=(
            "gene_associated_diseases",
        ),
    ),
    ToolRegistryItem(
        canonical_task_name="gene.phenotype",
        endpoint_name="search_phenotype",
        aliases=(
            "gene_phenotype_tool",
            "gene_phenotype_search",
            "gene_phenotype",
            "search_phenotype",
            "gene_related_phenotypes",
        ),
        description="Search gene-phenotype associations",
        actual_endpoint_candidates=(
            "gene_related_phenotypes",
        ),
    ),
    ToolRegistryItem(
        canonical_task_name="gene.lof_score",
        endpoint_name="search_lof_score",
        aliases=(
            "gene_lof_score_tool",
            "gene_lof_score_search",
            "lof_score_search",
            "gene_lof_score",
            "search_lof_score",
        ),
        description="Search loss-of-function score",
        actual_endpoint_candidates=(
            "gene_lof_score",
        ),
    ),
    ToolRegistryItem(
        canonical_task_name="gene.drug",
        endpoint_name="search_drug",
        aliases=(
            "gene_drug_tool",
            "gene_drug_search",
            "drug_search",
            "gene_drug",
            "search_drug",
            "search_drug_connection",
            "gene_drug_connection",
        ),
        description="Search gene-drug relations",
        actual_endpoint_candidates=(
            "gene_drug_connection",
        ),
    ),
    ToolRegistryItem(
        canonical_task_name="gene.evidence",
        endpoint_name="search_evidence",
        aliases=(
            "gene_evidence_search_tool",
            "gene_evidence_search",
            "evidence_search",
            "gene_evidence",
            "search_evidence",
        ),
        description="Search evidence supporting gene-related findings",
        actual_endpoint_candidates=(),
    ),
]


# ----------------------------------------------------------------------
# Internal indexes
# ----------------------------------------------------------------------
_ALIAS_TO_CANONICAL: Dict[str, str] = {}
_CANONICAL_TO_ITEM: Dict[str, ToolRegistryItem] = {}
_ENDPOINT_TO_CANONICAL: Dict[str, str] = {}
_ACTUAL_ENDPOINT_TO_CANONICAL: Dict[str, str] = {}


def _normalize_name(name: str) -> str:
    """
    Normalize lookup key.

    Rules:
    - strip spaces
    - lowercase
    """
    if not isinstance(name, str):
        raise TypeError(f"name must be str, got {type(name).__name__}")
    normalized = name.strip().lower()
    if not normalized:
        raise ValueError("name cannot be empty")
    return normalized


def _build_indexes() -> None:
    """
    Build internal indexes once.
    """
    if _CANONICAL_TO_ITEM:
        return

    for item in _CANONICAL_ITEMS:
        canonical = _normalize_name(item.canonical_task_name)
        endpoint = _normalize_name(item.endpoint_name)

        if canonical in _CANONICAL_TO_ITEM:
            raise ValueError(f"Duplicate canonical task name: {item.canonical_task_name}")

        _CANONICAL_TO_ITEM[canonical] = item

        if endpoint in _ENDPOINT_TO_CANONICAL:
            raise ValueError(f"Duplicate endpoint name: {item.endpoint_name}")
        _ENDPOINT_TO_CANONICAL[endpoint] = canonical

        all_aliases = {
            canonical,
            endpoint,
            *(_normalize_name(x) for x in item.aliases),
        }

        for alias in all_aliases:
            if alias in _ALIAS_TO_CANONICAL and _ALIAS_TO_CANONICAL[alias] != canonical:
                raise ValueError(
                    f"Alias collision: {alias!r} maps to both "
                    f"{_ALIAS_TO_CANONICAL[alias]!r} and {canonical!r}"
                )
            _ALIAS_TO_CANONICAL[alias] = canonical

        for actual_endpoint in item.actual_endpoint_candidates:
            actual_norm = _normalize_name(actual_endpoint)
            if (
                actual_norm in _ACTUAL_ENDPOINT_TO_CANONICAL
                and _ACTUAL_ENDPOINT_TO_CANONICAL[actual_norm] != canonical
            ):
                raise ValueError(
                    f"Actual endpoint collision: {actual_endpoint!r} maps to both "
                    f"{_ACTUAL_ENDPOINT_TO_CANONICAL[actual_norm]!r} and {canonical!r}"
                )
            _ACTUAL_ENDPOINT_TO_CANONICAL[actual_norm] = canonical

            if (
                actual_norm in _ALIAS_TO_CANONICAL
                and _ALIAS_TO_CANONICAL[actual_norm] != canonical
            ):
                raise ValueError(
                    f"Alias collision: actual endpoint {actual_endpoint!r} maps to both "
                    f"{_ALIAS_TO_CANONICAL[actual_norm]!r} and {canonical!r}"
                )
            _ALIAS_TO_CANONICAL[actual_norm] = canonical


_build_indexes()


# ----------------------------------------------------------------------
# Public query API
# ----------------------------------------------------------------------
def resolve_task_name(name: str) -> str:
    """
    Resolve any supported alias/name to canonical task name.

    Example:
        resolve_task_name("gene_alias_search_tool") -> "gene.alias"
        resolve_task_name("search_alias") -> "gene.alias"
        resolve_task_name("gene.alias") -> "gene.alias"
        resolve_task_name("gene_alias_search") -> "gene.alias"
    """
    key = _normalize_name(name)

    if key not in _ALIAS_TO_CANONICAL:
        raise KeyError(f"Unknown task/tool/endpoint name: {name}")

    return _ALIAS_TO_CANONICAL[key]


def get_registry_item(name: str) -> ToolRegistryItem:
    """
    Resolve alias and return registry item.
    """
    canonical = resolve_task_name(name)
    return _CANONICAL_TO_ITEM[canonical]


def get_endpoint_for_task(task_name: str) -> str:
    """
    Resolve task/tool name to registry endpoint alias.

    Returns:
        registry-level endpoint alias such as:
        - search_alias
        - search_association
        - search_evidence
    """
    item = get_registry_item(task_name)
    return item.endpoint_name


def get_actual_endpoint_candidates(name: str) -> List[str]:
    """
    Return likely actual endpoint keys in gene_api.yaml for a task.
    """
    item = get_registry_item(name)
    return list(item.actual_endpoint_candidates)


def get_canonical_task_name(name: str) -> str:
    """
    Alias of resolve_task_name for readability.
    """
    return resolve_task_name(name)


def get_all_registry_items() -> List[ToolRegistryItem]:
    """
    Return all canonical registry items.
    """
    return list(_CANONICAL_ITEMS)


def list_tasks() -> List[str]:
    """
    List canonical task names only.
    """
    return [item.canonical_task_name for item in _CANONICAL_ITEMS]


def list_endpoints() -> List[str]:
    """
    List registry endpoint aliases only.
    """
    return [item.endpoint_name for item in _CANONICAL_ITEMS]


def list_actual_endpoints() -> List[str]:
    """
    List all actual gene_api.yaml endpoint candidates known to registry.
    """
    return sorted(_ACTUAL_ENDPOINT_TO_CANONICAL.keys())


def list_aliases_for_task(name: str) -> List[str]:
    """
    List aliases for one canonical/alias task.
    """
    item = get_registry_item(name)
    aliases = sorted(
        {
            item.canonical_task_name,
            item.endpoint_name,
            *item.aliases,
            *item.actual_endpoint_candidates,
        }
    )
    return aliases


def has_task(name: Optional[str]) -> bool:
    """
    Check whether a task/tool/endpoint name is supported.
    """
    if not name or not isinstance(name, str):
        return False

    try:
        key = _normalize_name(name)
    except Exception:
        return False

    return key in _ALIAS_TO_CANONICAL


def find_task_by_endpoint(endpoint_name: str) -> str:
    """
    Reverse lookup endpoint -> canonical task name.

    Supports:
    - registry endpoint alias
    - actual endpoint candidate
    """
    key = _normalize_name(endpoint_name)

    if key in _ENDPOINT_TO_CANONICAL:
        return _ENDPOINT_TO_CANONICAL[key]

    if key in _ACTUAL_ENDPOINT_TO_CANONICAL:
        return _ACTUAL_ENDPOINT_TO_CANONICAL[key]

    raise KeyError(f"Unknown endpoint name: {endpoint_name}")


def export_registry_dict() -> Dict[str, Dict[str, Any]]:
    """
    Export registry as printable dict.
    """
    exported: Dict[str, Dict[str, Any]] = {}
    for item in _CANONICAL_ITEMS:
        exported[item.canonical_task_name] = {
            "endpoint_name": item.endpoint_name,
            "aliases": list(item.aliases),
            "actual_endpoint_candidates": list(item.actual_endpoint_candidates),
            "description": item.description,
        }
    return exported


# ----------------------------------------------------------------------
# Backward-compatible legacy mapping view
# ----------------------------------------------------------------------
TASK_ENDPOINT_REGISTRY: Dict[str, str] = {
    alias: _CANONICAL_TO_ITEM[canonical].endpoint_name
    for alias, canonical in _ALIAS_TO_CANONICAL.items()
}


# ----------------------------------------------------------------------
# Demo
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Gene Data Registry Demo ===")

    print("\n--- Canonical Tasks ---")
    for task in list_tasks():
        print("-", task)

    print("\n--- Registry Endpoint Aliases ---")
    for endpoint in list_endpoints():
        print("-", endpoint)

    print("\n--- Actual Endpoint Candidates ---")
    for endpoint in list_actual_endpoints():
        print("-", endpoint)

    print("\n--- Resolve Examples ---")
    samples = [
        "gene.alias",
        "gene_alias_search_tool",
        "search_alias",
        "gene_alias_search",
        "gene.search",
        "gene_search_tool",
        "search_gene",
        "gene_obscure_search",
        "gene.summary",
        "gene_summary",
        "gene_evidence_search_tool",
        "search_evidence",
        "gene_literature",
    ]

    for s in samples:
        try:
            print(
                f"{s!r} -> canonical={get_canonical_task_name(s)!r}, "
                f"endpoint_alias={get_endpoint_for_task(s)!r}, "
                f"actual_candidates={get_actual_endpoint_candidates(s)!r}"
            )
        except Exception as exc:
            print(f"{s!r} -> ERROR: {exc}")

    print("\n--- Registry Export ---")
    for k, v in export_registry_dict().items():
        print(k, "=>", v)

    print("\n--- Example item as dict ---")
    print(asdict(get_registry_item("gene_alias_search_tool")))