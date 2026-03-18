#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.tools package exports

职责
----
统一导出 gene_data branch tools 层的公共接口，供：
- runtime
- nodes.execute_tools_node
- scripts / tests
- branch 内其他模块

导出内容
--------
1. API client
2. executor
3. registry query helpers
4. endpoint map helpers
5. payload builder

说明
----
- 这里优先导出“稳定公共接口”
- 不导出内部私有函数
- 尽量兼容当前工程已经使用过的调用方式
- build_payload 已支持 endpoint-aware payload patch
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Client / Executor
# ----------------------------------------------------------------------
from .gene_api_client import GeneAPIClient
from .executors import GeneToolExecutor

# ----------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------
from .registry import (
    TASK_ENDPOINT_REGISTRY,
    ToolRegistryItem,
    export_registry_dict,
    find_task_by_endpoint,
    get_actual_endpoint_candidates,
    get_all_registry_items,
    get_canonical_task_name,
    get_endpoint_for_task,
    get_registry_item,
    has_task,
    list_actual_endpoints,
    list_aliases_for_task,
    list_endpoints,
    list_tasks,
    resolve_task_name,
)

# ----------------------------------------------------------------------
# Endpoint Map
# ----------------------------------------------------------------------
from .endpoint_map import (
    get_all_endpoints,
    get_canonical_endpoint_name,
    get_configured_endpoint_aliases,
    get_effective_canonical_aliases,
    get_endpoint_config,
    has_endpoint,
    list_aliases_for_endpoint,
    list_canonical_endpoint_names,
    list_endpoint_names,
    resolve_endpoint_name,
)

# ----------------------------------------------------------------------
# Payload Builder
# ----------------------------------------------------------------------
from .payload_builders import build_payload

__all__ = [
    # ------------------------------------------------------------------
    # client / executor
    # ------------------------------------------------------------------
    "GeneAPIClient",
    "GeneToolExecutor",

    # ------------------------------------------------------------------
    # registry
    # ------------------------------------------------------------------
    "TASK_ENDPOINT_REGISTRY",
    "ToolRegistryItem",
    "resolve_task_name",
    "get_registry_item",
    "get_endpoint_for_task",
    "get_actual_endpoint_candidates",
    "get_canonical_task_name",
    "get_all_registry_items",
    "list_tasks",
    "list_endpoints",
    "list_actual_endpoints",
    "list_aliases_for_task",
    "has_task",
    "find_task_by_endpoint",
    "export_registry_dict",

    # ------------------------------------------------------------------
    # endpoint map
    # ------------------------------------------------------------------
    "get_all_endpoints",
    "get_configured_endpoint_aliases",
    "get_effective_canonical_aliases",
    "list_endpoint_names",
    "has_endpoint",
    "resolve_endpoint_name",
    "get_endpoint_config",
    "get_canonical_endpoint_name",
    "list_canonical_endpoint_names",
    "list_aliases_for_endpoint",

    # ------------------------------------------------------------------
    # payload
    # ------------------------------------------------------------------
    "build_payload",
]