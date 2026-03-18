#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT gene_data branch - nodes package

This package exposes all node classes used by the gene_data branch runtime.

Included groups
---------------
1. Core pipeline nodes
2. Optional / enhanced nodes
3. Helper registry for dynamic runtime loading

设计说明
--------
- 保持 runtime 主链 registry 稳定
- 新增 enhanced / validation nodes 时，优先放入 OPTIONAL_NODE_REGISTRY
- 允许上层 runtime / router 通过 registry 动态取 node class
- 尽量保持 public import API 稳定，避免连锁修改
"""

# ----------------------------------------------------------------------
# Core pipeline nodes
# ----------------------------------------------------------------------

from .receive_request_node import ReceiveRequestNode
from .parse_query_node import ParseQueryNode
from .build_plan_node import BuildPlanNode
from .fill_slots_node import FillSlotsNode
from .execute_tools_node import ExecuteToolsNode
from .normalize_results_node import NormalizeResultsNode
from .assemble_output_node import AssembleOutputNode

# ----------------------------------------------------------------------
# Optional / enhanced nodes
# ----------------------------------------------------------------------

from .llm_parse_query_node import LLMParseQueryNode
from .build_evidence_index_node import BuildEvidenceIndexNode
from .validate_citation_node import ValidateCitationNode

# ----------------------------------------------------------------------
# Node registries
# ----------------------------------------------------------------------

CORE_NODE_REGISTRY = {
    "receive_request": ReceiveRequestNode,
    "parse_query": ParseQueryNode,
    "build_plan": BuildPlanNode,
    "fill_slots": FillSlotsNode,
    "execute_tools": ExecuteToolsNode,
    "normalize_results": NormalizeResultsNode,
    "assemble_output": AssembleOutputNode,
}

OPTIONAL_NODE_REGISTRY = {
    "llm_parse_query": LLMParseQueryNode,
    "build_evidence_index": BuildEvidenceIndexNode,
    "validate_citation": ValidateCitationNode,
}

NODE_REGISTRY = {
    **CORE_NODE_REGISTRY,
    **OPTIONAL_NODE_REGISTRY,
}

# ----------------------------------------------------------------------
# Export list
# ----------------------------------------------------------------------

__all__ = [
    # Node classes
    "ReceiveRequestNode",
    "ParseQueryNode",
    "BuildPlanNode",
    "FillSlotsNode",
    "ExecuteToolsNode",
    "NormalizeResultsNode",
    "AssembleOutputNode",
    "LLMParseQueryNode",
    "BuildEvidenceIndexNode",
    "ValidateCitationNode",

    # Registry objects
    "NODE_REGISTRY",
    "CORE_NODE_REGISTRY",
    "OPTIONAL_NODE_REGISTRY",

    # Helper functions
    "get_node_class",
    "has_node",
    "list_node_names",
    "get_core_node_names",
    "get_optional_node_names",
]

# ----------------------------------------------------------------------
# Registry helpers
# ----------------------------------------------------------------------

def get_node_class(node_name: str):
    """
    Return node class by registry name.

    Example
    -------
    node_cls = get_node_class("parse_query")
    """
    if not node_name:
        return None

    name = str(node_name).strip().lower()
    return NODE_REGISTRY.get(name)


def has_node(node_name: str) -> bool:
    """
    Whether a node exists in the registry.
    """
    return get_node_class(node_name) is not None


def list_node_names() -> list:
    """
    Return all registered node names (sorted).
    """
    return sorted(NODE_REGISTRY.keys())


def get_core_node_names() -> list:
    """
    Return all core pipeline node names (sorted).
    """
    return sorted(CORE_NODE_REGISTRY.keys())


def get_optional_node_names() -> list:
    """
    Return all optional / enhanced node names (sorted).
    """
    return sorted(OPTIONAL_NODE_REGISTRY.keys())


