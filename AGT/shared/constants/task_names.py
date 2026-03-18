#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
task_names.py

定义 AGT 系统中的任务类型。
task 通常对应一个 branch 或 workflow 的逻辑步骤。
"""

from enum import Enum


class TaskName(str, Enum):

    # =========================
    # Gene related
    # =========================
    GENE_SEARCH = "gene_search"
    GENE_ALIAS_SEARCH = "gene_alias_search"
    GENE_DETAIL = "gene_detail"

    # =========================
    # Variant related
    # =========================
    VARIANT_SEARCH = "variant_search"
    VARIANT_NORMALIZATION = "variant_normalization"

    # =========================
    # Literature related
    # =========================
    LITERATURE_SEARCH = "literature_search"
    LITERATURE_EVIDENCE = "literature_evidence"

    # =========================
    # Knowledge graph
    # =========================
    GRAPH_QUERY = "graph_query"
    GRAPH_EXPANSION = "graph_expansion"

    # =========================
    # LLM reasoning
    # =========================
    LLM_ROUTING = "llm_routing"
    LLM_REASONING = "llm_reasoning"

    # =========================
    # System
    # =========================
    HEALTH_CHECK = "health_check"

    @classmethod
    def list_values(cls) -> list[str]:
        return [item.value for item in cls]

    @classmethod
    def has_value(cls, value: str) -> bool:
        return value in cls.list_values()


if __name__ == "__main__":

    print("=== TaskName Demo ===")

    print("All tasks:")
    for task in TaskName:
        print(task.value)

    print("\nCheck value:")
    print("gene_search:", TaskName.has_value("gene_search"))
    print("fake_task:", TaskName.has_value("fake_task"))