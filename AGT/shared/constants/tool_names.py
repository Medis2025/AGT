#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
tool_names.py

定义 AGT 中所有工具的名称。
tool 通常对应一个 API / service / model。
"""

from enum import Enum


class ToolName(str, Enum):

    # =========================
    # Gene APIs
    # =========================
    GENE_OBSCURE_SEARCH_API = "gene_obscure_search_api"
    GENE_ALIAS_SEARCH_API = "gene_alias_search_api"
    GENE_DETAIL_API = "gene_detail_api"

    # =========================
    # Literature APIs
    # =========================
    PUBMED_API = "pubmed_api"
    EUROPE_PMC_API = "europe_pmc_api"

    # =========================
    # Knowledge graph
    # =========================
    GRAPH_DB = "graph_db"

    # =========================
    # LLM
    # =========================
    LOCAL_LLM = "local_llm"
    REMOTE_LLM = "remote_llm"

    # =========================
    # Embedding / rerank
    # =========================
    EMBEDDING_MODEL = "embedding_model"
    RERANK_MODEL = "rerank_model"

    @classmethod
    def list_values(cls) -> list[str]:
        return [item.value for item in cls]

    @classmethod
    def has_value(cls, value: str) -> bool:
        return value in cls.list_values()


if __name__ == "__main__":

    print("=== ToolName Demo ===")

    print("All tools:")
    for tool in ToolName:
        print(tool.value)

    print("\nCheck value:")
    print("pubmed_api:", ToolName.has_value("pubmed_api"))
    print("fake_tool:", ToolName.has_value("fake_tool"))