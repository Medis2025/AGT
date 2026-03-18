#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.prompts.parse_query_prompt

parse_query_prompt.py
=====================

职责
----
1. 为 gene_data branch 提供自然语言 query 解析 prompt
2. 将用户输入转成结构化 JSON
3. 供 llm_parse_query_node 调用
4. 不做 LLM 调用，只负责 prompt 构造

输出目标
--------
要求 LLM 返回严格 JSON，对应字段可供:
- build_plan
- fill_slots
- execute_tools
- answer compose

支持的典型意图
--------------
- gene_summary
- gene_alias_search
- gene_obscure_search
- gene_position
- gene_associated_diseases
- gene_related_phenotypes
- gene_drug_connection
- gene_literature
- gene_lof_score

说明
----
本文件只负责 prompt 模板，不负责：
- schema 校验
- 节点编排
- API 调用
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional


SUPPORTED_INTENTS: List[str] = [
    "gene_summary",
    "gene_alias_search",
    "gene_obscure_search",
    "gene_position",
    "gene_associated_diseases",
    "gene_related_phenotypes",
    "gene_drug_connection",
    "gene_literature",
    "gene_lof_score",
]

DEFAULT_SYSTEM_PROMPT = """You are a biomedical query parsing assistant for a gene information system.

Your task is to convert a user's natural-language query into a single JSON object.

You must:
1. Identify the user's primary intent from the supported intent list.
2. Extract the target gene symbol if present.
3. Infer the question type.
4. Keep the output concise and structured.
5. Return ONLY valid JSON.
6. Do not add markdown, explanation, or code fences.

Supported intents:
- gene_summary
- gene_alias_search
- gene_obscure_search
- gene_position
- gene_associated_diseases
- gene_related_phenotypes
- gene_drug_connection
- gene_literature
- gene_lof_score

Field instructions:
- intent: one supported intent string
- gene: normalized gene symbol if clearly present, otherwise ""
- question_type: short phrase describing the user question
- sub_questions: list of short sub-questions if the query contains multiple asks, otherwise []
- constraints: object for extra requirements such as disease name, phenotype term, drug name, limit, sort_by
- confidence: float between 0 and 1
- raw_query: original user query
- reasoning_brief: one short sentence explaining the parse, but keep it brief

If the user query is ambiguous:
- choose the most likely supported intent
- lower confidence
- preserve ambiguity in reasoning_brief

Return exactly one JSON object.
"""

DEFAULT_JSON_SCHEMA_HINT = {
    "intent": "gene_summary",
    "gene": "TP53",
    "question_type": "brief gene function overview",
    "sub_questions": [],
    "constraints": {},
    "confidence": 0.98,
    "raw_query": "What does TP53 do?",
    "reasoning_brief": "The user asks for a general overview of TP53."
}


def get_supported_intents() -> List[str]:
    """Return supported gene-data intents."""
    return list(SUPPORTED_INTENTS)


def build_parse_query_system_prompt(
    supported_intents: Optional[List[str]] = None,
    extra_instruction: Optional[str] = None,
) -> str:
    """
    Build the system prompt for query parsing.
    """
    intents = supported_intents or SUPPORTED_INTENTS

    system_prompt = f"""You are a biomedical query parsing assistant for a gene information system.

Your task is to convert a user's natural-language query into a single JSON object.

You must:
1. Identify the user's primary intent from the supported intent list.
2. Extract the target gene symbol if present.
3. Infer the question type.
4. Keep the output concise and structured.
5. Return ONLY valid JSON.
6. Do not add markdown, explanation, or code fences.

Supported intents:
{chr(10).join(f"- {x}" for x in intents)}

Field instructions:
- intent: one supported intent string
- gene: normalized gene symbol if clearly present, otherwise ""
- question_type: short phrase describing the user question
- sub_questions: list of short sub-questions if the query contains multiple asks, otherwise []
- constraints: object for extra requirements such as disease name, phenotype term, drug name, limit, sort_by
- confidence: float between 0 and 1
- raw_query: original user query
- reasoning_brief: one short sentence explaining the parse, but keep it brief

If the user query is ambiguous:
- choose the most likely supported intent
- lower confidence
- preserve ambiguity in reasoning_brief

Return exactly one JSON object.
"""

    if extra_instruction:
        system_prompt += f"\nAdditional instruction:\n{extra_instruction.strip()}\n"

    return system_prompt.strip()


def build_parse_query_user_prompt(
    query: str,
    supported_intents: Optional[List[str]] = None,
    examples: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """
    Build the user prompt for parsing one query.
    """
    intents = supported_intents or SUPPORTED_INTENTS
    example_blocks: List[str] = []

    default_examples = [
        {
            "query": "What does TP53 do?",
            "output": {
                "intent": "gene_summary",
                "gene": "TP53",
                "question_type": "brief gene function overview",
                "sub_questions": [],
                "constraints": {},
                "confidence": 0.98,
                "raw_query": "What does TP53 do?",
                "reasoning_brief": "The user asks for a general summary of TP53."
            },
        },
        {
            "query": "What diseases are associated with BRCA1?",
            "output": {
                "intent": "gene_associated_diseases",
                "gene": "BRCA1",
                "question_type": "associated diseases lookup",
                "sub_questions": [],
                "constraints": {},
                "confidence": 0.98,
                "raw_query": "What diseases are associated with BRCA1?",
                "reasoning_brief": "The user asks for diseases associated with BRCA1."
            },
        },
        {
            "query": "Where is EGFR located?",
            "output": {
                "intent": "gene_position",
                "gene": "EGFR",
                "question_type": "gene genomic position lookup",
                "sub_questions": [],
                "constraints": {},
                "confidence": 0.97,
                "raw_query": "Where is EGFR located?",
                "reasoning_brief": "The user asks for the position of EGFR."
            },
        },
        {
            "query": "Find aliases of APOE",
            "output": {
                "intent": "gene_alias_search",
                "gene": "APOE",
                "question_type": "gene alias lookup",
                "sub_questions": [],
                "constraints": {},
                "confidence": 0.97,
                "raw_query": "Find aliases of APOE",
                "reasoning_brief": "The user asks for aliases of APOE."
            },
        },
        {
            "query": "Can you find papers about KRAS?",
            "output": {
                "intent": "gene_literature",
                "gene": "KRAS",
                "question_type": "literature lookup",
                "sub_questions": [],
                "constraints": {},
                "confidence": 0.95,
                "raw_query": "Can you find papers about KRAS?",
                "reasoning_brief": "The user asks for literature related to KRAS."
            },
        },
    ]

    final_examples = examples or default_examples

    for idx, ex in enumerate(final_examples, start=1):
        example_blocks.append(
            f"Example {idx}\n"
            f"Query:\n{ex['query']}\n\n"
            f"Output:\n{json.dumps(ex['output'], ensure_ascii=False, indent=2)}"
        )

    examples_text = "\n\n".join(example_blocks)

    user_prompt = f"""Parse the following user query into one JSON object.

Allowed intents:
{json.dumps(intents, ensure_ascii=False)}

Output requirements:
- Return ONLY valid JSON
- Do not wrap in markdown
- Use empty string "" if gene is unavailable
- Use [] if sub_questions is empty
- Use {{}} if constraints is empty
- confidence must be a float between 0 and 1

Target JSON shape:
{json.dumps(DEFAULT_JSON_SCHEMA_HINT, ensure_ascii=False, indent=2)}

Examples:
{examples_text}

Now parse this query:

{query}
"""

    return user_prompt.strip()


def build_parse_query_prompt_bundle(
    query: str,
    supported_intents: Optional[List[str]] = None,
    extra_instruction: Optional[str] = None,
    examples: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, str]:
    """
    Return a prompt bundle with system_prompt and user_prompt.
    """
    system_prompt = build_parse_query_system_prompt(
        supported_intents=supported_intents,
        extra_instruction=extra_instruction,
    )
    user_prompt = build_parse_query_user_prompt(
        query=query,
        supported_intents=supported_intents,
        examples=examples,
    )
    return {
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
    }


if __name__ == "__main__":
    sample_query = "What diseases and phenotypes are related to TP53?"

    bundle = build_parse_query_prompt_bundle(sample_query)

    print("=== parse_query_prompt.py Demo ===")

    print("\n--- Supported intents ---")
    print(json.dumps(get_supported_intents(), ensure_ascii=False, indent=2))

    print("\n--- System Prompt ---")
    print(bundle["system_prompt"])

    print("\n--- User Prompt ---")
    print(bundle["user_prompt"])