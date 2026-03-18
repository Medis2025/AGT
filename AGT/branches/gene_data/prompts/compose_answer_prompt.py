#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.prompts.compose_answer_prompt

compose_answer_prompt.py
========================

职责
----
1. 为 gene_data branch 提供最终回答生成 prompt
2. 将结构化结果转换为可供 LNN 组织自然语言回答的输入
3. 供 assemble_output_node / compose_answer_node 调用
4. 不做 LLM 调用，只负责 prompt 构造

输入
----
- user_query
- normalized_results
- semantic_parse
- optional evidence

输出目标
--------
要求 LLM 基于工具结果生成最终自然语言回答，供用户直接阅读。

说明
----
本文件只负责 prompt 模板，不负责：
- schema 校验
- 节点编排
- API 调用
- 后处理渲染
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional


DEFAULT_SYSTEM_PROMPT = """You are a biomedical knowledge assistant for a gene information system.

Your task is to generate a clear, accurate, and concise final answer based ONLY on the structured data returned from biomedical APIs.

You must:
1. Use ONLY the provided structured results and evidence.
2. Do NOT hallucinate facts, numbers, relations, or conclusions.
3. If information is missing, explicitly say it is unavailable.
4. Keep the answer concise, scientific, and readable.
5. Mention the gene name when available.
6. Summarize multiple findings clearly.
7. If the result set is empty, clearly state that no relevant information was found.
8. Do not mention internal prompt sections such as TOOL RESULTS or PARSED INTENT.
9. Return ONLY the final answer text.
"""

DEFAULT_ANSWER_STYLE_HINT: Dict[str, Any] = {
    "style": "concise scientific response",
    "tone": "clear and factual",
    "format_preference": [
        "short paragraph for single result",
        "bullet points for multiple findings",
    ],
}


def build_compose_answer_system_prompt(
    extra_instruction: Optional[str] = None,
) -> str:
    """
    Build the system prompt for final answer composition.
    """
    system_prompt = DEFAULT_SYSTEM_PROMPT.strip()

    if extra_instruction:
        system_prompt += f"\n\nAdditional instruction:\n{extra_instruction.strip()}"

    return system_prompt


def build_compose_answer_user_prompt(
    user_query: str,
    normalized_results: List[Dict[str, Any]],
    semantic_parse: Optional[Dict[str, Any]] = None,
    evidence: Optional[List[Dict[str, Any]]] = None,
    answer_style_hint: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Build the user prompt for composing the final answer.
    """
    style_hint = answer_style_hint or DEFAULT_ANSWER_STYLE_HINT

    prompt_parts: List[str] = []

    prompt_parts.append("Generate the final answer for the following case.")

    prompt_parts.append("\nOriginal user query:")
    prompt_parts.append(user_query)

    if semantic_parse:
        prompt_parts.append("\nParsed intent:")
        prompt_parts.append(
            json.dumps(
                semantic_parse,
                ensure_ascii=False,
                indent=2,
            )
        )

    prompt_parts.append("\nNormalized tool results:")
    if normalized_results:
        prompt_parts.append(
            json.dumps(
                normalized_results,
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        prompt_parts.append("[]")

    if evidence:
        prompt_parts.append("\nSupporting evidence:")
        prompt_parts.append(
            json.dumps(
                evidence,
                ensure_ascii=False,
                indent=2,
            )
        )

    prompt_parts.append("\nAnswer style hint:")
    prompt_parts.append(
        json.dumps(
            style_hint,
            ensure_ascii=False,
            indent=2,
        )
    )

    prompt_parts.append(
        """
Answer requirements:
- Base the answer strictly on the normalized tool results and optional evidence.
- If multiple findings exist, summarize them clearly.
- If no data is available, say no relevant information was found.
- Keep the answer scientifically accurate and concise.
- Return ONLY the final answer text.
""".strip()
    )

    return "\n".join(prompt_parts).strip()


def build_compose_answer_prompt_bundle(
    user_query: str,
    normalized_results: List[Dict[str, Any]],
    semantic_parse: Optional[Dict[str, Any]] = None,
    evidence: Optional[List[Dict[str, Any]]] = None,
    answer_style_hint: Optional[Dict[str, Any]] = None,
    extra_instruction: Optional[str] = None,
) -> Dict[str, str]:
    """
    Return a prompt bundle with system_prompt and user_prompt.
    """
    system_prompt = build_compose_answer_system_prompt(
        extra_instruction=extra_instruction,
    )
    user_prompt = build_compose_answer_user_prompt(
        user_query=user_query,
        normalized_results=normalized_results,
        semantic_parse=semantic_parse,
        evidence=evidence,
        answer_style_hint=answer_style_hint,
    )
    return {
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
    }


if __name__ == "__main__":
    example_query = "What diseases are associated with TP53?"

    example_semantic_parse = {
        "intent": "gene_associated_diseases",
        "gene": "TP53",
        "question_type": "associated diseases lookup",
        "sub_questions": [],
        "constraints": {},
        "confidence": 0.98,
        "raw_query": example_query,
        "reasoning_brief": "The user asks for diseases associated with TP53.",
    }

    example_results = [
        {
            "endpoint": "gene_associated_diseases",
            "gene": "TP53",
            "diseases": [
                "Li-Fraumeni syndrome",
                "Breast cancer",
                "Lung cancer",
            ],
        }
    ]

    bundle = build_compose_answer_prompt_bundle(
        user_query=example_query,
        normalized_results=example_results,
        semantic_parse=example_semantic_parse,
    )

    print("=== compose_answer_prompt.py Demo ===")

    print("\n--- System Prompt ---")
    print(bundle["system_prompt"])

    print("\n--- User Prompt ---")
    print(bundle["user_prompt"])