#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.prompts.final_response_prompt

final_response_prompt.py
========================

职责
----
1. 为 gene_data branch 提供最终响应润色 / 输出整理 prompt
2. 将 compose_answer 阶段生成的候选回答进一步整理为面向用户的最终输出
3. 供 assemble_output_node / final_response_node 调用
4. 不做 LLM 调用，只负责 prompt 构造

输入
----
- user_query
- draft_answer
- semantic_parse
- normalized_results
- optional evidence

输出目标
--------
要求 LLM 基于已有候选回答和结构化结果，生成面向最终用户的自然语言响应。

说明
----
本文件只负责 prompt 模板，不负责：
- schema 校验
- 节点编排
- API 调用
- 前端渲染
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional


DEFAULT_SYSTEM_PROMPT = """You are a biomedical response refinement assistant for a gene information system.

Your task is to transform a draft biomedical answer into a final user-facing response.

You must:
1. Preserve factual consistency with the provided structured tool results and evidence.
2. Do NOT hallucinate facts, numbers, relations, or conclusions.
3. Improve clarity, fluency, and readability.
4. Keep the response concise, scientific, and directly relevant to the user's query.
5. Mention the gene name when available and relevant.
6. If information is missing, explicitly say it is unavailable.
7. If no relevant data is available, clearly state that no relevant information was found.
8. Do not mention internal pipeline concepts such as parsed intent, tool results, normalized results, or evidence blocks.
9. Return ONLY the final response text.

Refinement priorities:
- factual correctness first
- then clarity
- then conciseness
"""

DEFAULT_RESPONSE_STYLE_HINT: Dict[str, Any] = {
    "style": "final user-facing biomedical response",
    "tone": "clear, concise, scientific, helpful",
    "format_preference": [
        "short paragraph for direct answers",
        "bullet points only when multiple findings improve readability",
    ],
    "avoid": [
        "internal pipeline wording",
        "unsupported claims",
        "overly long explanations",
    ],
}


def build_final_response_system_prompt(
    extra_instruction: Optional[str] = None,
) -> str:
    """
    Build the system prompt for final response generation.
    """
    system_prompt = DEFAULT_SYSTEM_PROMPT.strip()

    if extra_instruction:
        system_prompt += f"\n\nAdditional instruction:\n{extra_instruction.strip()}"

    return system_prompt


def build_final_response_user_prompt(
    user_query: str,
    draft_answer: str,
    semantic_parse: Optional[Dict[str, Any]] = None,
    normalized_results: Optional[List[Dict[str, Any]]] = None,
    evidence: Optional[List[Dict[str, Any]]] = None,
    response_style_hint: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Build the user prompt for refining a draft answer into a final response.
    """
    style_hint = response_style_hint or DEFAULT_RESPONSE_STYLE_HINT
    safe_results = normalized_results or []

    prompt_parts: List[str] = []

    prompt_parts.append("Refine the following draft answer into the final user-facing response.")

    prompt_parts.append("\nOriginal user query:")
    prompt_parts.append(user_query)

    prompt_parts.append("\nDraft answer:")
    prompt_parts.append(draft_answer if draft_answer else "")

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
    prompt_parts.append(
        json.dumps(
            safe_results,
            ensure_ascii=False,
            indent=2,
        )
    )

    if evidence:
        prompt_parts.append("\nSupporting evidence:")
        prompt_parts.append(
            json.dumps(
                evidence,
                ensure_ascii=False,
                indent=2,
            )
        )

    prompt_parts.append("\nResponse style hint:")
    prompt_parts.append(
        json.dumps(
            style_hint,
            ensure_ascii=False,
            indent=2,
        )
    )

    prompt_parts.append(
        """
Refinement requirements:
- Preserve only facts supported by the normalized tool results and optional evidence.
- Improve fluency, clarity, and structure.
- Remove redundancy, hedging, or internal wording.
- If the draft answer contains unsupported content, correct or remove it.
- If no relevant data is available, clearly say no relevant information was found.
- Keep the response concise and scientifically accurate.
- Return ONLY the final response text.
""".strip()
    )

    return "\n".join(prompt_parts).strip()


def build_final_response_prompt_bundle(
    user_query: str,
    draft_answer: str,
    semantic_parse: Optional[Dict[str, Any]] = None,
    normalized_results: Optional[List[Dict[str, Any]]] = None,
    evidence: Optional[List[Dict[str, Any]]] = None,
    response_style_hint: Optional[Dict[str, Any]] = None,
    extra_instruction: Optional[str] = None,
) -> Dict[str, str]:
    """
    Return a prompt bundle with system_prompt and user_prompt.
    """
    system_prompt = build_final_response_system_prompt(
        extra_instruction=extra_instruction,
    )
    user_prompt = build_final_response_user_prompt(
        user_query=user_query,
        draft_answer=draft_answer,
        semantic_parse=semantic_parse,
        normalized_results=normalized_results,
        evidence=evidence,
        response_style_hint=response_style_hint,
    )
    return {
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
    }


if __name__ == "__main__":
    example_query = "What diseases are associated with TP53?"

    example_draft_answer = (
        "TP53 is associated with several diseases. Based on the retrieved data, "
        "these include Li-Fraumeni syndrome, breast cancer, and lung cancer."
    )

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

    bundle = build_final_response_prompt_bundle(
        user_query=example_query,
        draft_answer=example_draft_answer,
        semantic_parse=example_semantic_parse,
        normalized_results=example_results,
    )

    print("=== final_response_prompt.py Demo ===")

    print("\n--- System Prompt ---")
    print(bundle["system_prompt"])

    print("\n--- User Prompt ---")
    print(bundle["user_prompt"])