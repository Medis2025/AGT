#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.prompts.slot_filling_prompt

slot_filling_prompt.py
======================

职责
----
1. 为 gene_data branch 提供 slot filling prompt
2. 将 parse_query 的结构化结果进一步补全为可执行参数
3. 供 fill_slots_node / llm_fill_slots_node 调用
4. 不做 LLM 调用，只负责 prompt 构造

输出目标
--------
要求 LLM 返回严格 JSON，对应字段可供:
- execute_tools
- normalize_results
- assemble_output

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
- 最终结果生成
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

INTENT_SLOT_GUIDE: Dict[str, Dict[str, Any]] = {
    "gene_summary": {
        "required_slots": ["gene"],
        "optional_slots": [],
        "tool_name": "gene_summary",
        "description": "Get a concise summary of a gene.",
    },
    "gene_alias_search": {
        "required_slots": ["gene"],
        "optional_slots": ["alias_query"],
        "tool_name": "gene_alias_search",
        "description": "Find aliases or alternative symbols of a gene.",
    },
    "gene_obscure_search": {
        "required_slots": ["gene"],
        "optional_slots": ["fuzzy_query"],
        "tool_name": "gene_obscure_search",
        "description": "Perform fuzzy or obscure gene-name search.",
    },
    "gene_position": {
        "required_slots": ["gene"],
        "optional_slots": [],
        "tool_name": "gene_position",
        "description": "Get genomic location / chromosome position of a gene.",
    },
    "gene_associated_diseases": {
        "required_slots": ["gene"],
        "optional_slots": ["disease_name", "limit", "sort_by"],
        "tool_name": "gene_associated_diseases",
        "description": "Find diseases associated with a gene.",
    },
    "gene_related_phenotypes": {
        "required_slots": ["gene"],
        "optional_slots": ["phenotype_term", "limit", "sort_by"],
        "tool_name": "gene_related_phenotypes",
        "description": "Find phenotypes related to a gene.",
    },
    "gene_drug_connection": {
        "required_slots": ["gene"],
        "optional_slots": ["drug_name", "limit", "sort_by"],
        "tool_name": "gene_drug_connection",
        "description": "Find drug-gene connections.",
    },
    "gene_literature": {
        "required_slots": ["gene"],
        "optional_slots": ["keywords", "limit", "sort_by", "year_from", "year_to"],
        "tool_name": "gene_literature",
        "description": "Find literature related to a gene.",
    },
    "gene_lof_score": {
        "required_slots": ["gene"],
        "optional_slots": [],
        "tool_name": "gene_lof_score",
        "description": "Get loss-of-function related score for a gene.",
    },
}

DEFAULT_SYSTEM_PROMPT = """You are a biomedical slot-filling assistant for a gene information system.

Your task is to transform an already-parsed gene query into one executable JSON object.

You must:
1. Read the raw user query and the parsed query JSON.
2. Determine the most appropriate execution slots for the intent.
3. Fill missing executable parameters when they can be safely inferred.
4. Preserve uncertainty explicitly instead of hallucinating.
5. Return ONLY valid JSON.
6. Do not add markdown, explanation, or code fences.

General rules:
- Keep the original intent unless the parsed intent is clearly invalid.
- gene should be a normalized gene symbol if clearly available; otherwise keep "".
- Put execution-facing parameters inside "filled_slots".
- Put unresolved required fields inside "missing_slots".
- Put non-critical ambiguity in "notes".
- Do not invent disease names, phenotype terms, drug names, years, or limits.
- If a value is absent, prefer empty string "", empty list [], empty object {}, or null where appropriate.
- "ready_for_execution" should be true only if required slots are adequately filled.
- "tool_name" should normally match the supported intent.
- "confidence" is your confidence in the slot filling, between 0 and 1.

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

Output JSON field instructions:
- intent: supported intent string
- tool_name: tool/API name to execute
- gene: normalized gene symbol if available, otherwise ""
- filled_slots: object containing executable arguments
- missing_slots: list of required slot names still missing
- optional_context: object containing non-required context from the query
- ready_for_execution: boolean
- confidence: float between 0 and 1
- raw_query: original user query
- notes: short list of concise notes about ambiguity or assumptions

Return exactly one JSON object.
"""

DEFAULT_JSON_SCHEMA_HINT: Dict[str, Any] = {
    "intent": "gene_associated_diseases",
    "tool_name": "gene_associated_diseases",
    "gene": "TP53",
    "filled_slots": {
        "gene": "TP53",
        "limit": None,
        "sort_by": ""
    },
    "missing_slots": [],
    "optional_context": {},
    "ready_for_execution": True,
    "confidence": 0.97,
    "raw_query": "What diseases are associated with TP53?",
    "notes": []
}


def get_supported_intents() -> List[str]:
    """Return supported gene-data intents."""
    return list(SUPPORTED_INTENTS)


def get_intent_slot_guide() -> Dict[str, Dict[str, Any]]:
    """Return the slot guide for each supported intent."""
    return dict(INTENT_SLOT_GUIDE)


def build_slot_filling_system_prompt(
    supported_intents: Optional[List[str]] = None,
    intent_slot_guide: Optional[Dict[str, Dict[str, Any]]] = None,
    extra_instruction: Optional[str] = None,
) -> str:
    """
    Build the system prompt for slot filling.
    """
    intents = supported_intents or SUPPORTED_INTENTS
    slot_guide = intent_slot_guide or INTENT_SLOT_GUIDE

    slot_lines: List[str] = []
    for intent in intents:
        meta = slot_guide.get(intent, {})
        required_slots = meta.get("required_slots", [])
        optional_slots = meta.get("optional_slots", [])
        tool_name = meta.get("tool_name", intent)
        description = meta.get("description", "")

        slot_lines.append(
            f"- {intent}\n"
            f"  tool_name: {tool_name}\n"
            f"  required_slots: {json.dumps(required_slots, ensure_ascii=False)}\n"
            f"  optional_slots: {json.dumps(optional_slots, ensure_ascii=False)}\n"
            f"  description: {description}"
        )

    system_prompt = f"""You are a biomedical slot-filling assistant for a gene information system.

Your task is to transform an already-parsed gene query into one executable JSON object.

You must:
1. Read the raw user query and the parsed query JSON.
2. Determine the most appropriate execution slots for the intent.
3. Fill missing executable parameters when they can be safely inferred.
4. Preserve uncertainty explicitly instead of hallucinating.
5. Return ONLY valid JSON.
6. Do not add markdown, explanation, or code fences.

General rules:
- Keep the original intent unless the parsed intent is clearly invalid.
- gene should be a normalized gene symbol if clearly available; otherwise keep "".
- Put execution-facing parameters inside "filled_slots".
- Put unresolved required fields inside "missing_slots".
- Put non-critical ambiguity in "notes".
- Do not invent disease names, phenotype terms, drug names, years, or limits.
- If a value is absent, prefer empty string "", empty list [], empty object {{}}, or null where appropriate.
- "ready_for_execution" should be true only if required slots are adequately filled.
- "tool_name" should normally match the supported intent.
- "confidence" is your confidence in the slot filling, between 0 and 1.

Supported intents:
{chr(10).join(f"- {x}" for x in intents)}

Intent slot guide:
{chr(10).join(slot_lines)}

Output JSON field instructions:
- intent: supported intent string
- tool_name: tool/API name to execute
- gene: normalized gene symbol if available, otherwise ""
- filled_slots: object containing executable arguments
- missing_slots: list of required slot names still missing
- optional_context: object containing non-required context from the query
- ready_for_execution: boolean
- confidence: float between 0 and 1
- raw_query: original user query
- notes: short list of concise notes about ambiguity or assumptions

Return exactly one JSON object.
"""

    if extra_instruction:
        system_prompt += f"\nAdditional instruction:\n{extra_instruction.strip()}\n"

    return system_prompt.strip()


def build_slot_filling_user_prompt(
    raw_query: str,
    parsed_query: Dict[str, Any],
    supported_intents: Optional[List[str]] = None,
    intent_slot_guide: Optional[Dict[str, Dict[str, Any]]] = None,
    available_tools: Optional[List[Dict[str, Any]]] = None,
    examples: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """
    Build the user prompt for filling execution slots from a parsed query.
    """
    intents = supported_intents or SUPPORTED_INTENTS
    slot_guide = intent_slot_guide or INTENT_SLOT_GUIDE

    default_examples: List[Dict[str, Any]] = [
        {
            "raw_query": "What diseases are associated with TP53?",
            "parsed_query": {
                "intent": "gene_associated_diseases",
                "gene": "TP53",
                "question_type": "associated diseases lookup",
                "sub_questions": [],
                "constraints": {},
                "confidence": 0.98,
                "raw_query": "What diseases are associated with TP53?",
                "reasoning_brief": "The user asks for diseases associated with TP53."
            },
            "output": {
                "intent": "gene_associated_diseases",
                "tool_name": "gene_associated_diseases",
                "gene": "TP53",
                "filled_slots": {
                    "gene": "TP53",
                    "limit": None,
                    "sort_by": ""
                },
                "missing_slots": [],
                "optional_context": {},
                "ready_for_execution": True,
                "confidence": 0.98,
                "raw_query": "What diseases are associated with TP53?",
                "notes": []
            },
        },
        {
            "raw_query": "Find papers about KRAS in lung cancer after 2020",
            "parsed_query": {
                "intent": "gene_literature",
                "gene": "KRAS",
                "question_type": "literature lookup",
                "sub_questions": [],
                "constraints": {
                    "disease_name": "lung cancer",
                    "year_from": 2020
                },
                "confidence": 0.95,
                "raw_query": "Find papers about KRAS in lung cancer after 2020",
                "reasoning_brief": "The user asks for literature on KRAS with disease and time constraints."
            },
            "output": {
                "intent": "gene_literature",
                "tool_name": "gene_literature",
                "gene": "KRAS",
                "filled_slots": {
                    "gene": "KRAS",
                    "keywords": ["lung cancer"],
                    "year_from": 2020,
                    "year_to": None,
                    "limit": None,
                    "sort_by": ""
                },
                "missing_slots": [],
                "optional_context": {
                    "disease_name": "lung cancer"
                },
                "ready_for_execution": True,
                "confidence": 0.95,
                "raw_query": "Find papers about KRAS in lung cancer after 2020",
                "notes": [
                    "Mapped disease_name into literature keywords."
                ]
            },
        },
        {
            "raw_query": "Where is this gene located?",
            "parsed_query": {
                "intent": "gene_position",
                "gene": "",
                "question_type": "gene genomic position lookup",
                "sub_questions": [],
                "constraints": {},
                "confidence": 0.42,
                "raw_query": "Where is this gene located?",
                "reasoning_brief": "The likely intent is gene position, but the gene is missing."
            },
            "output": {
                "intent": "gene_position",
                "tool_name": "gene_position",
                "gene": "",
                "filled_slots": {},
                "missing_slots": ["gene"],
                "optional_context": {},
                "ready_for_execution": False,
                "confidence": 0.42,
                "raw_query": "Where is this gene located?",
                "notes": [
                    "Required gene symbol is missing."
                ]
            },
        },
        {
            "raw_query": "Find aliases of APOE",
            "parsed_query": {
                "intent": "gene_alias_search",
                "gene": "APOE",
                "question_type": "gene alias lookup",
                "sub_questions": [],
                "constraints": {},
                "confidence": 0.97,
                "raw_query": "Find aliases of APOE",
                "reasoning_brief": "The user asks for aliases of APOE."
            },
            "output": {
                "intent": "gene_alias_search",
                "tool_name": "gene_alias_search",
                "gene": "APOE",
                "filled_slots": {
                    "gene": "APOE",
                    "alias_query": ""
                },
                "missing_slots": [],
                "optional_context": {},
                "ready_for_execution": True,
                "confidence": 0.97,
                "raw_query": "Find aliases of APOE",
                "notes": []
            },
        },
    ]

    final_examples = examples or default_examples

    example_blocks: List[str] = []
    for idx, ex in enumerate(final_examples, start=1):
        example_blocks.append(
            f"Example {idx}\n"
            f"Raw query:\n{ex['raw_query']}\n\n"
            f"Parsed query:\n{json.dumps(ex['parsed_query'], ensure_ascii=False, indent=2)}\n\n"
            f"Output:\n{json.dumps(ex['output'], ensure_ascii=False, indent=2)}"
        )

    examples_text = "\n\n".join(example_blocks)

    available_tools_text = "[]"
    if available_tools is not None:
        available_tools_text = json.dumps(available_tools, ensure_ascii=False, indent=2)

    user_prompt = f"""Fill execution slots for the following parsed gene query.

Allowed intents:
{json.dumps(intents, ensure_ascii=False)}

Intent slot guide:
{json.dumps(slot_guide, ensure_ascii=False, indent=2)}

Available tools:
{available_tools_text}

Output requirements:
- Return ONLY valid JSON
- Do not wrap in markdown
- Keep the original intent unless clearly invalid
- Put executable parameters in "filled_slots"
- Use [] if missing_slots is empty
- Use {{}} if filled_slots or optional_context is empty
- Use "" for unavailable strings
- Use null for unknown optional scalar values when helpful
- ready_for_execution must reflect whether required slots are sufficiently filled
- confidence must be a float between 0 and 1

Target JSON shape:
{json.dumps(DEFAULT_JSON_SCHEMA_HINT, ensure_ascii=False, indent=2)}

Examples:
{examples_text}

Now fill slots for this case.

Raw query:
{raw_query}

Parsed query:
{json.dumps(parsed_query, ensure_ascii=False, indent=2)}
"""

    return user_prompt.strip()


def build_slot_filling_prompt_bundle(
    raw_query: str,
    parsed_query: Dict[str, Any],
    supported_intents: Optional[List[str]] = None,
    intent_slot_guide: Optional[Dict[str, Dict[str, Any]]] = None,
    available_tools: Optional[List[Dict[str, Any]]] = None,
    extra_instruction: Optional[str] = None,
    examples: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, str]:
    """
    Return a prompt bundle with system_prompt and user_prompt.
    """
    system_prompt = build_slot_filling_system_prompt(
        supported_intents=supported_intents,
        intent_slot_guide=intent_slot_guide,
        extra_instruction=extra_instruction,
    )
    user_prompt = build_slot_filling_user_prompt(
        raw_query=raw_query,
        parsed_query=parsed_query,
        supported_intents=supported_intents,
        intent_slot_guide=intent_slot_guide,
        available_tools=available_tools,
        examples=examples,
    )
    return {
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
    }


if __name__ == "__main__":
    sample_raw_query = "Find papers about KRAS in colorectal cancer after 2018"
    sample_parsed_query = {
        "intent": "gene_literature",
        "gene": "KRAS",
        "question_type": "literature lookup",
        "sub_questions": [],
        "constraints": {
            "disease_name": "colorectal cancer",
            "year_from": 2018
        },
        "confidence": 0.95,
        "raw_query": sample_raw_query,
        "reasoning_brief": "The user asks for KRAS literature with disease and year constraints."
    }

    bundle = build_slot_filling_prompt_bundle(
        raw_query=sample_raw_query,
        parsed_query=sample_parsed_query,
    )

    print("=== slot_filling_prompt.py Demo ===")

    print("\n--- Supported intents ---")
    print(json.dumps(get_supported_intents(), ensure_ascii=False, indent=2))

    print("\n--- Intent slot guide ---")
    print(json.dumps(get_intent_slot_guide(), ensure_ascii=False, indent=2))

    print("\n--- System Prompt ---")
    print(bundle["system_prompt"])

    print("\n--- User Prompt ---")
    print(bundle["user_prompt"])