#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.prompts

prompts package
===============

职责
----
1. 集中管理 gene_data branch 的所有 LLM prompt builder
2. 提供统一的 import 接口供 nodes / runtime 使用
3. 每个 prompt 文件只负责 prompt 构造，不负责 LLM 调用

包含模块
--------
- parse_query_prompt
- slot_filling_prompt
- compose_answer_prompt
- final_response_prompt
"""

# ---------------------------------------------------------------------
# Parse Query Prompt
# ---------------------------------------------------------------------

from .parse_query_prompt import (
    get_supported_intents,
    build_parse_query_system_prompt,
    build_parse_query_user_prompt,
    build_parse_query_prompt_bundle,
)

# ---------------------------------------------------------------------
# Slot Filling Prompt
# ---------------------------------------------------------------------

from .slot_filling_prompt import (
    get_intent_slot_guide,
    build_slot_filling_system_prompt,
    build_slot_filling_user_prompt,
    build_slot_filling_prompt_bundle,
)

# ---------------------------------------------------------------------
# Compose Answer Prompt
# ---------------------------------------------------------------------

from .compose_answer_prompt import (
    build_compose_answer_system_prompt,
    build_compose_answer_user_prompt,
    build_compose_answer_prompt_bundle,
)

# ---------------------------------------------------------------------
# Final Response Prompt
# ---------------------------------------------------------------------

from .final_response_prompt import (
    build_final_response_system_prompt,
    build_final_response_user_prompt,
    build_final_response_prompt_bundle,
)

# ---------------------------------------------------------------------
# Export API
# ---------------------------------------------------------------------

__all__ = [
    # parse_query_prompt
    "get_supported_intents",
    "build_parse_query_system_prompt",
    "build_parse_query_user_prompt",
    "build_parse_query_prompt_bundle",

    # slot_filling_prompt
    "get_intent_slot_guide",
    "build_slot_filling_system_prompt",
    "build_slot_filling_user_prompt",
    "build_slot_filling_prompt_bundle",

    # compose_answer_prompt
    "build_compose_answer_system_prompt",
    "build_compose_answer_user_prompt",
    "build_compose_answer_prompt_bundle",

    # final_response_prompt
    "build_final_response_system_prompt",
    "build_final_response_user_prompt",
    "build_final_response_prompt_bundle",
]


