#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.schemas.llm_parse_schema

llm_parse_schema.py
===================

职责
----
1. 定义 gene_data branch 中 LLM query parsing 的标准输出结构
2. 为 llm_parse_query_node 提供统一 schema
3. 提供:
   - dataclass schema
   - from_dict / to_dict
   - basic normalization
   - validation
   - fallback construction

设计目标
--------
- 轻量
- 无额外第三方依赖
- 适合 runtime / node / tests 直接复用
- 兼容 LLM 输出不稳定的情况

标准字段
--------
- intent: 主意图
- gene: 基因符号
- question_type: 问题类型简述
- sub_questions: 多问题拆分
- constraints: 额外约束
- confidence: 置信度
- raw_query: 原始用户问题
- reasoning_brief: 简短解析说明
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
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

DEFAULT_INTENT = "gene_summary"


class LLMParseSchemaError(Exception):
    """Base exception for llm_parse_schema."""


class LLMParseValidationError(LLMParseSchemaError):
    """Raised when llm parse result validation fails."""


@dataclass
class LLMParseResult:
    """
    Standard parsed query schema for gene_data LLM path.
    """
    intent: str = DEFAULT_INTENT
    gene: str = ""
    question_type: str = ""
    sub_questions: List[str] = field(default_factory=list)
    constraints: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    raw_query: str = ""
    reasoning_brief: str = ""

    def normalize(self) -> "LLMParseResult":
        """
        Normalize field values in place.
        """
        self.intent = normalize_intent(self.intent)
        self.gene = normalize_gene(self.gene)
        self.question_type = normalize_text(self.question_type)
        self.sub_questions = normalize_sub_questions(self.sub_questions)
        self.constraints = normalize_constraints(self.constraints)
        self.confidence = normalize_confidence(self.confidence)
        self.raw_query = normalize_text(self.raw_query)
        self.reasoning_brief = normalize_text(self.reasoning_brief)
        return self

    def validate(self, strict_intent: bool = False) -> "LLMParseResult":
        """
        Validate normalized result.

        Parameters
        ----------
        strict_intent:
            True  -> unknown intent raises error
            False -> unknown intent allowed but should be avoided
        """
        if not isinstance(self.intent, str) or not self.intent:
            raise LLMParseValidationError("intent must be a non-empty string")

        if strict_intent and self.intent not in SUPPORTED_INTENTS:
            raise LLMParseValidationError(
                f"intent '{self.intent}' is not in supported intents: {SUPPORTED_INTENTS}"
            )

        if not isinstance(self.gene, str):
            raise LLMParseValidationError("gene must be a string")

        if not isinstance(self.question_type, str):
            raise LLMParseValidationError("question_type must be a string")

        if not isinstance(self.sub_questions, list):
            raise LLMParseValidationError("sub_questions must be a list")

        if not all(isinstance(x, str) for x in self.sub_questions):
            raise LLMParseValidationError("all items in sub_questions must be strings")

        if not isinstance(self.constraints, dict):
            raise LLMParseValidationError("constraints must be a dict")

        if not isinstance(self.confidence, (int, float)):
            raise LLMParseValidationError("confidence must be a numeric value")

        if self.confidence < 0.0 or self.confidence > 1.0:
            raise LLMParseValidationError("confidence must be within [0.0, 1.0]")

        if not isinstance(self.raw_query, str):
            raise LLMParseValidationError("raw_query must be a string")

        if not isinstance(self.reasoning_brief, str):
            raise LLMParseValidationError("reasoning_brief must be a string")

        return self

    def to_dict(self) -> Dict[str, Any]:
        """Convert schema to dict."""
        return asdict(self)

    def to_pretty_json(self) -> str:
        """Convert schema to pretty JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        *,
        normalize: bool = True,
        validate: bool = True,
        strict_intent: bool = False,
    ) -> "LLMParseResult":
        """
        Build schema from a dict.
        """
        if not isinstance(data, dict):
            raise LLMParseValidationError(
                f"from_dict expects dict, got: {type(data).__name__}"
            )

        obj = cls(
            intent=data.get("intent", DEFAULT_INTENT),
            gene=data.get("gene", ""),
            question_type=data.get("question_type", ""),
            sub_questions=data.get("sub_questions", []),
            constraints=data.get("constraints", {}),
            confidence=data.get("confidence", 0.0),
            raw_query=data.get("raw_query", ""),
            reasoning_brief=data.get("reasoning_brief", ""),
        )

        if normalize:
            obj.normalize()

        if validate:
            obj.validate(strict_intent=strict_intent)

        return obj

    @classmethod
    def from_query(
        cls,
        raw_query: str,
        *,
        intent: str = DEFAULT_INTENT,
        gene: str = "",
        question_type: str = "",
        confidence: float = 0.0,
        reasoning_brief: str = "",
    ) -> "LLMParseResult":
        """
        Fallback constructor when LLM parse is unavailable or partial.
        """
        obj = cls(
            intent=intent,
            gene=gene,
            question_type=question_type,
            sub_questions=[],
            constraints={},
            confidence=confidence,
            raw_query=raw_query,
            reasoning_brief=reasoning_brief,
        )
        obj.normalize().validate(strict_intent=False)
        return obj

    @classmethod
    def empty(cls, raw_query: str = "") -> "LLMParseResult":
        """
        Create an empty/fallback parse result.
        """
        return cls.from_query(
            raw_query=raw_query,
            intent=DEFAULT_INTENT,
            gene="",
            question_type="",
            confidence=0.0,
            reasoning_brief="Fallback empty parse result.",
        )


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def get_supported_intents() -> List[str]:
    """Return supported intents."""
    return list(SUPPORTED_INTENTS)


def normalize_text(value: Any) -> str:
    """Normalize arbitrary input to stripped string."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def normalize_intent(intent: Any) -> str:
    """
    Normalize intent string.

    Notes
    -----
    不在这里强制映射未知 intent，只做基础规范化。
    """
    normalized = normalize_text(intent).lower().replace(" ", "_")
    return normalized or DEFAULT_INTENT


def normalize_gene(gene: Any) -> str:
    """
    Normalize gene symbol.

    简化规则：
    - 去空格
    - 默认大写
    """
    normalized = normalize_text(gene).replace(" ", "")
    return normalized.upper()


def normalize_sub_questions(value: Any) -> List[str]:
    """
    Normalize sub_questions to list[str].
    """
    if value is None:
        return []

    if isinstance(value, list):
        result: List[str] = []
        for item in value:
            text = normalize_text(item)
            if text:
                result.append(text)
        return result

    text = normalize_text(value)
    if not text:
        return []
    return [text]


def normalize_constraints(value: Any) -> Dict[str, Any]:
    """
    Normalize constraints to dict.
    """
    if value is None:
        return {}

    if isinstance(value, dict):
        return value

    # 若 LLM 错误返回字符串，则包一层，避免 runtime 直接炸
    return {"_raw_constraints": value}


def normalize_confidence(value: Any) -> float:
    """
    Normalize confidence to float within [0, 1].
    """
    if value is None:
        return 0.0

    try:
        conf = float(value)
    except Exception:
        return 0.0

    if conf < 0.0:
        return 0.0
    if conf > 1.0:
        return 1.0
    return conf


def validate_llm_parse_dict(
    data: Dict[str, Any],
    *,
    strict_intent: bool = False,
) -> Dict[str, Any]:
    """
    Validate a dict and return normalized dict.
    """
    return LLMParseResult.from_dict(
        data,
        normalize=True,
        validate=True,
        strict_intent=strict_intent,
    ).to_dict()


def make_fallback_parse_result(
    raw_query: str,
    *,
    intent: str = DEFAULT_INTENT,
    gene: str = "",
    question_type: str = "",
    confidence: float = 0.0,
    reasoning_brief: str = "Fallback parse result.",
) -> Dict[str, Any]:
    """
    Create normalized fallback parse result as dict.
    """
    return LLMParseResult.from_query(
        raw_query=raw_query,
        intent=intent,
        gene=gene,
        question_type=question_type,
        confidence=confidence,
        reasoning_brief=reasoning_brief,
    ).to_dict()


# ----------------------------------------------------------------------
# Demo
# ----------------------------------------------------------------------
def _demo_valid_case() -> None:
    raw = {
        "intent": "gene_associated_diseases",
        "gene": " tp53 ",
        "question_type": "associated diseases lookup",
        "sub_questions": [],
        "constraints": {},
        "confidence": 0.98,
        "raw_query": "What diseases are associated with TP53?",
        "reasoning_brief": "The user asks for diseases associated with TP53.",
    }

    print("\n--- Valid case ---")
    obj = LLMParseResult.from_dict(raw, strict_intent=True)
    print(obj.to_pretty_json())


def _demo_loose_case() -> None:
    raw = {
        "intent": "Gene Summary",
        "gene": " egfr ",
        "question_type": None,
        "sub_questions": "Where is it located?",
        "constraints": "none",
        "confidence": "1.2",
        "raw_query": "Tell me about EGFR",
        "reasoning_brief": None,
    }

    print("\n--- Loose normalization case ---")
    obj = LLMParseResult.from_dict(raw, strict_intent=False)
    print(obj.to_pretty_json())


def _demo_fallback_case() -> None:
    print("\n--- Fallback case ---")
    data = make_fallback_parse_result(
        raw_query="Tell me about BRCA1",
        intent="gene_summary",
        gene="BRCA1",
        question_type="general gene overview",
        confidence=0.55,
        reasoning_brief="Fallback parser inferred a likely summary intent.",
    )
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _demo_error_case() -> None:
    print("\n--- Error case ---")
    raw = {
        "intent": "",
        "gene": "TP53",
        "sub_questions": [1, 2],
        "constraints": {},
        "confidence": 0.9,
        "raw_query": "What does TP53 do?",
        "reasoning_brief": "test",
    }

    try:
        obj = LLMParseResult.from_dict(raw, strict_intent=True)
        print(obj.to_pretty_json())
    except Exception as e:
        print("Caught error:", e)


if __name__ == "__main__":
    print("=== llm_parse_schema.py Demo ===")

    print("\n--- Supported intents ---")
    print(json.dumps(get_supported_intents(), ensure_ascii=False, indent=2))

    _demo_valid_case()
    _demo_loose_case()
    _demo_fallback_case()
    _demo_error_case()