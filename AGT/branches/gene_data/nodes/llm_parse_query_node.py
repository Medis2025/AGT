#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.nodes.llm_parse_query_node

llm_parse_query_node.py
=======================

职责
----
1. 使用 LLM 对自然语言 query 做结构化解析
2. 调用:
   - prompts.parse_query_prompt
   - llm.gene_llm_adapter
   - schemas.llm_parse_schema
   - schemas.parsed_query_schema
3. 输出标准化 ParsedQuery 结果
4. 写回 runtime state

输入
----
state 中尽量支持以下来源：
- state["request"]["query"]
- state["request"]["user_query"]
- state["query"]
- state["raw_query"]

输出
----
写入：
- state["parsed_query"]                -> ParsedQuery 对象
- state["llm_parse_raw"]               -> 原始 LLM / fallback 信息
- state["meta"]["node_trace"][...]     -> 节点级 trace
- state["errors"]                      -> 若失败则追加结构化错误

设计原则
--------
- 尽量兼容现有 AGT state 风格
- 不强依赖某一个 BaseNode
- 支持 fallback parse
- 支持 debug / trace
- 不破坏 runtime 的 trace(list) 约定
"""

from __future__ import annotations

import json
import re
import sys
import traceback
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# 兼容单文件直接运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from AGT.branches.gene_data.llm import (
    GeneLLMAdapter,
    GeneLLMInvokeError,
    GeneLLMParseError,
)
from AGT.branches.gene_data.prompts.parse_query_prompt import (
    build_parse_query_prompt_bundle,
    get_supported_intents,
)
from AGT.branches.gene_data.schemas.llm_parse_schema import (
    DEFAULT_INTENT,
    LLMParseResult,
    LLMParseValidationError,
    make_fallback_parse_result,
)
from AGT.branches.gene_data.schemas.parsed_query_schema import ParsedQuery


class LLMParseQueryNodeError(Exception):
    """Base exception for llm_parse_query_node."""


class LLMParseQueryNode:
    """
    LLM parse node for gene_data branch.

    用法示例
    --------
    node = LLMParseQueryNode(config=config, debug=True)
    new_state = node.run(state)

    或
    result = node.invoke({"request": {"query": "What does TP53 do?"}})
    """

    NODE_NAME = "llm_parse_query_node"

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        debug: bool = False,
    ) -> None:
        self.config = config or {}
        self.debug = debug

        self.llm_config = self._extract_llm_config(self.config)
        self.adapter = GeneLLMAdapter(config=self.llm_config, debug=debug)

    # ------------------------------------------------------------------
    # Public APIs
    # ------------------------------------------------------------------
    def run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Main entry.

        Parameters
        ----------
        state : dict
            runtime state as dict-like payload

        Returns
        -------
        dict
            updated state
        """
        if not isinstance(state, dict):
            raise LLMParseQueryNodeError(
                f"state must be dict, got: {type(state).__name__}"
            )

        self._ensure_state_containers(state)

        query = self._extract_query_from_state(state)
        if not query:
            err = "No user query found in state."
            self._append_error(
                state,
                error_type="LLMParseQueryNodeError",
                message=err,
                step=self.NODE_NAME,
            )
            self._write_node_trace(
                state,
                status="failed",
                message=err,
                extra={},
            )
            return state

        try:
            parsed_result, raw_result = self._parse_query(query=query)
            parsed_query_obj = self._to_parsed_query(parsed_result)

            state["parsed_query"] = parsed_query_obj
            state["llm_parse_raw"] = raw_result

            self._write_node_trace(
                state,
                status="success",
                message="LLM query parsing succeeded.",
                extra={
                    "query": query,
                    "intent": parsed_query_obj.intent,
                    "gene": parsed_query_obj.gene,
                    "confidence": self._safe_get(parsed_query_obj, "confidence"),
                },
            )

            if self.debug:
                self._log(
                    "run success",
                    extra={
                        "query": query,
                        "parsed_query": self._to_printable(parsed_query_obj),
                    },
                )

            return state

        except Exception as exc:
            fallback_dict = self._build_fallback_from_query(query)
            fallback_obj = self._to_parsed_query(fallback_dict)

            state["parsed_query"] = fallback_obj
            state["llm_parse_raw"] = {
                "success": False,
                "error": str(exc),
                "error_type": exc.__class__.__name__,
                "fallback_used": True,
            }

            self._append_error(
                state,
                error_type=exc.__class__.__name__,
                message=f"{self.NODE_NAME} failed: {exc}",
                step=self.NODE_NAME,
                extra={"fallback_used": True},
            )
            self._write_node_trace(
                state,
                status="fallback",
                message="LLM query parsing failed; fallback parse result used.",
                extra={
                    "query": query,
                    "error": str(exc),
                    "fallback_intent": fallback_obj.intent,
                    "fallback_gene": fallback_obj.gene,
                },
            )

            if self.debug:
                self._log_exception("run failed; fallback used", exc)

            return state

    def invoke(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Alias of run(), for runtime compatibility.
        """
        return self.run(state)

    # ------------------------------------------------------------------
    # Core logic
    # ------------------------------------------------------------------
    def _parse_query(self, query: str) -> Tuple[LLMParseResult, Dict[str, Any]]:
        """
        Build prompt -> call adapter -> validate schema.
        """
        bundle = build_parse_query_prompt_bundle(
            query=query,
            supported_intents=get_supported_intents(),
        )

        system_prompt = bundle["system_prompt"]
        user_prompt = bundle["user_prompt"]

        raw_obj = self.adapter.generate_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            required_keys=["intent", "gene", "confidence", "raw_query"],
            format_result=False,
        )

        parsed = LLMParseResult.from_dict(
            raw_obj,
            normalize=True,
            validate=True,
            strict_intent=False,
        )

        # 若 raw_query 缺失或为空，强制补回原 query
        if not parsed.raw_query:
            parsed.raw_query = query

        # 若 reasoning_brief 为空，做个轻量补全
        if not parsed.reasoning_brief:
            parsed.reasoning_brief = "Parsed by GeneLLMAdapter."

        parsed.normalize().validate(strict_intent=False)

        raw_result = {
            "success": True,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "llm_output": raw_obj,
        }
        return parsed, raw_result

    def _to_parsed_query(self, obj: Any) -> ParsedQuery:
        """
        Normalize different parse outputs into ParsedQuery.
        """
        data = self._normalize_to_dict(obj)

        # 强制兜底字段
        data.setdefault("intent", DEFAULT_INTENT)
        data.setdefault("gene", "")
        data.setdefault("question_type", "general gene overview")
        data.setdefault("sub_questions", [])
        data.setdefault("constraints", {})
        data.setdefault("confidence", 0.0)
        data.setdefault("raw_query", "")
        data.setdefault("reasoning_brief", "Parsed by LLMParseQueryNode.")

        # 某些实现里可能返回 None，统一纠正
        if data["sub_questions"] is None:
            data["sub_questions"] = []
        if data["constraints"] is None:
            data["constraints"] = {}

        # 若 sub_questions 类型不对，尽量修正
        if not isinstance(data["sub_questions"], list):
            data["sub_questions"] = [str(data["sub_questions"])]

        # constraints 必须为 dict
        if not isinstance(data["constraints"], dict):
            data["constraints"] = {"raw_constraints": data["constraints"]}

        # confidence 修正到 float
        data["confidence"] = self._coerce_confidence(data.get("confidence", 0.0))

        try:
            return ParsedQuery(**data)
        except TypeError:
            # 若 schema 比预期更严格，只保留常见字段
            filtered = {
                "intent": data.get("intent", DEFAULT_INTENT),
                "gene": data.get("gene", ""),
                "question_type": data.get("question_type", "general gene overview"),
                "sub_questions": data.get("sub_questions", []),
                "constraints": data.get("constraints", {}),
                "confidence": data.get("confidence", 0.0),
                "raw_query": data.get("raw_query", ""),
                "reasoning_brief": data.get("reasoning_brief", "Parsed by LLMParseQueryNode."),
            }
            return ParsedQuery(**filtered)

    def _normalize_to_dict(self, obj: Any) -> Dict[str, Any]:
        if obj is None:
            return {}

        if isinstance(obj, dict):
            return dict(obj)

        if is_dataclass(obj):
            return asdict(obj)

        if hasattr(obj, "to_dict") and callable(obj.to_dict):
            return obj.to_dict()

        if hasattr(obj, "model_dump") and callable(obj.model_dump):
            return obj.model_dump()

        if hasattr(obj, "dict") and callable(obj.dict):
            return obj.dict()

        if hasattr(obj, "__dict__"):
            return {
                k: v
                for k, v in vars(obj).items()
                if not k.startswith("_")
            }

        raise LLMParseQueryNodeError(
            f"Cannot normalize object to dict: {type(obj).__name__}"
        )

    def _coerce_confidence(self, value: Any) -> float:
        try:
            conf = float(value)
        except Exception:
            conf = 0.0

        if conf < 0.0:
            return 0.0
        if conf > 1.0:
            return 1.0
        return conf

    # ------------------------------------------------------------------
    # Fallback
    # ------------------------------------------------------------------
    def _build_fallback_from_query(self, query: str) -> Dict[str, Any]:
        """
        Build a lightweight heuristic fallback result.
        """
        lowered = query.lower()

        intent = DEFAULT_INTENT
        question_type = "general gene overview"
        gene = self._guess_gene_symbol(query)
        sub_questions: List[str] = []
        constraints: Dict[str, Any] = {}

        # 中英文关键字启发式
        if (
            "alias" in lowered
            or "aliases" in lowered
            or "别名" in query
            or "别称" in query
        ):
            intent = "gene_alias_search"
            question_type = "gene alias lookup"
            sub_questions.append("gene alias lookup")

        if (
            "position" in lowered
            or "located" in lowered
            or "location" in lowered
            or "位置" in query
            or "定位" in query
            or "染色体" in query
        ):
            intent = "gene_position"
            question_type = "gene genomic position lookup"
            sub_questions.append("gene genomic position lookup")

        if (
            "disease" in lowered
            or "diseases" in lowered
            or "疾病" in query
            or "相关病" in query
            or "癌" in query
        ):
            intent = "gene_associated_diseases"
            question_type = "associated diseases lookup"
            sub_questions.append("associated diseases lookup")

        if (
            "phenotype" in lowered
            or "phenotypes" in lowered
            or "表型" in query
        ):
            intent = "gene_related_phenotypes"
            question_type = "related phenotypes lookup"
            sub_questions.append("related phenotypes lookup")

        if (
            "drug" in lowered
            or "treatment" in lowered
            or "药物" in query
            or "治疗" in query
        ):
            intent = "gene_drug_connection"
            question_type = "gene drug connection lookup"
            sub_questions.append("gene drug connection lookup")

        if (
            "paper" in lowered
            or "papers" in lowered
            or "literature" in lowered
            or "证据" in query
            or "文献" in query
            or "论文" in query
        ):
            if intent == DEFAULT_INTENT:
                intent = "gene_literature"
                question_type = "gene literature lookup"
            sub_questions.append("gene literature lookup")

        if (
            "lof" in lowered
            or "loss-of-function" in lowered
            or "功能缺失" in query
        ):
            intent = "gene_lof_score"
            question_type = "loss-of-function score lookup"
            sub_questions.append("loss-of-function score lookup")

        if (
            "summary" in lowered
            or "what does" in lowered
            or "tell me about" in lowered
            or "介绍" in query
            or "概述" in query
            or "是什么" in query
        ):
            if intent == DEFAULT_INTENT:
                intent = "gene_summary"
                question_type = "general gene overview"
            sub_questions.append("general gene overview")

        disease_focus = self._extract_disease_focus(query)
        if disease_focus:
            constraints["disease_focus"] = disease_focus

        return make_fallback_parse_result(
            raw_query=query,
            intent=intent,
            gene=gene,
            question_type=question_type,
            confidence=0.35,
            reasoning_brief="Fallback heuristic parser inferred the most likely intent.",
            sub_questions=sub_questions,
            constraints=constraints,
        )

    def _extract_disease_focus(self, query: str) -> str:
        """
        Very lightweight disease-focus extractor.
        """
        patterns = [
            r"聚焦([\u4e00-\u9fa5A-Za-z0-9\-\s]+)",
            r"重点看([\u4e00-\u9fa5A-Za-z0-9\-\s]+)",
            r"重点关注([\u4e00-\u9fa5A-Za-z0-9\-\s]+)",
            r"focus on ([A-Za-z0-9\-\s]+)",
            r"focused on ([A-Za-z0-9\-\s]+)",
        ]

        for pattern in patterns:
            match = re.search(pattern, query, flags=re.IGNORECASE)
            if match:
                return match.group(1).strip(" ，。,.")
        return ""

    def _guess_gene_symbol(self, query: str) -> str:
        """
        Very lightweight heuristic gene symbol guesser.
        """
        tokens = (
            query.replace("?", " ")
            .replace(",", " ")
            .replace(".", " ")
            .replace("，", " ")
            .replace("。", " ")
            .split()
        )

        candidates = []

        for tok in tokens:
            t = tok.strip()
            if not t:
                continue

            plain = t.replace("-", "").replace("_", "")
            if not plain:
                continue

            # 典型基因：TP53 / BRCA1 / EGFR / KRAS 等
            if 2 <= len(plain) <= 12 and plain.upper() == plain and any(ch.isalpha() for ch in plain):
                candidates.append(plain)
                continue

        if candidates:
            return candidates[0].upper()
        return ""

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------
    def _extract_query_from_state(self, state: Dict[str, Any]) -> str:
        """
        Try multiple state shapes.
        """
        request = state.get("request", {})
        if isinstance(request, dict):
            for key in ("query", "user_query", "text", "input", "raw_query"):
                value = request.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()

        for key in ("query", "raw_query", "user_query", "input_text"):
            value = state.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

        return ""

    def _ensure_state_containers(self, state: Dict[str, Any]) -> None:
        if "errors" not in state or not isinstance(state.get("errors"), list):
            state["errors"] = []

        # runtime trace 一般是 list，这里只保证它不被破坏
        if "trace" not in state:
            state["trace"] = []
        elif not isinstance(state.get("trace"), list):
            # 不覆盖已有内容，迁移到 meta，避免把 runtime trace 合约弄坏
            bad_trace = state.get("trace")
            state["trace"] = []
            meta = state.setdefault("meta", {})
            if isinstance(meta, dict):
                meta["legacy_trace_overwritten_by_llm_parse_node"] = bad_trace

        if "meta" not in state or not isinstance(state.get("meta"), dict):
            state["meta"] = {}

        meta = state["meta"]
        if "node_trace" not in meta or not isinstance(meta.get("node_trace"), dict):
            meta["node_trace"] = {}

    def _append_error(
        self,
        state: Dict[str, Any],
        message: str,
        error_type: str = "LLMParseQueryNodeError",
        step: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        if "errors" not in state or not isinstance(state["errors"], list):
            state["errors"] = []

        error_item = {
            "type": error_type,
            "message": message,
            "step": step or self.NODE_NAME,
        }
        if extra:
            error_item["extra"] = extra

        state["errors"].append(error_item)

    def _write_node_trace(
        self,
        state: Dict[str, Any],
        *,
        status: str,
        message: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        meta = state.setdefault("meta", {})
        if not isinstance(meta, dict):
            state["meta"] = {}
            meta = state["meta"]

        node_trace = meta.setdefault("node_trace", {})
        if not isinstance(node_trace, dict):
            meta["node_trace"] = {}
            node_trace = meta["node_trace"]

        node_trace[self.NODE_NAME] = {
            "status": status,
            "message": message,
            "extra": extra or {},
        }

    # ------------------------------------------------------------------
    # Config helpers
    # ------------------------------------------------------------------
    def _extract_llm_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Accept either whole project config or llm-only config.
        """
        if not isinstance(config, dict):
            return {}

        if "llm" in config and isinstance(config["llm"], dict):
            return config

        return config

    # ------------------------------------------------------------------
    # Logging / utility
    # ------------------------------------------------------------------
    def _safe_get(self, obj: Any, name: str, default: Any = None) -> Any:
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(name, default)
        return getattr(obj, name, default)

    def _to_printable(self, obj: Any) -> Any:
        if obj is None:
            return None

        if isinstance(obj, dict):
            return {k: self._to_printable(v) for k, v in obj.items()}

        if isinstance(obj, list):
            return [self._to_printable(x) for x in obj]

        if is_dataclass(obj):
            return asdict(obj)

        if hasattr(obj, "to_dict") and callable(obj.to_dict):
            try:
                return obj.to_dict()
            except Exception:
                pass

        if hasattr(obj, "model_dump") and callable(obj.model_dump):
            try:
                return obj.model_dump()
            except Exception:
                pass

        if hasattr(obj, "__dict__"):
            try:
                return {
                    k: self._to_printable(v)
                    for k, v in vars(obj).items()
                    if not k.startswith("_")
                }
            except Exception:
                pass

        return obj

    def _log(self, msg: str, extra: Optional[Dict[str, Any]] = None) -> None:
        if extra:
            print(f"[LLMParseQueryNode][INFO] {msg} | {json.dumps(extra, ensure_ascii=False)}")
        else:
            print(f"[LLMParseQueryNode][INFO] {msg}")

    def _log_exception(self, msg: str, exc: Exception) -> None:
        print(f"[LLMParseQueryNode][ERROR] {msg}: {exc}")
        print(traceback.format_exc())


# ----------------------------------------------------------------------
# Local smoke test
# ----------------------------------------------------------------------
def _demo_success_case() -> None:
    print("=" * 80)
    print("LLMParseQueryNode Demo: success path")
    print("=" * 80)

    node = LLMParseQueryNode(config={}, debug=True)

    state = {
        "request": {
            "query": "What diseases are associated with TP53?"
        }
    }

    result = node.run(state)
    printable = node._to_printable(result)
    print(json.dumps(printable, ensure_ascii=False, indent=2))


def _demo_messages_case() -> None:
    print("\n" + "=" * 80)
    print("LLMParseQueryNode Demo: another query")
    print("=" * 80)

    node = LLMParseQueryNode(config={}, debug=True)

    state = {
        "query": "Where is BRCA1 located?"
    }

    result = node.invoke(state)
    printable = node._to_printable(result)
    print(json.dumps(printable, ensure_ascii=False, indent=2))


def _demo_missing_query_case() -> None:
    print("\n" + "=" * 80)
    print("LLMParseQueryNode Demo: missing query")
    print("=" * 80)

    node = LLMParseQueryNode(config={}, debug=True)

    state = {}
    result = node.run(state)
    printable = node._to_printable(result)
    print(json.dumps(printable, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    print("=== llm_parse_query_node.py Demo ===")
    print(
        "\n[INFO] This demo uses GeneLLMAdapter and therefore requires a valid "
        "LLM environment (for example DEEPSEEK_API_KEY) for real LLM parsing.\n"
        "If the LLM call fails, the node will fall back to a heuristic parse result."
    )

    try:
        _demo_success_case()
    except Exception as e:
        print(f"[WARN] _demo_success_case failed: {e}")

    try:
        _demo_messages_case()
    except Exception as e:
        print(f"[WARN] _demo_messages_case failed: {e}")

    try:
        _demo_missing_query_case()
    except Exception as e:
        print(f"[WARN] _demo_missing_query_case failed: {e}")