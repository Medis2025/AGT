#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Gene Data Parse Query Node

parse_query_node.py

职责：
1. 从 state.request.query 中提取基础结构化信息
2. 识别 entities / intents / constraints
3. 生成 ParsedQuery 和 QueryUnit
4. 将结果写回 state.parsed_query

增强版本：
- 保留原始 rule-based 解析链路
- 增加 LLM-compatible / LLM-enhanced 解析能力
- 支持 parse_mode = rule | llm | hybrid
- 支持 strict_llm = True，在 llm 模式下禁止 fallback
- 当 LLM 不可用、解析失败、返回不合法时自动回退到规则解析（strict_llm=False 时）
- 显式兼容你当前的 LLMClient / PromptRunner:
    * LLMClient.chat_dict(system=..., user=...)
    * LLMClient.chat_text(system=..., user=...)
    * LLMClient.chat_messages_dict(messages=[...])
    * LLMClient.chat_messages_text(messages=[...])
    * PromptRunner.run_json(system_prompt=..., user_prompt=...)
    * PromptRunner.run_dict(system_prompt=..., user_prompt=...)
    * PromptRunner.run_text(system_prompt=..., user_prompt=...)
- 增加 metadata/debug 信息，便于排查是否真的走通 LLM
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from AGT.branches.gene_data.schemas.state_schema import GeneDataState
from AGT.branches.gene_data.schemas.parsed_query_schema import ParsedQuery, QueryUnit


class ParseQueryNode:
    """
    Parse user query into a structured ParsedQuery object.

    Supported modes
    ---------------
    1. rule:
        仅使用规则解析
    2. llm:
        优先使用 LLM；默认失败时回退到规则解析
        若 strict_llm=True，则失败直接报错，不允许 fallback
    3. hybrid:
        规则解析 + LLM 增强融合（推荐）
    """

    DEFAULT_PARSE_MODE = "hybrid"

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        llm_client: Optional[Any] = None,
        prompt_runner: Optional[Any] = None,
    ) -> None:
        self.config = config or {}
        self.llm_client = llm_client
        self.prompt_runner = prompt_runner

        self.debug = bool(self.config.get("debug", False))
        self.parse_mode = str(
            self.config.get("parse_mode", self.DEFAULT_PARSE_MODE)
        ).strip().lower()
        self.strict_llm = bool(
            self.config.get("strict_llm", self.config.get("strict_llm_parse", False))
        )

        if self.parse_mode not in {"rule", "llm", "hybrid"}:
            self.parse_mode = self.DEFAULT_PARSE_MODE

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, state: GeneDataState) -> GeneDataState:
        """
        Execute parse_query node.
        """
        self._validate_state(state)

        raw_query = state.request.query.strip()

        # 先做 rule parse，作为 baseline / fallback
        rule_result = self._rule_parse(raw_query)

        if self.parse_mode == "rule":
            final_result = self._finalize_result(
                raw_query=raw_query,
                merged_result=rule_result,
                parser_name="rule_based_v1",
                llm_used=False,
                llm_success=False,
                fallback_used=False,
                llm_error=None,
                llm_backend_used=None,
                llm_raw_output_type=None,
            )
        else:
            llm_error: Optional[str] = None
            llm_used = True
            llm_success = False
            fallback_used = False
            llm_result: Optional[Dict[str, Any]] = None
            llm_backend_used: Optional[str] = None
            llm_raw_output_type: Optional[str] = None

            try:
                llm_result, llm_backend_used, llm_raw_output_type = self._llm_parse(
                    raw_query=raw_query,
                    rule_result=rule_result,
                )
                if llm_result:
                    llm_success = True
            except Exception as exc:
                llm_error = f"{type(exc).__name__}: {exc}"
                llm_result = None

            if self.parse_mode == "llm":
                if llm_success and llm_result:
                    final_result = self._finalize_result(
                        raw_query=raw_query,
                        merged_result=self._sanitize_parse_result(llm_result, raw_query),
                        parser_name="llm_parse_v3",
                        llm_used=llm_used,
                        llm_success=llm_success,
                        fallback_used=False,
                        llm_error=llm_error,
                        llm_backend_used=llm_backend_used,
                        llm_raw_output_type=llm_raw_output_type,
                    )
                else:
                    if self.strict_llm:
                        raise RuntimeError(
                            f"LLM parse failed in strict llm mode. error={llm_error}"
                        )
                    fallback_used = True
                    final_result = self._finalize_result(
                        raw_query=raw_query,
                        merged_result=rule_result,
                        parser_name="llm_parse_v3_with_rule_fallback",
                        llm_used=llm_used,
                        llm_success=False,
                        fallback_used=fallback_used,
                        llm_error=llm_error,
                        llm_backend_used=llm_backend_used,
                        llm_raw_output_type=llm_raw_output_type,
                    )
            else:
                # hybrid 模式：规则结果 + LLM 结果融合
                if llm_success and llm_result:
                    merged = self._merge_rule_and_llm_results(
                        raw_query=raw_query,
                        rule_result=rule_result,
                        llm_result=llm_result,
                    )
                    final_result = self._finalize_result(
                        raw_query=raw_query,
                        merged_result=merged,
                        parser_name="hybrid_rule_llm_v3",
                        llm_used=llm_used,
                        llm_success=llm_success,
                        fallback_used=False,
                        llm_error=llm_error,
                        llm_backend_used=llm_backend_used,
                        llm_raw_output_type=llm_raw_output_type,
                    )
                else:
                    fallback_used = True
                    final_result = self._finalize_result(
                        raw_query=raw_query,
                        merged_result=rule_result,
                        parser_name="hybrid_rule_llm_v3_rule_fallback",
                        llm_used=llm_used,
                        llm_success=False,
                        fallback_used=fallback_used,
                        llm_error=llm_error,
                        llm_backend_used=llm_backend_used,
                        llm_raw_output_type=llm_raw_output_type,
                    )

        parsed_query = ParsedQuery(
            raw_query=raw_query,
            entities=final_result["entities"],
            intents=final_result["intents"],
            query_units=final_result["query_units"],
            constraints=final_result["constraints"],
            semantic_tags=final_result["semantic_tags"],
            needs_disambiguation=final_result["needs_disambiguation"],
            confidence=final_result["confidence"],
            metadata=final_result["metadata"],
        )

        state.parsed_query = parsed_query
        state.status = "query_parsed"
        return state

    def invoke(self, state: GeneDataState) -> GeneDataState:
        return self.run(state)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_state(self, state: Any) -> None:
        if state is None:
            raise ValueError("ParseQueryNode received empty state.")

        if not isinstance(state, GeneDataState):
            raise TypeError(
                f"ParseQueryNode expects GeneDataState, got {type(state).__name__}."
            )

        if state.request is None:
            raise ValueError("GeneDataState.request cannot be None.")

        if not state.request.query or not state.request.query.strip():
            raise ValueError("GeneDataState.request.query cannot be empty.")

    # ------------------------------------------------------------------
    # Parse pipeline
    # ------------------------------------------------------------------

    def _rule_parse(self, raw_query: str) -> Dict[str, Any]:
        entities = self._extract_entities(raw_query)
        intents = self._detect_intents(raw_query)
        constraints = self._extract_constraints(raw_query)

        query_units = self._build_query_units(
            entities=entities,
            intents=intents,
            constraints=constraints,
        )

        semantic_tags = self._build_semantic_tags(
            entities=entities,
            intents=intents,
            constraints=constraints,
        )

        needs_disambiguation = self._needs_disambiguation(entities, intents)

        confidence = self._estimate_confidence(
            entities=entities,
            intents=intents,
            query_units=query_units,
        )

        return {
            "entities": entities,
            "intents": intents,
            "constraints": constraints,
            "query_units": query_units,
            "semantic_tags": semantic_tags,
            "needs_disambiguation": needs_disambiguation,
            "confidence": confidence,
            "metadata": {
                "parser": "rule_based_v1",
                "entity_count": len(entities),
                "intent_count": len(intents),
                "query_unit_count": len(query_units),
            },
        }

    def _llm_parse(
        self,
        raw_query: str,
        rule_result: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Optional[str], Optional[str]]:
        """
        返回：
            (sanitized_result, llm_backend_used, llm_raw_output_type)
        """
        if not self._llm_available():
            raise RuntimeError("LLM parser requested but llm_client/prompt_runner not available.")

        prompt = self._build_llm_parse_prompt(raw_query, rule_result)

        llm_raw_output: Any = None
        llm_backend_used: Optional[str] = None

        # 优先直连 llm_client
        if self.llm_client is not None:
            try:
                llm_raw_output, llm_backend_used = self._call_llm_client(
                    prompt=prompt,
                    raw_query=raw_query,
                )
            except Exception as exc:
                llm_client_error = f"{type(exc).__name__}: {exc}"
                llm_raw_output = None
                llm_backend_used = f"llm_client_failed:{llm_client_error}"

        # 再尝试 prompt_runner
        if llm_raw_output is None and self.prompt_runner is not None:
            llm_raw_output, llm_backend_used = self._call_prompt_runner(
                prompt=prompt,
                raw_query=raw_query,
            )

        if llm_raw_output is None:
            raise RuntimeError("LLM parse returned empty response.")

        if self.debug:
            print("[DEBUG][ParseQueryNode] llm_backend_used =", llm_backend_used)
            print("[DEBUG][ParseQueryNode] llm_raw_output_type =", type(llm_raw_output).__name__)
            print("[DEBUG][ParseQueryNode] llm_raw_output =", llm_raw_output)

        parsed = self._extract_json_from_llm_output(llm_raw_output)
        sanitized = self._sanitize_parse_result(parsed, raw_query)
        return sanitized, llm_backend_used, type(llm_raw_output).__name__

    def _finalize_result(
        self,
        raw_query: str,
        merged_result: Dict[str, Any],
        parser_name: str,
        llm_used: bool,
        llm_success: bool,
        fallback_used: bool,
        llm_error: Optional[str],
        llm_backend_used: Optional[str],
        llm_raw_output_type: Optional[str],
    ) -> Dict[str, Any]:
        entities = self._normalize_entities(merged_result.get("entities", []))
        intents = self._normalize_intents(merged_result.get("intents", []))
        constraints = self._normalize_constraints(merged_result.get("constraints", {}))
        semantic_tags = self._normalize_string_list(merged_result.get("semantic_tags", []))

        if not intents:
            intents = self._detect_intents(raw_query)

        query_units = self._coerce_query_units(
            raw_query=raw_query,
            query_units=merged_result.get("query_units"),
            entities=entities,
            intents=intents,
            constraints=constraints,
        )

        if not semantic_tags:
            semantic_tags = self._build_semantic_tags(
                entities=entities,
                intents=intents,
                constraints=constraints,
            )

        needs_disambiguation = merged_result.get("needs_disambiguation")
        if needs_disambiguation is None:
            needs_disambiguation = self._needs_disambiguation(entities, intents)
        else:
            needs_disambiguation = bool(needs_disambiguation)

        confidence = self._safe_confidence(
            merged_result.get("confidence"),
            fallback=self._estimate_confidence(
                entities=entities,
                intents=intents,
                query_units=query_units,
            ),
        )

        metadata = dict(merged_result.get("metadata", {}) or {})
        metadata.update(
            {
                "parser": parser_name,
                "parse_mode": self.parse_mode,
                "strict_llm": self.strict_llm,
                "llm_used": llm_used,
                "llm_success": llm_success,
                "fallback_used": fallback_used,
                "llm_backend_used": llm_backend_used,
                "llm_raw_output_type": llm_raw_output_type,
                "prompt_runner_available": self.prompt_runner is not None,
                "llm_client_available": self.llm_client is not None,
                "entity_count": len(entities),
                "intent_count": len(intents),
                "query_unit_count": len(query_units),
            }
        )
        if llm_error:
            metadata["llm_error"] = llm_error

        return {
            "entities": entities,
            "intents": intents,
            "constraints": constraints,
            "query_units": query_units,
            "semantic_tags": semantic_tags,
            "needs_disambiguation": needs_disambiguation,
            "confidence": confidence,
            "metadata": metadata,
        }

    # ------------------------------------------------------------------
    # LLM compatibility helpers
    # ------------------------------------------------------------------

    def _llm_available(self) -> bool:
        return self.prompt_runner is not None or self.llm_client is not None

    def _build_llm_parse_prompt(
        self,
        raw_query: str,
        rule_result: Dict[str, Any],
    ) -> str:
        rule_payload = {
            "entities": rule_result.get("entities", []),
            "intents": rule_result.get("intents", []),
            "constraints": rule_result.get("constraints", {}),
            "semantic_tags": rule_result.get("semantic_tags", []),
            "needs_disambiguation": rule_result.get("needs_disambiguation", False),
            "confidence": rule_result.get("confidence", 0.5),
        }

        return f"""
You are a biomedical query parsing assistant for a gene-data agent.

Task:
Parse the user's natural language query into a compact JSON object.

Requirements:
1. Extract likely gene entities.
2. Detect user intents.
3. Extract query constraints.
4. Decide whether disambiguation is needed.
5. Optionally refine or correct rule-based parsing.
6. Return JSON only. Do not include markdown fences.
7. Use concise intent names from the allowed list.

Allowed high-level intent examples:
- gene_search
- alias_search
- disease_association
- phenotype_association
- literature_search
- summary
- position
- drug_connection
- lof_score
- obscure_search
- evidence_search

JSON schema:
{{
  "entities": ["TP53", "BRCA1"],
  "intents": ["alias_search", "disease_association"],
  "constraints": {{"focus": "breast cancer", "species": "human"}},
  "semantic_tags": ["gene_query", "multi_entity", "multi_intent", "has_constraints"],
  "needs_disambiguation": false,
  "confidence": 0.95,
  "query_units": [
    {{
      "entity_text": "TP53",
      "intent": "alias_search",
      "entity_type": "gene",
      "normalized_entity": "TP53",
      "constraints": {{"focus": "breast cancer", "species": "human"}},
      "metadata": {{"unit_type": "entity_intent_pair", "source": "llm"}}
    }}
  ]
}}

User query:
{raw_query}

Rule-based parse reference:
{json.dumps(rule_payload, ensure_ascii=False, indent=2)}
""".strip()

    def _call_prompt_runner(self, prompt: str, raw_query: str) -> Tuple[Any, str]:
        """
        兼容当前 PromptRunner:
        - run_json(system_prompt=..., user_prompt=...)
        - run_dict(system_prompt=..., user_prompt=...)
        - run_text(system_prompt=..., user_prompt=...)
        """
        runner = self.prompt_runner
        if runner is None:
            raise RuntimeError("prompt_runner is None.")

        last_exc: Optional[Exception] = None
        candidates: List[Tuple[str, Any]] = []

        system_text = "You are a biomedical query parser. Return JSON only."
        messages = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": prompt},
        ]

        if hasattr(runner, "run_json") and callable(runner.run_json):
            candidates.extend(
                [
                    (
                        "prompt_runner.run_json(system_prompt=..., user_prompt=...)",
                        lambda: runner.run_json(
                            system_prompt=system_text,
                            user_prompt=prompt,
                        ),
                    ),
                    (
                        "prompt_runner.run_json(system_prompt=dict, user_prompt=str)",
                        lambda: runner.run_json(
                            system_prompt={"role": "biomedical_query_parser", "format": "json"},
                            user_prompt=prompt,
                        ),
                    ),
                ]
            )

        if hasattr(runner, "run_dict") and callable(runner.run_dict):
            candidates.extend(
                [
                    (
                        "prompt_runner.run_dict(system_prompt=..., user_prompt=...)",
                        lambda: runner.run_dict(
                            system_prompt=system_text,
                            user_prompt=prompt,
                        ),
                    ),
                    (
                        "prompt_runner.run_dict(system_prompt=dict, user_prompt=str)",
                        lambda: runner.run_dict(
                            system_prompt={"role": "biomedical_query_parser", "format": "json"},
                            user_prompt=prompt,
                        ),
                    ),
                ]
            )

        if hasattr(runner, "run_text") and callable(runner.run_text):
            candidates.extend(
                [
                    (
                        "prompt_runner.run_text(system_prompt=..., user_prompt=...)",
                        lambda: runner.run_text(
                            system_prompt=system_text,
                            user_prompt=prompt,
                        ),
                    ),
                    (
                        "prompt_runner.run_text(system_prompt=dict, user_prompt=str)",
                        lambda: runner.run_text(
                            system_prompt={"role": "biomedical_query_parser", "format": "json"},
                            user_prompt=prompt,
                        ),
                    ),
                ]
            )

        # 某些 runner 也许未来会支持 messages 风格，这里保留兼容兜底
        if hasattr(runner, "run") and callable(runner.run):
            candidates.extend(
                [
                    (
                        "prompt_runner.run(system_prompt=..., user_prompt=...)",
                        lambda: runner.run(system_prompt=system_text, user_prompt=prompt),
                    ),
                    (
                        "prompt_runner.run(messages=[...])",
                        lambda: runner.run(messages=messages),
                    ),
                ]
            )

        if hasattr(runner, "invoke") and callable(runner.invoke):
            candidates.extend(
                [
                    (
                        "prompt_runner.invoke(system_prompt=..., user_prompt=...)",
                        lambda: runner.invoke(system_prompt=system_text, user_prompt=prompt),
                    ),
                    (
                        "prompt_runner.invoke(messages=[...])",
                        lambda: runner.invoke(messages=messages),
                    ),
                ]
            )

        if not candidates:
            raise RuntimeError(
                "prompt_runner exists but no compatible run_json()/run_dict()/run_text()/run()/invoke() found."
            )

        for name, fn in candidates:
            try:
                result = fn()
                if result is not None:
                    return result, name
            except Exception as exc:
                last_exc = exc
                continue

        raise RuntimeError(
            "prompt_runner exists but no compatible invocation signature succeeded. "
            f"last_error={type(last_exc).__name__ if last_exc else None}: {last_exc}"
        )

    def _call_llm_client(self, prompt: str, raw_query: str) -> Tuple[Any, str]:
        """
        兼容当前 LLMClient:
        - chat_dict(system=..., user=...)
        - chat_text(system=..., user=...)
        - chat_messages_dict(messages=[...])
        - chat_messages_text(messages=[...])
        也保留老式 chat/chat_messages 兼容。
        """
        client = self.llm_client
        if client is None:
            raise RuntimeError("llm_client is None.")

        last_exc: Optional[Exception] = None
        candidates: List[Tuple[str, Any]] = []

        system_text = "You are a biomedical query parser. Return JSON only."
        messages = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": prompt},
        ]

        if hasattr(client, "chat_dict") and callable(client.chat_dict):
            candidates.extend(
                [
                    (
                        "llm_client.chat_dict(system=..., user=...)",
                        lambda: client.chat_dict(system=system_text, user=prompt),
                    ),
                ]
            )

        if hasattr(client, "chat_messages_dict") and callable(client.chat_messages_dict):
            candidates.extend(
                [
                    (
                        "llm_client.chat_messages_dict(messages=[...])",
                        lambda: client.chat_messages_dict(messages=messages),
                    ),
                ]
            )

        if hasattr(client, "chat_text") and callable(client.chat_text):
            candidates.extend(
                [
                    (
                        "llm_client.chat_text(system=..., user=...)",
                        lambda: client.chat_text(system=system_text, user=prompt),
                    ),
                ]
            )

        if hasattr(client, "chat_messages_text") and callable(client.chat_messages_text):
            candidates.extend(
                [
                    (
                        "llm_client.chat_messages_text(messages=[...])",
                        lambda: client.chat_messages_text(messages=messages),
                    ),
                ]
            )

        if hasattr(client, "chat") and callable(client.chat):
            candidates.extend(
                [
                    (
                        "llm_client.chat(system=..., user=...)",
                        lambda: client.chat(system=system_text, user=prompt),
                    ),
                    (
                        "llm_client.chat_messages(messages=[...])",
                        lambda: client.chat_messages(messages=messages),
                    )
                    if hasattr(client, "chat_messages") and callable(client.chat_messages)
                    else None,
                ]
            )

        # 去掉 None
        candidates = [item for item in candidates if item is not None]

        if not candidates:
            raise RuntimeError(
                "llm_client exists but no compatible chat_dict()/chat_messages_dict()/chat_text()/chat_messages_text()/chat() found."
            )

        for name, fn in candidates:
            try:
                result = fn()
                if result is not None:
                    return result, name
            except Exception as exc:
                last_exc = exc
                continue

        raise RuntimeError(
            "llm_client exists but no compatible invocation signature succeeded. "
            f"last_error={type(last_exc).__name__ if last_exc else None}: {last_exc}"
        )

    def _extract_json_from_llm_output(self, llm_output: Any) -> Dict[str, Any]:
        """
        Extract JSON object from various possible LLM return payloads.

        显式兼容当前 LLMClient.chat_dict() 结果：
        {
            "success": True,
            "model": "...",
            "messages": [...],
            "result": "...json text...",
            "usage": ...,
            "finish_reason": ...
        }
        """
        if llm_output is None:
            raise ValueError("LLM output is empty.")

        # 1) 已经是 dict
        if isinstance(llm_output, dict):
            if self._looks_like_parse_payload(llm_output):
                return llm_output

            # 兼容你当前 client.chat_dict() 的 result 字段
            for key in ("result", "text", "content", "response", "output", "answer"):
                if key in llm_output and isinstance(llm_output[key], str):
                    return self._parse_json_text(llm_output[key])

            # 某些包装可能在 data 里
            if "data" in llm_output and isinstance(llm_output["data"], dict):
                try:
                    return self._extract_json_from_llm_output(llm_output["data"])
                except Exception:
                    pass

            nested_text = self._extract_text_from_nested_payload(llm_output)
            if nested_text:
                return self._parse_json_text(nested_text)

            raise ValueError(
                f"Unable to extract parse JSON from dict-like LLM output. keys={list(llm_output.keys())}"
            )

        # 2) 字符串
        if isinstance(llm_output, str):
            return self._parse_json_text(llm_output)

        # 3) 其他对象，尝试 to_dict / model_dump / dict
        for method_name in ("model_dump", "to_dict", "dict"):
            method = getattr(llm_output, method_name, None)
            if callable(method):
                try:
                    dumped = method()
                    if isinstance(dumped, dict):
                        return self._extract_json_from_llm_output(dumped)
                except Exception:
                    pass

        # 4) 尝试对象属性
        if hasattr(llm_output, "__dict__"):
            try:
                payload = {
                    k: v for k, v in vars(llm_output).items()
                    if not k.startswith("_")
                }
                if payload:
                    return self._extract_json_from_llm_output(payload)
            except Exception:
                pass

        # 5) 最终兜底 str()
        return self._parse_json_text(str(llm_output))

    def _parse_json_text(self, text: str) -> Dict[str, Any]:
        if not text or not text.strip():
            raise ValueError("Empty LLM text output.")

        cleaned = text.strip()

        # 去 markdown fence
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

        # 直接 parse
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

        # 提取第一个 JSON object
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            candidate = match.group(0).strip()
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass

        raise ValueError("Failed to parse JSON from LLM text output.")

    def _extract_text_from_nested_payload(self, payload: Dict[str, Any]) -> Optional[str]:
        direct_keys = ["result", "text", "content", "message", "output", "response", "answer"]
        for key in direct_keys:
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value

        if isinstance(payload.get("message"), dict):
            msg = payload["message"]
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return content

        if isinstance(payload.get("choices"), list) and payload["choices"]:
            first = payload["choices"][0]
            if isinstance(first, dict):
                if isinstance(first.get("text"), str):
                    return first["text"]

                message = first.get("message")
                if isinstance(message, dict):
                    content = message.get("content")
                    if isinstance(content, str):
                        return content

                delta = first.get("delta")
                if isinstance(delta, dict):
                    content = delta.get("content")
                    if isinstance(content, str):
                        return content

        if isinstance(payload.get("data"), dict):
            nested = self._extract_text_from_nested_payload(payload["data"])
            if nested:
                return nested

        return None

    def _looks_like_parse_payload(self, payload: Dict[str, Any]) -> bool:
        expected = {"entities", "intents", "constraints", "query_units"}
        return len(expected.intersection(set(payload.keys()))) >= 2

    def _sanitize_parse_result(
        self,
        result: Dict[str, Any],
        raw_query: str,
    ) -> Dict[str, Any]:
        if not isinstance(result, dict):
            raise TypeError("Sanitized parse result must be a dict.")

        entities = self._normalize_entities(result.get("entities", []))
        intents = self._normalize_intents(result.get("intents", []))
        constraints = self._normalize_constraints(result.get("constraints", {}))
        semantic_tags = self._normalize_string_list(result.get("semantic_tags", []))

        query_units = self._coerce_query_units(
            raw_query=raw_query,
            query_units=result.get("query_units"),
            entities=entities,
            intents=intents,
            constraints=constraints,
        )

        if not semantic_tags:
            semantic_tags = self._build_semantic_tags(
                entities=entities,
                intents=intents,
                constraints=constraints,
            )

        return {
            "entities": entities,
            "intents": intents,
            "constraints": constraints,
            "semantic_tags": semantic_tags,
            "needs_disambiguation": bool(result.get("needs_disambiguation", False)),
            "confidence": self._safe_confidence(
                result.get("confidence"),
                fallback=0.85 if entities or intents else 0.60,
            ),
            "query_units": query_units,
            "metadata": result.get("metadata", {}) or {},
        }

    def _merge_rule_and_llm_results(
        self,
        raw_query: str,
        rule_result: Dict[str, Any],
        llm_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        llm_result = self._sanitize_parse_result(llm_result, raw_query)

        rule_entities = self._normalize_entities(rule_result.get("entities", []))
        llm_entities = self._normalize_entities(llm_result.get("entities", []))
        entities = self._merge_string_lists(rule_entities, llm_entities)

        rule_intents = self._normalize_intents(rule_result.get("intents", []))
        llm_intents = self._normalize_intents(llm_result.get("intents", []))
        intents = self._merge_string_lists(rule_intents, llm_intents)

        constraints = dict(rule_result.get("constraints", {}) or {})
        constraints.update(llm_result.get("constraints", {}) or {})

        semantic_tags = self._merge_string_lists(
            self._normalize_string_list(rule_result.get("semantic_tags", [])),
            self._normalize_string_list(llm_result.get("semantic_tags", [])),
        )

        if not semantic_tags:
            semantic_tags = self._build_semantic_tags(
                entities=entities,
                intents=intents,
                constraints=constraints,
            )

        llm_query_units = llm_result.get("query_units", [])
        if llm_query_units:
            query_units = self._coerce_query_units(
                raw_query=raw_query,
                query_units=llm_query_units,
                entities=entities,
                intents=intents,
                constraints=constraints,
            )
        else:
            query_units = self._build_query_units(
                entities=entities,
                intents=intents,
                constraints=constraints,
            )

        return {
            "entities": entities,
            "intents": intents,
            "constraints": constraints,
            "semantic_tags": semantic_tags,
            "needs_disambiguation": bool(rule_result.get("needs_disambiguation", False))
            or bool(llm_result.get("needs_disambiguation", False)),
            "confidence": min(
                1.0,
                max(
                    self._safe_confidence(rule_result.get("confidence"), 0.5),
                    self._safe_confidence(llm_result.get("confidence"), 0.5),
                ),
            ),
            "query_units": query_units,
            "metadata": {
                "merge_strategy": "rule_plus_llm_union",
                "rule_entities": rule_entities,
                "llm_entities": llm_entities,
                "rule_intents": rule_intents,
                "llm_intents": llm_intents,
            },
        }

    # ------------------------------------------------------------------
    # Original Rule-Based Core Parsing Logic
    # ------------------------------------------------------------------

    def _extract_entities(self, query: str) -> List[str]:
        candidates = re.findall(r"\b[A-Z][A-Z0-9\-]{1,15}\b", query)

        seen = set()
        entities: List[str] = []
        for item in candidates:
            item = item.strip()
            if not item:
                continue
            if item not in seen:
                seen.add(item)
                entities.append(item)

        return entities

    def _detect_intents(self, query: str) -> List[str]:
        q = query.lower()
        intents: List[str] = []

        intent_rules: List[Tuple[str, List[str]]] = [
            ("alias_search", ["别名", "alias", "aliases", "symbol", "同义名"]),
            ("disease_association", ["疾病", "disease", "association", "相关疾病", "关联疾病", "致病"]),
            ("evidence_search", ["证据", "evidence", "文献", "paper", "reference", "出处"]),
            ("phenotype_association", ["表型", "phenotype", "症状", "临床表现"]),
            ("summary", ["summary", "简介", "总结", "概述", "介绍"]),
            ("position", ["位置", "染色体位置", "position", "location", "locus"]),
            ("drug_connection", ["药物", "drug", "药物关系", "药物关联"]),
            ("lof_score", ["lof", "loss of function", "功能缺失", "约束分数", "score"]),
            ("obscure_search", ["模糊", "obscure", "fuzzy"]),
            ("gene_search", ["gene", "基因", "查", "search", "查询"]),
        ]

        for intent_name, keywords in intent_rules:
            for keyword in keywords:
                if keyword.lower() in q:
                    intents.append(intent_name)
                    break

        if not intents:
            intents.append("gene_search")

        unique_intents: List[str] = []
        seen = set()
        for intent in intents:
            if intent not in seen:
                seen.add(intent)
                unique_intents.append(intent)

        return unique_intents

    def _extract_constraints(self, query: str) -> Dict[str, Any]:
        constraints: Dict[str, Any] = {}

        disease_focus_patterns = [
            r"重点看(.+)",
            r"重点关注(.+)",
            r"聚焦(.+)",
            r"focus on (.+)",
        ]
        for pattern in disease_focus_patterns:
            match = re.search(pattern, query, flags=re.IGNORECASE)
            if match:
                value = match.group(1).strip(" ，。,.;；")
                if value:
                    constraints["focus"] = value
                    break

        q_lower = query.lower()

        if "human" in q_lower or "人类" in query:
            constraints["species"] = "human"
        elif "mouse" in q_lower or "小鼠" in query:
            constraints["species"] = "mouse"

        topk_match = re.search(r"(top\s*|前)(\d{1,3})", query, flags=re.IGNORECASE)
        if topk_match:
            try:
                constraints["top_k"] = int(topk_match.group(2))
            except Exception:
                pass

        return constraints

    def _build_query_units(
        self,
        entities: List[str],
        intents: List[str],
        constraints: Dict[str, Any],
    ) -> List[QueryUnit]:
        query_units: List[QueryUnit] = []

        if not entities:
            for intent in intents:
                query_units.append(
                    QueryUnit(
                        entity_text="",
                        intent=intent,
                        entity_type=None,
                        normalized_entity=None,
                        constraints=constraints.copy(),
                        metadata={"unit_type": "intent_only"},
                    )
                )
            return query_units

        for entity in entities:
            for intent in intents:
                query_units.append(
                    QueryUnit(
                        entity_text=entity,
                        intent=intent,
                        entity_type="gene",
                        normalized_entity=entity,
                        constraints=constraints.copy(),
                        metadata={"unit_type": "entity_intent_pair"},
                    )
                )

        return query_units

    def _build_semantic_tags(
        self,
        entities: List[str],
        intents: List[str],
        constraints: Dict[str, Any],
    ) -> List[str]:
        tags: List[str] = ["gene_query"]

        if len(entities) > 1:
            tags.append("multi_entity")

        if len(intents) > 1:
            tags.append("multi_intent")

        if constraints:
            tags.append("has_constraints")

        if not entities:
            tags.append("entity_missing")

        return tags

    def _needs_disambiguation(self, entities: List[str], intents: List[str]) -> bool:
        if not entities and len(intents) > 0:
            return True
        return False

    def _estimate_confidence(
        self,
        entities: List[str],
        intents: List[str],
        query_units: List[QueryUnit],
    ) -> float:
        if entities and intents and query_units:
            return 0.92
        if intents and query_units:
            return 0.75
        return 0.50

    # ------------------------------------------------------------------
    # Normalization / coercion helpers
    # ------------------------------------------------------------------

    def _normalize_entities(self, entities: Any) -> List[str]:
        if entities is None:
            return []

        if isinstance(entities, str):
            entities = [entities]

        if not isinstance(entities, list):
            return []

        cleaned: List[str] = []
        seen = set()

        for item in entities:
            if item is None:
                continue
            text = str(item).strip()
            if not text:
                continue
            if re.fullmatch(r"[A-Za-z][A-Za-z0-9\-]{1,15}", text):
                normalized = text.upper()
            else:
                normalized = text

            if normalized not in seen:
                seen.add(normalized)
                cleaned.append(normalized)

        return cleaned

    def _normalize_intents(self, intents: Any) -> List[str]:
        allowed_alias_map = {
            "alias": "alias_search",
            "aliases": "alias_search",
            "synonym": "alias_search",
            "synonyms": "alias_search",
            "disease": "disease_association",
            "disease_search": "disease_association",
            "evidence": "evidence_search",
            "literature": "literature_search",
            "paper_search": "literature_search",
            "paper": "literature_search",
            "summary_search": "summary",
            "desc": "summary",
            "phenotype": "phenotype_association",
            "drug": "drug_connection",
            "location": "position",
            "gene": "gene_search",
        }

        if intents is None:
            return []

        if isinstance(intents, str):
            intents = [intents]

        if not isinstance(intents, list):
            return []

        out: List[str] = []
        seen = set()

        for item in intents:
            if item is None:
                continue
            val = str(item).strip().lower()
            if not val:
                continue

            val = allowed_alias_map.get(val, val)

            if val not in seen:
                seen.add(val)
                out.append(val)

        return out

    def _normalize_constraints(self, constraints: Any) -> Dict[str, Any]:
        if constraints is None:
            return {}
        if isinstance(constraints, dict):
            return constraints
        return {}

    def _normalize_string_list(self, values: Any) -> List[str]:
        if values is None:
            return []
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, list):
            return []

        out: List[str] = []
        seen = set()
        for v in values:
            if v is None:
                continue
            s = str(v).strip()
            if not s:
                continue
            if s not in seen:
                seen.add(s)
                out.append(s)
        return out

    def _merge_string_lists(self, left: List[str], right: List[str]) -> List[str]:
        out: List[str] = []
        seen = set()

        for item in left + right:
            if item not in seen:
                seen.add(item)
                out.append(item)

        return out

    def _safe_confidence(self, value: Any, fallback: float = 0.5) -> float:
        try:
            conf = float(value)
        except Exception:
            conf = float(fallback)

        if conf < 0.0:
            return 0.0
        if conf > 1.0:
            return 1.0
        return conf

    def _coerce_query_units(
        self,
        raw_query: str,
        query_units: Any,
        entities: List[str],
        intents: List[str],
        constraints: Dict[str, Any],
    ) -> List[QueryUnit]:
        if not query_units:
            return self._build_query_units(
                entities=entities,
                intents=intents,
                constraints=constraints,
            )

        if not isinstance(query_units, list):
            return self._build_query_units(
                entities=entities,
                intents=intents,
                constraints=constraints,
            )

        output: List[QueryUnit] = []

        for unit in query_units:
            if isinstance(unit, QueryUnit):
                output.append(unit)
                continue

            if isinstance(unit, dict):
                entity_text = str(unit.get("entity_text", "") or "").strip()
                intent = str(unit.get("intent", "") or "").strip()
                entity_type = unit.get("entity_type")
                normalized_entity = unit.get("normalized_entity")
                unit_constraints = unit.get("constraints", {})
                metadata = unit.get("metadata", {}) or {}

                if not intent:
                    continue

                if entity_type is not None:
                    entity_type = str(entity_type).strip() or None

                if normalized_entity is not None:
                    normalized_entity = str(normalized_entity).strip() or None

                if not isinstance(unit_constraints, dict):
                    unit_constraints = constraints.copy()

                if not isinstance(metadata, dict):
                    metadata = {"raw_metadata": metadata}

                output.append(
                    QueryUnit(
                        entity_text=entity_text,
                        intent=intent,
                        entity_type=entity_type,
                        normalized_entity=normalized_entity,
                        constraints=unit_constraints,
                        metadata=metadata,
                    )
                )

        if output:
            return output

        return self._build_query_units(
            entities=entities,
            intents=intents,
            constraints=constraints,
        )


# ----------------------------------------------------------------------
# Local test
# ----------------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("ParseQueryNode Test")
    print("=" * 60)

    from AGT.branches.gene_data.schemas.request_schema import GeneDataRequest
    from AGT.branches.gene_data.schemas.state_schema import GeneDataState

    class FakePromptRunner:
        def run_json(self, system_prompt: Any, user_prompt: Any) -> Dict[str, Any]:
            return {
                "entities": ["TP53", "BRCA1"],
                "intents": ["alias_search", "disease_association"],
                "constraints": {"focus": "乳腺癌"},
                "semantic_tags": [
                    "gene_query",
                    "multi_entity",
                    "multi_intent",
                    "has_constraints",
                ],
                "needs_disambiguation": False,
                "confidence": 0.97,
                "query_units": [
                    {
                        "entity_text": "TP53",
                        "intent": "alias_search",
                        "entity_type": "gene",
                        "normalized_entity": "TP53",
                        "constraints": {"focus": "乳腺癌"},
                        "metadata": {"source": "fake_prompt_runner"},
                    }
                ],
                "metadata": {"fake_llm": True},
            }

    class FakeLLMClient:
        def chat_dict(self, system: str, user: str) -> Dict[str, Any]:
            return {
                "success": True,
                "model": "fake-model",
                "messages": [],
                "result": json.dumps(
                    {
                        "entities": ["TP53"],
                        "intents": ["alias_search", "evidence_search"],
                        "constraints": {"focus": "乳腺癌"},
                        "semantic_tags": ["gene_query", "multi_intent", "has_constraints"],
                        "needs_disambiguation": False,
                        "confidence": 0.96,
                        "query_units": [
                            {
                                "entity_text": "TP53",
                                "intent": "alias_search",
                                "entity_type": "gene",
                                "normalized_entity": "TP53",
                                "constraints": {"focus": "乳腺癌"},
                                "metadata": {"source": "fake_llm_client"},
                            },
                            {
                                "entity_text": "TP53",
                                "intent": "evidence_search",
                                "entity_type": "gene",
                                "normalized_entity": "TP53",
                                "constraints": {"focus": "乳腺癌"},
                                "metadata": {"source": "fake_llm_client"},
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
                "usage": None,
                "finish_reason": "stop",
            }

    request = GeneDataRequest(
        query="查 TP53 和 BRCA1 的别名及相关疾病，重点看乳腺癌",
        user_id="demo_user",
        source="local_test",
    )

    state = GeneDataState(
        request=request,
        branch_name="gene_data",
        status="request_received",
    )

    print("\n[1] Rule mode")
    node_rule = ParseQueryNode(
        config={
            "debug": True,
            "parse_mode": "rule",
        }
    )
    state_rule = node_rule.run(state)
    print(state_rule.parsed_query.to_dict() if state_rule.parsed_query else None)

    print("\n[2] Hybrid mode with fake prompt_runner")
    state2 = GeneDataState(
        request=request,
        branch_name="gene_data",
        status="request_received",
    )
    node_hybrid = ParseQueryNode(
        config={
            "debug": True,
            "parse_mode": "hybrid",
        },
        prompt_runner=FakePromptRunner(),
    )
    state_hybrid = node_hybrid.run(state2)
    print(state_hybrid.parsed_query.to_dict() if state_hybrid.parsed_query else None)

    print("\n[3] LLM mode with fake llm_client")
    state3 = GeneDataState(
        request=request,
        branch_name="gene_data",
        status="request_received",
    )
    node_llm = ParseQueryNode(
        config={
            "debug": True,
            "parse_mode": "llm",
            "strict_llm": True,
        },
        llm_client=FakeLLMClient(),
    )
    state_llm = node_llm.run(state3)
    print(state_llm.parsed_query.to_dict() if state_llm.parsed_query else None)

    print("\nState Status:")
    print(state_llm.status)

    print("\nMetadata:")
    print(json.dumps(state_llm.parsed_query.metadata, ensure_ascii=False, indent=2))