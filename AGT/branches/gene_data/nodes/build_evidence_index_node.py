#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.nodes.build_evidence_index_node

build_evidence_index_node.py
============================

职责
----
1. 从 runtime state 中读取:
   - parsed_query
   - normalized_results / raw_results / tool_results
2. 调用:
   - output.evidence_index_builder
   - schemas.evidence_index_schema
3. 生成标准化 evidence_index
4. 写回 runtime state

输入
----
state 尽量兼容以下字段：
- state["parsed_query"] / state.parsed_query
- state["normalized_results"] / state.normalized_results
- state["raw_results"] / state.raw_results
- state["tool_results"] / state.tool_results
- state["request"] / state.request
- state["meta"] / state.meta
- state["errors"] / state.errors
- state["trace"] / state.trace

输出
----
写入：
- state["evidence_index"] / state.evidence_index
- state["meta"]["build_evidence_index_node"] / state.meta["build_evidence_index_node"]
- state["errors"] / state.errors   (若失败)
- state["status"] / state.status   (成功时尽量写为 evidence_index_built)

设计原则
--------
- 兼容 dict-style state 与 dataclass/object-style state
- 不强依赖 BaseNode
- 支持 fallback empty evidence index
- 不破坏当前 runtime 的 trace 结构（runtime 外层已统一管理 trace）
- 优先使用 normalized_results
- 优先走新版 EvidenceIndexBuilder.build_from_normalized_results(...)
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# 兼容单文件直接运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from AGT.branches.gene_data.output import EvidenceIndexBuilder
from AGT.branches.gene_data.schemas.evidence_index_schema import (
    EvidenceIndex,
    make_empty_evidence_index,
)


class BuildEvidenceIndexNodeError(Exception):
    """Base exception for build_evidence_index_node."""


class BuildEvidenceIndexNode:
    """
    Evidence index build node for gene_data branch.
    """

    NODE_NAME = "build_evidence_index_node"

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        debug: bool = False,
    ) -> None:
        self.config = config or {}
        self.debug = debug

        builder_cfg = self._extract_builder_config(self.config)
        self.builder = EvidenceIndexBuilder(
            debug=debug,
            max_items=builder_cfg.get("max_items", 100),
            max_text_len=builder_cfg.get("max_text_len", 1600),
            max_alias_items_per_result=builder_cfg.get("max_alias_items_per_result", 12),
            max_disease_items_per_result=builder_cfg.get("max_disease_items_per_result", 25),
            max_phenotype_items_per_result=builder_cfg.get("max_phenotype_items_per_result", 25),
            max_drug_items_per_result=builder_cfg.get("max_drug_items_per_result", 20),
            max_literature_items_per_result=builder_cfg.get("max_literature_items_per_result", 20),
        )

    # ------------------------------------------------------------------
    # Public APIs
    # ------------------------------------------------------------------
    def run(self, state: Union[Dict[str, Any], Any]) -> Union[Dict[str, Any], Any]:
        if state is None:
            raise BuildEvidenceIndexNodeError("state cannot be None")

        self._ensure_state_containers(state)

        parsed_query = self._to_dict(self._state_get(state, "parsed_query", {})) or {}
        query = self._extract_query_from_state(state, parsed_query)
        intent = self._extract_intent(parsed_query)
        gene = self._extract_gene(parsed_query, state)

        result_source = self._extract_result_source_from_state(state)
        source_name = result_source["source_name"]
        payload = result_source["payload"]

        node_meta: Dict[str, Any] = {
            "node": self.NODE_NAME,
            "ok": True,
            "query": query,
            "intent": intent,
            "gene": gene,
            "source_name": source_name,
            "used_fallback": False,
            "payload_type": type(payload).__name__ if payload is not None else "NoneType",
            "item_count": 0,
            "endpoint_count": 0,
            "citation_count": 0,
            "index_type": None,
        }

        if self._is_empty_value(payload):
            fallback = self._build_empty_fallback(
                query=query,
                intent=intent,
                gene=gene,
            )
            fallback_dict = self._normalize_index_output(fallback)
            self._state_set(state, "evidence_index", fallback_dict)
            self._safe_set_status(state, "evidence_index_built")

            node_meta["used_fallback"] = True
            node_meta["reason"] = "No usable results found in state; empty evidence index used."
            node_meta["item_count"] = len(fallback_dict.get("items", []))
            node_meta["endpoint_count"] = len(fallback_dict.get("endpoint_groups", {}))
            node_meta["citation_count"] = len(fallback_dict.get("items", []))

            self._write_node_meta(state, node_meta)

            if self.debug:
                self._log(
                    "run fallback(empty) due to missing result payload",
                    extra={
                        "query": query,
                        "intent": intent,
                        "gene": gene,
                        "source_name": source_name,
                    },
                )

            return state

        try:
            index = self._build_index_with_best_effort(
                payload=payload,
                query=query,
                intent=intent,
                gene=gene,
                state=state,
            )

            index_dict = self._normalize_index_output(index)
            self._state_set(state, "evidence_index", index_dict)
            self._safe_set_status(state, "evidence_index_built")

            node_meta["index_type"] = type(index).__name__
            node_meta["item_count"] = len(index_dict.get("items", []))
            node_meta["endpoint_count"] = len(index_dict.get("endpoint_groups", {}))
            node_meta["citation_count"] = len(index_dict.get("items", []))
            node_meta["source_summary"] = self._summarize_evidence_index(index_dict)

            self._write_node_meta(state, node_meta)

            if self.debug:
                self._log(
                    "run success",
                    extra={
                        "query": query,
                        "intent": intent,
                        "gene": gene,
                        "source_name": source_name,
                        "item_count": node_meta["item_count"],
                        "endpoint_count": node_meta["endpoint_count"],
                    },
                )

            return state

        except Exception as exc:
            fallback = self._build_empty_fallback(
                query=query,
                intent=intent,
                gene=gene,
            )
            fallback_dict = self._normalize_index_output(fallback)
            self._state_set(state, "evidence_index", fallback_dict)
            self._safe_set_status(state, "evidence_index_built")

            self._append_error(
                state,
                {
                    "node": self.NODE_NAME,
                    "type": type(exc).__name__,
                    "message": str(exc),
                },
            )

            node_meta["ok"] = False
            node_meta["used_fallback"] = True
            node_meta["reason"] = "Evidence index build failed; empty evidence index used."
            node_meta["error"] = str(exc)
            node_meta["item_count"] = len(fallback_dict.get("items", []))
            node_meta["endpoint_count"] = len(fallback_dict.get("endpoint_groups", {}))
            node_meta["citation_count"] = len(fallback_dict.get("items", []))

            self._write_node_meta(state, node_meta)

            if self.debug:
                self._log_exception("run failed; fallback used", exc)

            return state

    def invoke(self, state: Union[Dict[str, Any], Any]) -> Union[Dict[str, Any], Any]:
        return self.run(state)

    # ------------------------------------------------------------------
    # Internal core
    # ------------------------------------------------------------------
    def _build_index_with_best_effort(
        self,
        *,
        payload: Any,
        query: str,
        intent: str,
        gene: str,
        state: Union[Dict[str, Any], Any],
    ) -> Any:
        payload_is_list = isinstance(payload, list)
        payload_is_dict = isinstance(payload, dict)

        if payload_is_list and hasattr(self.builder, "build_from_normalized_results"):
            return self.builder.build_from_normalized_results(
                normalized_results=payload,
                query=query,
                intent=intent,
                gene=gene,
            )

        if payload_is_dict and hasattr(self.builder, "build"):
            return self.builder.build(
                query=query,
                intent=intent,
                gene=gene,
                raw_results=payload,
            )

        if hasattr(self.builder, "build_from_state"):
            state_for_builder = self._materialize_state_for_builder(
                state=state,
                query=query,
                intent=intent,
                gene=gene,
                payload=payload,
            )
            return self.builder.build_from_state(state_for_builder)

        raise BuildEvidenceIndexNodeError(
            "EvidenceIndexBuilder has no compatible build entry for current payload."
        )

    def _extract_result_source_from_state(
        self,
        state: Union[Dict[str, Any], Any],
    ) -> Dict[str, Any]:
        """
        Priority:
        1. normalized_results
        2. raw_results
        3. tool_results
        """
        for key in ("normalized_results", "raw_results", "tool_results"):
            value = self._state_get(state, key)
            if isinstance(value, (dict, list)) and value:
                return {
                    "source_name": key,
                    "payload": self._to_dict(value),
                }

        return {
            "source_name": "none",
            "payload": None,
        }

    def _materialize_state_for_builder(
        self,
        *,
        state: Union[Dict[str, Any], Any],
        query: str,
        intent: str,
        gene: str,
        payload: Any,
    ) -> Dict[str, Any]:
        parsed_query = self._to_dict(self._state_get(state, "parsed_query", {})) or {}
        request = self._to_dict(self._state_get(state, "request", {})) or {}
        meta = self._to_dict(self._state_get(state, "meta", {})) or {}

        parsed_query.setdefault("raw_query", query)
        if gene and "gene" not in parsed_query:
            parsed_query["gene"] = gene

        if intent:
            if "intent" not in parsed_query:
                parsed_query["intent"] = intent
            if "intents" not in parsed_query:
                parsed_query["intents"] = [intent]

        out = {
            "request": request,
            "parsed_query": parsed_query,
            "meta": meta,
            "normalized_results": payload if isinstance(payload, list) else [],
            "raw_results": payload if isinstance(payload, dict) else {},
            "tool_results": {},
            "query": query,
            "raw_query": query,
        }
        return out

    def _normalize_index_output(self, index: Any) -> Dict[str, Any]:
        if index is None:
            return make_empty_evidence_index(query="", intent="", gene="")

        if isinstance(index, dict):
            return index

        if isinstance(index, EvidenceIndex):
            return index.to_dict()

        if hasattr(index, "to_dict") and callable(getattr(index, "to_dict")):
            try:
                return index.to_dict()
            except Exception:
                pass

        if hasattr(index, "model_dump") and callable(getattr(index, "model_dump")):
            try:
                return index.model_dump()
            except Exception:
                pass

        if hasattr(index, "dict") and callable(getattr(index, "dict")):
            try:
                return index.dict()
            except Exception:
                pass

        obj = self._to_dict(index)
        if isinstance(obj, dict):
            return obj

        raise BuildEvidenceIndexNodeError(
            f"Unable to normalize evidence index output of type: {type(index).__name__}"
        )

    def _build_empty_fallback(
        self,
        *,
        query: str,
        intent: str,
        gene: str,
    ) -> Dict[str, Any]:
        return make_empty_evidence_index(
            query=query,
            intent=intent,
            gene=gene,
        )

    def _summarize_evidence_index(self, index_dict: Dict[str, Any]) -> Dict[str, Any]:
        items = index_dict.get("items", [])
        endpoint_groups = index_dict.get("endpoint_groups", {})
        preview = []
        if isinstance(items, list):
            for row in items[:5]:
                if isinstance(row, dict):
                    preview.append(
                        {
                            "citation_label": row.get("citation_label"),
                            "endpoint": row.get("endpoint"),
                            "title": row.get("title"),
                        }
                    )
        return {
            "item_count": len(items) if isinstance(items, list) else 0,
            "endpoint_count": len(endpoint_groups) if isinstance(endpoint_groups, dict) else 0,
            "preview": preview,
        }

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------
    def _state_get(self, state: Union[Dict[str, Any], Any], name: str, default: Any = None) -> Any:
        if isinstance(state, dict):
            return state.get(name, default)
        return getattr(state, name, default)

    def _state_set(self, state: Union[Dict[str, Any], Any], name: str, value: Any) -> None:
        if isinstance(state, dict):
            state[name] = value
        else:
            setattr(state, name, value)

    def _extract_query_from_state(
        self,
        state: Union[Dict[str, Any], Any],
        parsed_query: Dict[str, Any],
    ) -> str:
        if isinstance(parsed_query, dict):
            for key in ("raw_query", "query"):
                value = parsed_query.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()

        request = self._to_dict(self._state_get(state, "request", {})) or {}
        if isinstance(request, dict):
            for key in ("query", "user_query", "text", "input"):
                value = request.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()

        for key in ("query", "raw_query", "user_query", "input_text"):
            value = self._state_get(state, key)
            if isinstance(value, str) and value.strip():
                return value.strip()

        return ""

    def _extract_intent(self, parsed_query: Dict[str, Any]) -> str:
        if not isinstance(parsed_query, dict):
            return ""

        intents = parsed_query.get("intents")
        if isinstance(intents, list) and intents:
            first = intents[0]
            return str(first).strip() if first is not None else ""

        intent = parsed_query.get("intent")
        if intent is not None:
            return str(intent).strip()

        return ""

    def _extract_gene(
        self,
        parsed_query: Dict[str, Any],
        state: Union[Dict[str, Any], Any],
    ) -> str:
        if isinstance(parsed_query, dict):
            for key in ("gene", "gene_symbol", "symbol", "genename", "gene_name"):
                value = parsed_query.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()

            entities = parsed_query.get("entities")
            if isinstance(entities, list):
                for x in entities:
                    if isinstance(x, str) and x.strip():
                        return x.strip()

        for container_name in ("normalized_results", "raw_results", "tool_results"):
            container = self._to_dict(self._state_get(state, container_name))
            gene = self._extract_gene_from_payload(container)
            if gene:
                return gene

        return ""

    def _extract_gene_from_payload(self, payload: Any) -> str:
        payload = self._to_dict(payload)

        if isinstance(payload, list):
            for item in payload:
                item = self._to_dict(item) or {}
                for key in ("query_gene", "gene", "gene_symbol", "symbol", "genename", "gene_name"):
                    value = item.get(key)
                    if isinstance(value, str) and value.strip():
                        return value.strip()

        if isinstance(payload, dict):
            for key in ("query_gene", "gene", "gene_symbol", "symbol", "genename", "gene_name"):
                value = payload.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()

            for list_key in ("items", "results", "records", "rows"):
                value = payload.get(list_key)
                if isinstance(value, list):
                    gene = self._extract_gene_from_payload(value)
                    if gene:
                        return gene

        return ""

    def _ensure_state_containers(self, state: Union[Dict[str, Any], Any]) -> None:
        errors = self._state_get(state, "errors")
        if not isinstance(errors, list):
            self._state_set(state, "errors", [])

        meta = self._state_get(state, "meta")
        if not isinstance(meta, dict):
            self._state_set(state, "meta", {})

    def _append_error(self, state: Union[Dict[str, Any], Any], error_item: Any) -> None:
        errors = self._state_get(state, "errors")
        if not isinstance(errors, list):
            errors = []
            self._state_set(state, "errors", errors)
        errors.append(error_item)

    def _write_node_meta(
        self,
        state: Union[Dict[str, Any], Any],
        node_meta: Dict[str, Any],
    ) -> None:
        meta = self._state_get(state, "meta")
        if not isinstance(meta, dict):
            meta = {}
            self._state_set(state, "meta", meta)
        meta[self.NODE_NAME] = node_meta

    def _safe_set_status(self, state: Union[Dict[str, Any], Any], value: str) -> None:
        try:
            self._state_set(state, "status", value)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Config helpers
    # ------------------------------------------------------------------
    def _extract_builder_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(config, dict):
            return {}

        if isinstance(config.get("evidence_index_builder"), dict):
            return config["evidence_index_builder"]

        runtime_cfg = config.get("runtime")
        if isinstance(runtime_cfg, dict) and isinstance(runtime_cfg.get("evidence_index_builder"), dict):
            return runtime_cfg["evidence_index_builder"]

        return {}

    # ------------------------------------------------------------------
    # Generic utils
    # ------------------------------------------------------------------
    def _to_dict(self, obj: Any) -> Any:
        if obj is None:
            return None

        if isinstance(obj, dict):
            return {k: self._to_dict(v) for k, v in obj.items()}

        if isinstance(obj, (list, tuple)):
            return [self._to_dict(x) for x in obj]

        if hasattr(obj, "model_dump") and callable(getattr(obj, "model_dump")):
            try:
                return obj.model_dump()
            except Exception:
                pass

        if hasattr(obj, "dict") and callable(getattr(obj, "dict")):
            try:
                return obj.dict()
            except Exception:
                pass

        if hasattr(obj, "to_dict") and callable(getattr(obj, "to_dict")):
            try:
                return obj.to_dict()
            except Exception:
                pass

        if hasattr(obj, "__dict__"):
            try:
                return {
                    k: self._to_dict(v)
                    for k, v in vars(obj).items()
                    if not k.startswith("_")
                }
            except Exception:
                pass

        return obj

    def _is_empty_value(self, value: Any) -> bool:
        return value is None or value == "" or value == [] or value == {}

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    def _log(self, msg: str, extra: Optional[Dict[str, Any]] = None) -> None:
        if extra:
            print(f"[BuildEvidenceIndexNode][INFO] {msg} | {json.dumps(extra, ensure_ascii=False)}")
        else:
            print(f"[BuildEvidenceIndexNode][INFO] {msg}")

    def _log_exception(self, msg: str, exc: Exception) -> None:
        print(f"[BuildEvidenceIndexNode][ERROR] {msg}: {exc}")
        print(traceback.format_exc())


# ----------------------------------------------------------------------
# Local smoke test
# ----------------------------------------------------------------------
def _demo_dict_state_with_normalized_list() -> None:
    print("=" * 80)
    print("BuildEvidenceIndexNode Demo: dict state + normalized_results(list)")
    print("=" * 80)

    node = BuildEvidenceIndexNode(config={}, debug=True)

    state = {
        "request": {
            "query": "帮我查 TP53 的别名、相关疾病和证据，聚焦乳腺癌"
        },
        "parsed_query": {
            "raw_query": "帮我查 TP53 的别名、相关疾病和证据，聚焦乳腺癌",
            "intents": ["alias_search", "disease_association", "evidence_search"],
            "entities": ["TP53"],
            "constraints": {"focus": "breast cancer"},
        },
        "normalized_results": [
            {
                "endpoint": "gene_alias_search",
                "category": "alias_candidate",
                "query_gene": "TP53",
                "summary": "Found alias candidate items.",
                "items": [
                    {"gene": "TP53", "matched_symbol": "P53", "gene_id": "TP53"},
                    {"gene": "TP53", "matched_symbol": "BCC7", "gene_id": "TP53"},
                ],
                "source": {"endpoint_name": "gene_alias_search"},
            },
            {
                "endpoint": "gene_literature",
                "category": "literature",
                "query_gene": "TP53",
                "items": [
                    {
                        "title": "TP53 and breast cancer",
                        "abstract": "TP53 mutations are common in breast cancer.",
                        "pub_year": 2024,
                        "pmid": "12345678",
                        "rank": 1,
                    }
                ],
                "source": {"endpoint_name": "gene_literature"},
            },
        ],
        "errors": [],
        "meta": {},
        "trace": [],
    }

    result = node.run(state)
    print(json.dumps(result.get("evidence_index", {}), ensure_ascii=False, indent=2))
    print(json.dumps(result.get("meta", {}).get("build_evidence_index_node", {}), ensure_ascii=False, indent=2))


def _demo_dict_state_with_legacy_raw_dict() -> None:
    print("\n" + "=" * 80)
    print("BuildEvidenceIndexNode Demo: dict state + legacy raw_results(dict)")
    print("=" * 80)

    node = BuildEvidenceIndexNode(config={}, debug=True)

    state = {
        "parsed_query": {
            "intent": "gene_position",
            "gene": "BRCA1",
            "raw_query": "Where is BRCA1 located?",
        },
        "raw_results": {
            "gene_position": {
                "success": True,
                "response": {
                    "chromosome": "17",
                    "start": 43044295,
                    "end": 43125482,
                    "strand": "-",
                }
            }
        },
        "errors": [],
        "meta": {},
        "trace": [],
    }

    result = node.run(state)
    print(json.dumps(result.get("evidence_index", {}), ensure_ascii=False, indent=2))
    print(json.dumps(result.get("meta", {}).get("build_evidence_index_node", {}), ensure_ascii=False, indent=2))


def _demo_object_state() -> None:
    print("\n" + "=" * 80)
    print("BuildEvidenceIndexNode Demo: object-style state")
    print("=" * 80)

    class DummyState:
        def __init__(self) -> None:
            self.request = {"query": "Tell me about EGFR"}
            self.parsed_query = {
                "intent": "gene_summary",
                "gene": "EGFR",
                "raw_query": "Tell me about EGFR",
            }
            self.normalized_results = []
            self.raw_results = {
                "gene_summary": {
                    "name": "EGFR",
                    "summary": "EGFR is a receptor tyrosine kinase.",
                }
            }
            self.tool_results = {}
            self.errors = []
            self.meta = {}
            self.trace = []
            self.status = "results_normalized"

    state = DummyState()
    node = BuildEvidenceIndexNode(config={}, debug=True)
    result = node.run(state)

    print(json.dumps(getattr(result, "evidence_index", {}), ensure_ascii=False, indent=2))
    print(json.dumps(getattr(result, "meta", {}).get("build_evidence_index_node", {}), ensure_ascii=False, indent=2))
    print(getattr(result, "status", ""))


if __name__ == "__main__":
    print("=== build_evidence_index_node.py Demo ===")

    try:
        _demo_dict_state_with_normalized_list()
    except Exception as e:
        print(f"[WARN] _demo_dict_state_with_normalized_list failed: {e}")

    try:
        _demo_dict_state_with_legacy_raw_dict()
    except Exception as e:
        print(f"[WARN] _demo_dict_state_with_legacy_raw_dict failed: {e}")

    try:
        _demo_object_state()
    except Exception as e:
        print(f"[WARN] _demo_object_state failed: {e}")