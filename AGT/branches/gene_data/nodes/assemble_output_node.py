#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Gene Data Assemble Output Node

assemble_output_node.py
=======================

职责
----
1. 从 state 中读取 request / plan / slot_status / raw_results / normalized_results / errors
2. 汇总 node 执行情况
3. 生成统一 output_schema 风格的最终输出
4. 写回 state.output
5. 在保留原有 rule-based assemble trail 的基础上，增加：
   - evidence index builder
   - citation mapper
   - response builder
   - LLM-enhanced answer composition / final response refinement

设计原则
--------
- 本节点不负责执行工具
- 本节点不负责归一化原始结果
- 本节点只负责把当前 state 组装成最终输出
- 从 normalize_results_node 之后，优先只消费 normalized_results
- 尽量不再重新理解 gene_associated_diseases 的原始多源异构 payload
- 优先保留原始结构化 output trail
- 优先保留原先 state.output / draft_answer / final_response 的行为
- builder 作为增强层，不破坏旧 trail
- LLM 仅作为增强层，用于：
  * compose draft answer
  * refine final response
- 即使 evidence/citation/LLM 失败，也不影响基础结构化 output 生成

当前版本（与新版 normalize_results_node / evidence_index_builder 对齐）
------------------------------------------------------------------
normalized_results 单项推荐结构：
{
  "endpoint": "...",
  "category": "...",
  "shape": "...",
  "success": True,
  "query_gene": "...",
  "count": 0,
  "items": [],
  "groups": {},
  "stats": {},
  "highlights": [],
  "summary": "...",
  "source": {...},
  "error": {...},
  "metadata": {...}
}

本节点优先使用：
- item["summary"]
- item["highlights"]
- state.meta["normalized_merged_view"]
- state.evidence_index
- state.citations
"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, List, Optional

from AGT.branches.gene_data.schemas.state_schema import GeneDataState
from AGT.branches.gene_data.schemas.plan_schema import ExecutionPlan, PlanTask
from AGT.branches.gene_data.prompts import (
    build_compose_answer_prompt_bundle,
    build_final_response_prompt_bundle,
)
from AGT.branches.gene_data.output import (
    EvidenceIndexBuilder,
    CitationMapper,
    build_gene_data_output,
    build_rule_based_answer,
)


class AssembleOutputNode:
    """
    Assemble final output from current GeneDataState.

    Strategy
    --------
    1. Build legacy structured output from state
    2. Build normalized view model from normalized_results
    3. Best-effort build evidence index
    4. Best-effort build citations
    5. Best-effort build rule-based output via response builder
    6. Optionally run LLM compose answer
    7. Optionally run LLM final response refinement
    8. Preserve legacy structured output even if any enhancement step fails
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        llm_client: Optional[Any] = None,
        prompt_runner: Optional[Any] = None,
        evidence_index_builder: Optional[Any] = None,
        citation_mapper: Optional[Any] = None,
    ) -> None:
        self.config = config or {}
        self.llm_client = llm_client
        self.prompt_runner = prompt_runner
        self.evidence_index_builder = evidence_index_builder or EvidenceIndexBuilder()
        self.citation_mapper = citation_mapper or CitationMapper()
        self.debug = bool(self.config.get("debug", False))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, state: GeneDataState) -> GeneDataState:
        """
        Execute assemble_output node.
        """
        self._validate_state(state)

        if state.errors is None:
            state.errors = []
        if state.meta is None:
            state.meta = {}

        node_meta: Dict[str, Any] = {
            "node": "assemble_output_node",
            "ok": True,
            "mode": "rule_first",
            "llm_enabled": self._llm_output_enabled(),
            "llm_used": False,
            "compose_used": False,
            "compose_success": False,
            "final_response_used": False,
            "final_response_success": False,
            "compose_stage": {},
            "final_response_stage": {},
            "evidence_index_stage": {
                "attempted": False,
                "ok": False,
                "reason": "",
                "summary": {},
            },
            "citation_stage": {
                "attempted": False,
                "ok": False,
                "reason": "",
                "summary": {},
            },
            "response_builder_stage": {
                "attempted": False,
                "ok": False,
                "reason": "",
                "summary": {},
            },
        }

        try:
            request_dict = self._to_dict(state.request) or {}
            parsed_query_dict = self._to_dict(state.parsed_query) or {}
            semantic_dict = self._to_dict(getattr(state, "semantic", None)) or {}

            tasks = state.plan.tasks if state.plan and state.plan.tasks else []
            slot_status = self._safe_list(getattr(state, "slot_status", None))
            raw_results = self._safe_list(getattr(state, "raw_results", None))
            normalized_results = self._normalize_final_data(
                getattr(state, "normalized_results", None),
                raw_results,
            )
            errors = self._safe_list(getattr(state, "errors", None))

            plan_summary = self._extract_plan_summary(tasks)
            slot_summary = self._extract_slot_summary(slot_status)
            data_count = self._count_data_items(normalized_results)

            normalized_merged_view = self._get_normalized_merged_view(state)
            view_model = self._build_view_model(
                normalized_results=normalized_results,
                merged_view=normalized_merged_view,
                parsed_query_dict=parsed_query_dict,
            )

            failed_tasks = self._extract_failed_tasks(
                tasks=tasks,
                raw_results=raw_results,
                normalized_results=normalized_results,
            )

            no_errors = len(errors) == 0
            has_data = data_count > 0
            all_ready = (
                plan_summary["total_tasks"] > 0
                and plan_summary["ready_tasks"] == plan_summary["total_tasks"]
            )
            no_failed_tasks = len(failed_tasks) == 0

            success = bool(no_errors and (has_data or (all_ready and no_failed_tasks)))

            message = self._build_message(
                success=success,
                data_count=data_count,
                ready_tasks=plan_summary["ready_tasks"],
                total_tasks=plan_summary["total_tasks"],
                errors=errors,
            )

            preview = self._build_preview(
                normalized_results=normalized_results,
                merged_view=normalized_merged_view,
            )

            output: Dict[str, Any] = {
                "success": success,
                "message": message,
                "data": normalized_results,
                "view_model": view_model,
                "preview": preview,
                "meta": {
                    "branch": "gene_data",
                    "request_id": request_dict.get("request_id"),
                    "request_query": request_dict.get("query"),
                    "intent": self._extract_intent(parsed_query_dict, semantic_dict),
                    "gene_symbol": self._extract_gene_name(parsed_query_dict, normalized_results),
                    "data_count": data_count,
                    "plan_summary": plan_summary,
                    "slot_summary": slot_summary,
                    "failed_tasks": failed_tasks,
                    "normalized_merged_view": normalized_merged_view,
                    "node_meta": {
                        "fill_slots_node": state.meta.get("fill_slots_node"),
                        "execute_tools_node": state.meta.get("execute_tools_node"),
                        "normalize_results_node": state.meta.get("normalize_results_node"),
                        "assemble_output_node": node_meta,
                    },
                },
                "errors": errors,
            }

            # ----------------------------------------------------------
            # Evidence extraction from current state
            # ----------------------------------------------------------
            evidence = self._extract_evidence_from_state(state)

            # ----------------------------------------------------------
            # Build evidence index (best-effort, non-breaking)
            # ----------------------------------------------------------
            evidence_index = self._get_existing_evidence_index(state)

            if evidence_index is not None:
                node_meta["evidence_index_stage"] = {
                    "attempted": False,
                    "ok": True,
                    "reason": "Existing evidence_index found in state.",
                    "summary": self._summarize_evidence_index(evidence_index),
                }
            else:
                node_meta["evidence_index_stage"]["attempted"] = True
                try:
                    evidence_index = self._build_evidence_index(
                        state=state,
                        normalized_results=normalized_results,
                        raw_results=raw_results,
                    )

                    if evidence_index is not None:
                        node_meta["evidence_index_stage"] = {
                            "attempted": True,
                            "ok": True,
                            "reason": "Evidence index built successfully.",
                            "summary": self._summarize_evidence_index(evidence_index),
                        }
                        self._write_state_attr(state, "evidence_index", evidence_index)
                    else:
                        node_meta["evidence_index_stage"] = {
                            "attempted": True,
                            "ok": False,
                            "reason": "Evidence index builder returned empty result.",
                            "summary": {},
                        }

                except Exception as e:
                    node_meta["evidence_index_stage"] = {
                        "attempted": True,
                        "ok": False,
                        "reason": f"{type(e).__name__}: {str(e)}",
                        "summary": {},
                    }

            evidence = self._extract_evidence_from_state(state)

            # ----------------------------------------------------------
            # Build citations (best-effort, non-breaking)
            # ----------------------------------------------------------
            citations: List[Dict[str, Any]] = self._get_existing_citations(state)

            if citations:
                node_meta["citation_stage"] = {
                    "attempted": False,
                    "ok": True,
                    "reason": "Existing citations found in state.",
                    "summary": {
                        "count": len(citations),
                        "labels": [x.get("label") or x.get("citation_label") for x in citations[:5] if isinstance(x, dict)],
                    },
                }
            else:
                node_meta["citation_stage"]["attempted"] = True
                try:
                    citation_result = self._build_citations(
                        evidence_index=evidence_index,
                        evidence=evidence,
                    )
                    citations = citation_result.get("citations", []) or []

                    if citations:
                        node_meta["citation_stage"] = {
                            "attempted": True,
                            "ok": True,
                            "reason": "Citations built successfully.",
                            "summary": {
                                "count": len(citations),
                                "labels": [x.get("label") or x.get("citation_label") for x in citations[:5] if isinstance(x, dict)],
                            },
                        }
                        self._write_state_attr(state, "citations", citations)
                        self._write_state_attr(state, "citation_map", citation_result.get("citation_map"))
                        self._write_state_attr(state, "citation_lookup", citation_result.get("citation_lookup"))
                    else:
                        node_meta["citation_stage"] = {
                            "attempted": True,
                            "ok": False,
                            "reason": "Citation mapper returned empty citations.",
                            "summary": {},
                        }
                except Exception as e:
                    node_meta["citation_stage"] = {
                        "attempted": True,
                        "ok": False,
                        "reason": f"{type(e).__name__}: {str(e)}",
                        "summary": {},
                    }

            # ----------------------------------------------------------
            # Rule-based answer via response_builder (best-effort)
            # ----------------------------------------------------------
            rule_based_answer = None
            builder_output: Optional[Dict[str, Any]] = None

            try:
                node_meta["response_builder_stage"]["attempted"] = True

                rule_based_answer = self._build_rule_based_answer_text(
                    state=state,
                    normalized_results=normalized_results,
                    evidence_index=evidence_index,
                    citations=citations,
                )

                builder_output = self._build_response_output(
                    state=state,
                    success=success,
                    message=message,
                    normalized_results=normalized_results,
                    view_model=view_model,
                    preview=preview,
                    evidence_index=evidence_index,
                    citations=citations,
                    errors=errors,
                    request_dict=request_dict,
                    parsed_query_dict=parsed_query_dict,
                    semantic_dict=semantic_dict,
                    plan_summary=plan_summary,
                    slot_summary=slot_summary,
                    failed_tasks=failed_tasks,
                    rule_based_answer=rule_based_answer,
                    normalized_merged_view=normalized_merged_view,
                )

                if isinstance(builder_output, dict):
                    output = self._merge_output_preserve_legacy(
                        legacy_output=output,
                        builder_output=builder_output,
                    )

                node_meta["response_builder_stage"] = {
                    "attempted": True,
                    "ok": True,
                    "reason": "Response builder succeeded.",
                    "summary": {
                        "has_answer": bool(output.get("answer")),
                        "has_preview": output.get("preview") is not None,
                        "has_view_model": output.get("view_model") is not None,
                        "citations_count": len(output.get("citations") or []),
                    },
                }

            except Exception as e:
                node_meta["response_builder_stage"] = {
                    "attempted": True,
                    "ok": False,
                    "reason": f"{type(e).__name__}: {str(e)}",
                    "summary": {},
                }

                if evidence_index is not None:
                    output["evidence_index"] = self._to_dict(evidence_index)
                if citations:
                    output["citations"] = citations
                if rule_based_answer:
                    output["answer"] = rule_based_answer
                    output["response_text"] = rule_based_answer

            # ----------------------------------------------------------
            # LLM-enhanced compose/refine path
            # ----------------------------------------------------------
            draft_answer = None
            final_response = None

            if self._should_attempt_llm_output(state=state, success=success, data_count=data_count):
                node_meta["llm_used"] = True
                node_meta["mode"] = "rule_then_llm"

                if self._compose_enabled():
                    node_meta["compose_used"] = True
                    compose_result = self._attempt_compose_answer(
                        state=state,
                        request_dict=request_dict,
                        parsed_query_dict=parsed_query_dict,
                        normalized_results=normalized_results,
                        evidence=self._llm_evidence_payload(evidence_index, citations, evidence),
                    )
                    node_meta["compose_stage"] = {
                        "attempted": True,
                        "ok": compose_result.get("ok", False),
                        "reason": compose_result.get("reason", ""),
                        "summary": compose_result.get("summary", {}),
                    }

                    if compose_result.get("ok"):
                        node_meta["compose_success"] = True
                        draft_answer = compose_result.get("draft_answer")
                else:
                    node_meta["compose_stage"] = {
                        "attempted": False,
                        "reason": "Compose stage disabled by config.",
                    }

                if self._final_response_enabled():
                    if draft_answer is not None or self._allow_final_response_without_draft():
                        node_meta["final_response_used"] = True

                        final_input_draft = draft_answer or self._fallback_draft_answer(
                            request_dict=request_dict,
                            normalized_results=normalized_results,
                            success=success,
                            message=message,
                        )

                        final_result = self._attempt_final_response(
                            state=state,
                            request_dict=request_dict,
                            parsed_query_dict=parsed_query_dict,
                            draft_answer=final_input_draft,
                            normalized_results=normalized_results,
                            evidence=self._llm_evidence_payload(evidence_index, citations, evidence),
                        )
                        node_meta["final_response_stage"] = {
                            "attempted": True,
                            "ok": final_result.get("ok", False),
                            "reason": final_result.get("reason", ""),
                            "summary": final_result.get("summary", {}),
                        }

                        if final_result.get("ok"):
                            node_meta["final_response_success"] = True
                            final_response = final_result.get("final_response")
                    else:
                        node_meta["final_response_stage"] = {
                            "attempted": False,
                            "reason": "Draft answer unavailable and config does not allow fallback.",
                        }
                else:
                    node_meta["final_response_stage"] = {
                        "attempted": False,
                        "reason": "Final response stage disabled by config.",
                    }
            else:
                node_meta["compose_stage"] = {
                    "attempted": False,
                    "reason": "LLM output not enabled or not needed.",
                }
                node_meta["final_response_stage"] = {
                    "attempted": False,
                    "reason": "LLM output not enabled or not needed.",
                }

            # ----------------------------------------------------------
            # Persist LLM artifacts
            # ----------------------------------------------------------
            if draft_answer is not None:
                output["draft_answer"] = draft_answer
                self._write_state_attr(state, "draft_answer", draft_answer)

            if final_response is not None:
                output["final_response"] = final_response
                output["response_text"] = final_response
                output["answer"] = final_response
                self._write_state_attr(state, "final_response", final_response)
            elif draft_answer is not None:
                output["response_text"] = draft_answer
                output["answer"] = draft_answer
            elif output.get("answer") is None and rule_based_answer is not None:
                output["answer"] = rule_based_answer
                output.setdefault("response_text", rule_based_answer)

            if evidence_index is not None and "evidence_index" not in output:
                output["evidence_index"] = self._to_dict(evidence_index)

            if citations and "citations" not in output:
                output["citations"] = citations

            output.setdefault("draft_answer", None)
            output.setdefault("final_response", None)
            output.setdefault("view_model", view_model)
            output.setdefault("preview", preview)

            output_meta = output.get("meta")
            if not isinstance(output_meta, dict):
                output_meta = {}
                output["meta"] = output_meta

            output_meta.setdefault("branch", "gene_data")
            output_meta.setdefault("request_id", request_dict.get("request_id"))
            output_meta.setdefault("request_query", request_dict.get("query"))
            output_meta.setdefault("intent", self._extract_intent(parsed_query_dict, semantic_dict))
            output_meta.setdefault("gene_symbol", self._extract_gene_name(parsed_query_dict, normalized_results))
            output_meta.setdefault("data_count", data_count)
            output_meta.setdefault("plan_summary", plan_summary)
            output_meta.setdefault("slot_summary", slot_summary)
            output_meta.setdefault("failed_tasks", failed_tasks)
            output_meta.setdefault("normalized_merged_view", normalized_merged_view)

            node_meta_snapshot = {
                "fill_slots_node": state.meta.get("fill_slots_node"),
                "execute_tools_node": state.meta.get("execute_tools_node"),
                "normalize_results_node": state.meta.get("normalize_results_node"),
                "build_evidence_index_node": state.meta.get("build_evidence_index_node"),
                "assemble_output_node": {
                    **node_meta,
                    "success": success,
                    "data_count": data_count,
                    "total_tasks": plan_summary["total_tasks"],
                    "ready_tasks": plan_summary["ready_tasks"],
                    "failed_tasks_count": len(failed_tasks),
                    "has_draft_answer": draft_answer is not None,
                    "has_final_response": final_response is not None,
                    "has_evidence_index": evidence_index is not None,
                    "citations_count": len(citations),
                },
            }

            output_meta["node_meta"] = node_meta_snapshot

            state.output = output
            state.meta["assemble_output_node"] = node_meta_snapshot["assemble_output_node"]
            state.status = "output_assembled"

            return state

        except Exception as e:
            node_meta["ok"] = False
            node_meta["error"] = f"{type(e).__name__}: {str(e)}"

            state.errors.append(
                {
                    "node": "assemble_output_node",
                    "type": type(e).__name__,
                    "message": str(e),
                }
            )

            fallback_output = {
                "success": False,
                "message": f"assemble_output_node failed: {type(e).__name__}: {str(e)}",
                "data": [],
                "meta": {
                    "branch": "gene_data",
                    "node": "assemble_output_node",
                },
                "errors": state.errors,
            }

            state.output = fallback_output
            state.meta["assemble_output_node"] = node_meta
            state.status = "output_assembled"
            return state

    def invoke(self, state: GeneDataState) -> GeneDataState:
        return self.run(state)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_state(self, state: Any) -> None:
        if state is None:
            raise ValueError("AssembleOutputNode received empty state.")

        if not isinstance(state, GeneDataState):
            raise TypeError(
                f"AssembleOutputNode expects GeneDataState, got {type(state).__name__}."
            )

        if state.plan is None:
            raise ValueError("GeneDataState.plan cannot be None for assemble_output.")

        if not isinstance(state.plan, ExecutionPlan):
            raise TypeError(
                f"AssembleOutputNode expects ExecutionPlan, got {type(state.plan).__name__}."
            )

    # ------------------------------------------------------------------
    # Generic helpers
    # ------------------------------------------------------------------

    def _to_dict(self, obj: Any) -> Any:
        if obj is None:
            return None

        if isinstance(obj, dict):
            return {k: self._to_dict(v) for k, v in obj.items()}

        if isinstance(obj, (list, tuple)):
            return [self._to_dict(x) for x in obj]

        if is_dataclass(obj):
            return asdict(obj)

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

    def _safe_list(self, v: Any) -> List[Any]:
        if v is None:
            return []
        if isinstance(v, list):
            return v
        return [v]

    def _is_empty_value(self, v: Any) -> bool:
        return v is None or v == "" or v == [] or v == {}

    def _safe_json_loads(self, text: str) -> Optional[Any]:
        if not isinstance(text, str) or not text.strip():
            return None

        text = text.strip()

        try:
            return json.loads(text)
        except Exception:
            pass

        for left, right in [("{", "}"), ("[", "]")]:
            start = text.find(left)
            end = text.rfind(right)
            if start != -1 and end != -1 and end > start:
                fragment = text[start:end + 1]
                try:
                    return json.loads(fragment)
                except Exception:
                    continue

        return None

    def _safe_str(self, value: Any) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def _ensure_list(self, value: Any) -> List[Any]:
        if value is None:
            return []
        if isinstance(value, list):
            return value
        return [value]

    # ------------------------------------------------------------------
    # Intent / gene helpers
    # ------------------------------------------------------------------

    def _extract_intent(
        self,
        parsed_query_dict: Dict[str, Any],
        semantic_dict: Dict[str, Any],
    ) -> Any:
        intents = parsed_query_dict.get("intents")
        if isinstance(intents, list) and intents:
            return intents

        intent = parsed_query_dict.get("intent")
        if intent is not None:
            return intent

        sem_intent = semantic_dict.get("intent")
        if sem_intent is not None:
            return sem_intent

        return None

    def _extract_gene_name(
        self,
        parsed_query_dict: Dict[str, Any],
        normalized_results: Any,
    ) -> Optional[str]:
        gene = parsed_query_dict.get("gene")
        if isinstance(gene, str) and gene.strip():
            return gene.strip()

        for key in ["gene_symbol", "symbol", "genename", "gene_name", "gene"]:
            value = parsed_query_dict.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

        source = self._to_dict(normalized_results)
        if isinstance(source, list):
            for item in source:
                item = self._to_dict(item) or {}
                for key in ["query_gene", "gene_symbol", "symbol", "genename", "gene_name", "gene"]:
                    value = item.get(key)
                    if isinstance(value, str) and value.strip():
                        return value.strip()

        if isinstance(source, dict):
            for key in ["query_gene", "gene_symbol", "symbol", "genename", "gene_name", "gene"]:
                value = source.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()

        return None

    # ------------------------------------------------------------------
    # State-derived evidence helpers
    # ------------------------------------------------------------------

    def _extract_evidence_from_state(self, state: GeneDataState) -> List[Dict[str, Any]]:
        candidates: List[Dict[str, Any]] = []

        for attr_name in [
            "evidence",
            "supporting_evidence",
            "retrieved_evidence",
        ]:
            value = getattr(state, attr_name, None)
            value = self._to_dict(value)
            if isinstance(value, list):
                for item in value:
                    item = self._to_dict(item)
                    if isinstance(item, dict):
                        candidates.append(item)
            elif isinstance(value, dict):
                candidates.append(value)

        evidence_index = getattr(state, "evidence_index", None)
        evidence_index = self._to_dict(evidence_index)

        if isinstance(evidence_index, dict):
            items = evidence_index.get("items") or evidence_index.get("evidence_items")
            if isinstance(items, list):
                for item in items:
                    item = self._to_dict(item)
                    if isinstance(item, dict):
                        candidates.append(item)
            else:
                candidates.append(evidence_index)

        return candidates

    def _get_existing_evidence_index(self, state: GeneDataState) -> Any:
        value = getattr(state, "evidence_index", None)
        if value is None:
            return None

        if isinstance(value, dict):
            if value.get("items") or value.get("evidence_items") or value.get("count") is not None:
                return value
            return value if value else None

        if isinstance(value, list):
            return {"items": value, "count": len(value)}

        return value

    def _get_existing_citations(self, state: GeneDataState) -> List[Dict[str, Any]]:
        value = getattr(state, "citations", None)
        value = self._to_dict(value)

        if isinstance(value, list):
            return [x for x in value if isinstance(x, dict)]
        return []

    def _write_state_attr(self, state: GeneDataState, attr_name: str, value: Any) -> None:
        try:
            setattr(state, attr_name, value)
        except Exception:
            pass

    def _get_normalized_merged_view(self, state: GeneDataState) -> Dict[str, Any]:
        meta = getattr(state, "meta", None) or {}
        merged_view = meta.get("normalized_merged_view")
        merged_view = self._to_dict(merged_view)
        if isinstance(merged_view, dict):
            return merged_view
        return {}

    # ------------------------------------------------------------------
    # Builder integration
    # ------------------------------------------------------------------

    def _build_evidence_index(
        self,
        state: GeneDataState,
        normalized_results: Any,
        raw_results: Any,
    ) -> Any:
        builder = self.evidence_index_builder

        if builder is None:
            return None

        if hasattr(builder, "build_from_state") and callable(getattr(builder, "build_from_state")):
            try:
                return builder.build_from_state(state)
            except TypeError:
                pass

        if hasattr(builder, "build_from_normalized_results") and callable(getattr(builder, "build_from_normalized_results")):
            try:
                return builder.build_from_normalized_results(
                    normalized_results=self._safe_list_or_object(normalized_results),
                    query=self._extract_request_query(state),
                    intent=self._extract_state_intent(state),
                    gene=self._extract_state_gene(state, normalized_results),
                )
            except TypeError:
                try:
                    return builder.build_from_normalized_results(self._safe_list_or_object(normalized_results))
                except TypeError:
                    pass

        if hasattr(builder, "build") and callable(getattr(builder, "build")):
            try:
                return builder.build(
                    query=self._extract_request_query(state),
                    intent=self._extract_state_intent(state),
                    gene=self._extract_state_gene(state, normalized_results),
                    raw_results=self._raw_results_dict(raw_results),
                )
            except TypeError:
                pass

            try:
                return builder.build(
                    normalized_results=normalized_results,
                    raw_results=raw_results,
                )
            except TypeError:
                pass

            try:
                return builder.build(normalized_results)
            except TypeError:
                pass

        return None

    def _build_citations(
        self,
        evidence_index: Any,
        evidence: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        mapper = self.citation_mapper

        if mapper is None:
            return {"citations": [], "citation_map": {}, "citation_lookup": {}}

        if hasattr(mapper, "build_from_evidence_index") and callable(getattr(mapper, "build_from_evidence_index")):
            try:
                return mapper.build_from_evidence_index(evidence_index)
            except TypeError:
                pass

        if hasattr(mapper, "build") and callable(getattr(mapper, "build")):
            try:
                return mapper.build(evidence_index=evidence_index)
            except TypeError:
                pass

            try:
                return mapper.build(evidence_items=evidence)
            except TypeError:
                pass

        if hasattr(mapper, "build_from_items") and callable(getattr(mapper, "build_from_items")):
            try:
                return mapper.build_from_items(evidence)
            except TypeError:
                pass

        return {"citations": [], "citation_map": {}, "citation_lookup": {}}

    def _build_rule_based_answer_text(
        self,
        state: GeneDataState,
        normalized_results: Any,
        evidence_index: Any,
        citations: List[Dict[str, Any]],
    ) -> Optional[str]:
        request_dict = self._to_dict(state.request) or {}
        parsed_query_dict = self._to_dict(state.parsed_query) or {}
        user_query = request_dict.get("query") or parsed_query_dict.get("raw_query") or ""

        try:
            return build_rule_based_answer(
                user_query=user_query,
                normalized_results=self._safe_list_or_object(normalized_results),
                evidence_index=self._to_dict(evidence_index),
                citations=citations,
            )
        except TypeError:
            pass
        except Exception:
            return self._build_simple_rule_based_answer(normalized_results)

        try:
            return build_rule_based_answer(
                user_query=user_query,
                normalized_results=self._safe_list_or_object(normalized_results),
            )
        except Exception:
            return self._build_simple_rule_based_answer(normalized_results)

    def _build_response_output(
        self,
        state: GeneDataState,
        success: bool,
        message: str,
        normalized_results: Any,
        view_model: Dict[str, Any],
        preview: Dict[str, Any],
        evidence_index: Any,
        citations: List[Dict[str, Any]],
        errors: List[Any],
        request_dict: Dict[str, Any],
        parsed_query_dict: Dict[str, Any],
        semantic_dict: Dict[str, Any],
        plan_summary: Dict[str, Any],
        slot_summary: Dict[str, Any],
        failed_tasks: List[Dict[str, Any]],
        rule_based_answer: Optional[str],
        normalized_merged_view: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        intent = self._extract_intent(parsed_query_dict, semantic_dict)

        kwargs = {
            "success": success,
            "message": message,
            "data": normalized_results,
            "normalized_results": normalized_results,
            "errors": errors,
            "answer": rule_based_answer,
            "response_text": rule_based_answer,
            "draft_answer": rule_based_answer,
            "citations": citations,
            "evidence_index": self._to_dict(evidence_index),
            "view_model": view_model,
            "preview": preview,
            "request_id": request_dict.get("request_id"),
            "request_query": request_dict.get("query"),
            "intent": intent,
            "meta": {
                "branch": "gene_data",
                "request_id": request_dict.get("request_id"),
                "request_query": request_dict.get("query"),
                "intent": intent,
                "gene_symbol": self._extract_gene_name(parsed_query_dict, normalized_results),
                "data_count": self._count_data_items(normalized_results),
                "plan_summary": plan_summary,
                "slot_summary": slot_summary,
                "failed_tasks": failed_tasks,
                "normalized_merged_view": normalized_merged_view,
            },
        }

        try:
            return build_gene_data_output(**kwargs)
        except TypeError:
            pass

        try:
            return build_gene_data_output(
                success=success,
                message=message,
                data=normalized_results,
                citations=citations,
                evidence_index=self._to_dict(evidence_index),
                view_model=view_model,
                preview=preview,
                meta=kwargs["meta"],
                errors=errors,
                answer=rule_based_answer,
            )
        except TypeError:
            pass

        try:
            return build_gene_data_output(
                success=success,
                message=message,
                data=normalized_results,
                meta=kwargs["meta"],
                errors=errors,
            )
        except Exception:
            return None

    def _merge_output_preserve_legacy(
        self,
        legacy_output: Dict[str, Any],
        builder_output: Dict[str, Any],
    ) -> Dict[str, Any]:
        merged = dict(legacy_output)

        for key in [
            "answer",
            "response_text",
            "draft_answer",
            "final_response",
            "citations",
            "evidence_index",
            "view_model",
            "preview",
        ]:
            value = builder_output.get(key)
            if value is not None:
                merged[key] = value

        if builder_output.get("data") is not None:
            merged["data"] = builder_output.get("data")

        if builder_output.get("success") is not None:
            merged["success"] = builder_output.get("success")

        if builder_output.get("message"):
            merged["message"] = builder_output.get("message")

        if builder_output.get("errors") is not None:
            merged["errors"] = builder_output.get("errors")

        legacy_meta = merged.get("meta")
        builder_meta = builder_output.get("meta")

        if isinstance(legacy_meta, dict) and isinstance(builder_meta, dict):
            merged["meta"] = self._deep_merge_dicts(legacy_meta, builder_meta)
        elif isinstance(builder_meta, dict):
            merged["meta"] = builder_meta

        return merged

    def _deep_merge_dicts(self, left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(left)
        for key, value in right.items():
            if key in out and isinstance(out[key], dict) and isinstance(value, dict):
                out[key] = self._deep_merge_dicts(out[key], value)
            else:
                out[key] = value
        return out

    def _summarize_evidence_index(self, evidence_index: Any) -> Dict[str, Any]:
        data = self._to_dict(evidence_index)
        if isinstance(data, dict):
            items = data.get("items") or data.get("evidence_items") or []
            stats = data.get("stats") or {}
            if isinstance(items, list):
                return {
                    "count": len(items),
                    "top_titles": self._collect_top_values(items, "title", limit=5),
                    "stats": stats if isinstance(stats, dict) else {},
                }
            return {
                "keys": list(data.keys())[:10],
            }

        if isinstance(data, list):
            return {"count": len(data)}

        return {}

    def _collect_top_values(
        self,
        items: List[Dict[str, Any]],
        key: str,
        limit: int = 5,
    ) -> List[Any]:
        values: List[Any] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            value = item.get(key)
            if value is None or value == "":
                continue
            if value not in values:
                values.append(value)
            if len(values) >= limit:
                break
        return values

    def _llm_evidence_payload(
        self,
        evidence_index: Any,
        citations: List[Dict[str, Any]],
        evidence: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        payload: List[Dict[str, Any]] = []

        if citations:
            for citation in citations[:10]:
                if isinstance(citation, dict):
                    payload.append(
                        {
                            "label": citation.get("label") or citation.get("citation_label"),
                            "title": citation.get("title"),
                            "snippet": citation.get("snippet"),
                            "evidence_id": citation.get("evidence_id"),
                            "endpoint_name": citation.get("endpoint_name") or citation.get("endpoint"),
                            "source_type": citation.get("source_type"),
                        }
                    )
            return payload

        data = self._to_dict(evidence_index)
        if isinstance(data, dict):
            items = data.get("items") or data.get("evidence_items")
            if isinstance(items, list):
                for item in items[:10]:
                    item = self._to_dict(item)
                    if isinstance(item, dict):
                        payload.append(item)
                return payload

        return evidence[:10] if isinstance(evidence, list) else []

    # ------------------------------------------------------------------
    # View-model / preview
    # ------------------------------------------------------------------

    def _build_view_model(
        self,
        normalized_results: Any,
        merged_view: Dict[str, Any],
        parsed_query_dict: Dict[str, Any],
    ) -> Dict[str, Any]:
        items = self._safe_list(self._to_dict(normalized_results))

        alias_items: List[Dict[str, Any]] = []
        association_items: List[Dict[str, Any]] = []
        evidence_items: List[Dict[str, Any]] = []
        phenotype_items: List[Dict[str, Any]] = []
        drug_items: List[Dict[str, Any]] = []
        position_items: List[Dict[str, Any]] = []
        summary_items: List[Dict[str, Any]] = []
        lof_items: List[Dict[str, Any]] = []
        highlights: List[str] = []
        summaries: List[str] = []
        groups: Dict[str, Any] = {}

        for item in items:
            if not isinstance(item, dict):
                continue

            endpoint = item.get("endpoint")
            summary = self._preferred_summary(item)
            if summary:
                summaries.append(summary)

            for h in self._ensure_list(item.get("highlights")):
                if isinstance(h, str) and h.strip() and h not in highlights:
                    highlights.append(h.strip())

            # 新版 normalized_results: 统一看 items / groups / stats
            item_rows = self._ensure_list(item.get("items"))
            endpoint_groups = self._to_dict(item.get("groups")) or {}

            if endpoint == "gene_alias_search":
                alias_items.extend(item_rows)
            elif endpoint == "gene_obscure_search":
                alias_items.extend(item_rows)
            elif endpoint == "gene_associated_diseases":
                association_items.extend(item_rows)
                groups["disease_groups"] = endpoint_groups
            elif endpoint == "gene_related_phenotypes":
                phenotype_items.extend(item_rows)
                groups["phenotype_groups"] = endpoint_groups
            elif endpoint == "gene_drug_connection":
                drug_items.extend(item_rows)
                groups["drug_groups"] = endpoint_groups
            elif endpoint == "gene_position":
                position_items.extend(item_rows)
            elif endpoint == "gene_summary":
                summary_items.extend(item_rows)
            elif endpoint == "gene_lof_score":
                lof_items.extend(item_rows or ([item.get("stats")] if isinstance(item.get("stats"), dict) and item.get("stats") else []))
                groups["lof_groups"] = endpoint_groups
            elif endpoint == "gene_literature":
                evidence_items.extend(item_rows)
                groups["literature_groups"] = endpoint_groups
            else:
                # fallback by category
                category = item.get("category")
                if category == "literature":
                    evidence_items.extend(item_rows)
                elif category == "disease_association":
                    association_items.extend(item_rows)
                elif category == "phenotype_association":
                    phenotype_items.extend(item_rows)
                elif category == "pharmacogenomics":
                    drug_items.extend(item_rows)
                elif category == "genomic_position":
                    position_items.extend(item_rows)
                elif category == "summary":
                    summary_items.extend(item_rows)
                elif category == "constraint_score":
                    lof_items.extend(item_rows or ([item.get("stats")] if isinstance(item.get("stats"), dict) and item.get("stats") else []))
                elif category in ("alias_candidate", "search_hit"):
                    alias_items.extend(item_rows)

        alias_items = self._dedup_dict_list(alias_items, keys=["gene_id", "gene", "matched_symbol", "gene_cname"])
        association_items = self._dedup_dict_list(
            association_items,
            keys=["disease_name", "source_name", "source_id", "curie", "panel_name"],
        )
        evidence_items = self._dedup_dict_list(
            evidence_items,
            keys=["pmid", "title", "pub_year", "rank"],
        )
        phenotype_items = self._dedup_dict_list(
            phenotype_items,
            keys=["hpo_id", "name", "group_id"],
        )
        drug_items = self._dedup_dict_list(
            drug_items,
            keys=["drug_name", "drug_cname", "connection_count"],
        )
        position_items = self._dedup_dict_list(
            position_items,
            keys=["assembly", "location", "chromosome", "start", "end"],
        )
        summary_items = self._dedup_dict_list(summary_items, keys=["gene", "summary", "omim_id"])
        lof_items = self._dedup_dict_list(lof_items, keys=["gene", "pLI", "haploinsufficiency_score", "lof_z"])

        categories = merged_view.get("categories")
        if not categories:
            categories = [x.get("category") for x in items if isinstance(x, dict) and x.get("category")]
        if not categories:
            categories = [x.get("endpoint") for x in items if isinstance(x, dict) and x.get("endpoint")]

        return {
            "entity_focus": self._extract_gene_name(parsed_query_dict, normalized_results),
            "categories": categories,
            "summaries": summaries[:10],
            "highlights": highlights[:15],
            "aliases": alias_items[:20],
            "associations": association_items[:30],
            "evidence_items": evidence_items[:20],
            "phenotypes": phenotype_items[:20],
            "drugs": drug_items[:20],
            "positions": position_items[:10],
            "gene_summaries": summary_items[:10],
            "lof_scores": lof_items[:10],
            "groups": groups,
            "counts": {
                "aliases": len(alias_items),
                "associations": len(association_items),
                "evidence_items": len(evidence_items),
                "phenotypes": len(phenotype_items),
                "drugs": len(drug_items),
                "positions": len(position_items),
                "gene_summaries": len(summary_items),
                "lof_scores": len(lof_items),
            },
        }

    def _build_preview(
        self,
        normalized_results: Any,
        merged_view: Dict[str, Any],
    ) -> Dict[str, Any]:
        items = self._safe_list(self._to_dict(normalized_results))

        preview_lines: List[str] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            summary = self._preferred_summary(item)
            if summary and summary not in preview_lines:
                preview_lines.append(summary)
            if len(preview_lines) >= 5:
                break

        return {
            "merged_summary": merged_view.get("llm_global_summary")
            or merged_view.get("merged_summary"),
            "key_findings": merged_view.get("llm_key_findings") or [],
            "answer_outline": merged_view.get("llm_answer_outline") or [],
            "preview_lines": preview_lines,
            "preview_by_category": merged_view.get("preview_by_category") or {},
        }

    def _preferred_summary(self, item: Dict[str, Any]) -> Optional[str]:
        if not isinstance(item, dict):
            return None

        for key in ["summary"]:
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    def _dedup_dict_list(self, items: List[Any], keys: List[str]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        seen = set()

        for item in items:
            item = self._to_dict(item)
            if not isinstance(item, dict):
                continue

            dedup_key = tuple(
                self._normalize_text_key(item.get(k))
                for k in keys
            )
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            out.append(item)

        return out

    def _normalize_text_key(self, value: Any) -> str:
        if value is None:
            return ""
        return str(value).strip().lower()

    def _build_simple_rule_based_answer(self, normalized_results: Any) -> Optional[str]:
        items = self._safe_list(self._to_dict(normalized_results))
        lines: List[str] = []

        for item in items:
            if not isinstance(item, dict):
                continue
            summary = self._preferred_summary(item)
            if summary:
                lines.append(summary)

        if lines:
            return " ".join(lines[:5])

        return None

    # ------------------------------------------------------------------
    # LLM controls
    # ------------------------------------------------------------------

    def _llm_output_enabled(self) -> bool:
        return bool(
            self.config.get("enable_llm_output")
            or self.config.get("use_llm_output")
            or self.config.get("llm_output", {}).get("enabled", False)
            or self.config.get("enable_llm_assemble")
        )

    def _compose_enabled(self) -> bool:
        if "compose_answer" in self.config:
            compose_cfg = self.config.get("compose_answer")
            if isinstance(compose_cfg, dict):
                return bool(compose_cfg.get("enabled", True))
            return bool(compose_cfg)
        return True

    def _final_response_enabled(self) -> bool:
        if "final_response" in self.config:
            final_cfg = self.config.get("final_response")
            if isinstance(final_cfg, dict):
                return bool(final_cfg.get("enabled", True))
            return bool(final_cfg)
        return True

    def _allow_final_response_without_draft(self) -> bool:
        return bool(
            self.config.get("final_response", {}).get("allow_without_draft", True)
        )

    def _force_llm_output(self) -> bool:
        return bool(
            self.config.get("force_llm_output")
            or self.config.get("llm_output", {}).get("force", False)
        )

    def _should_attempt_llm_output(
        self,
        state: GeneDataState,
        success: bool,
        data_count: int,
    ) -> bool:
        if not self._llm_output_enabled():
            return False

        if self.prompt_runner is None and self.llm_client is None:
            return False

        if self._force_llm_output():
            return True

        if data_count > 0:
            return True

        if success:
            return True

        if bool(self.config.get("llm_output", {}).get("run_even_without_data", False)):
            return True

        return False

    # ------------------------------------------------------------------
    # Plan / slot summaries
    # ------------------------------------------------------------------

    def _extract_plan_summary(self, tasks: List[PlanTask]) -> Dict[str, Any]:
        total = len(tasks)
        ready = 0
        unready = 0

        for task in tasks:
            metadata = task.metadata or {}
            is_ready = metadata.get("is_ready")

            if is_ready is None:
                ready += 1
            elif is_ready is True:
                ready += 1
            else:
                unready += 1

        return {
            "total_tasks": total,
            "ready_tasks": ready,
            "unready_tasks": unready,
        }

    def _extract_slot_summary(self, slot_status: List[Dict[str, Any]]) -> Dict[str, Any]:
        total = len(slot_status)
        ready = sum(1 for x in slot_status if x.get("is_ready") is True)
        missing_details = []

        for x in slot_status:
            missing_slots = x.get("missing_slots") or []
            if missing_slots:
                missing_details.append(
                    {
                        "task_id": x.get("task_id"),
                        "task_name": x.get("task_name"),
                        "tool_name": x.get("tool_name"),
                        "missing_slots": missing_slots,
                    }
                )

        return {
            "total_slot_status": total,
            "ready_slot_tasks": ready,
            "unready_slot_tasks": total - ready,
            "missing_slot_details": missing_details,
        }

    # ------------------------------------------------------------------
    # Final data
    # ------------------------------------------------------------------

    def _normalize_final_data(
        self,
        normalized_results: Any,
        raw_results: Any,
    ) -> Any:
        normalized_results = self._to_dict(normalized_results)
        raw_results = self._to_dict(raw_results)

        if not self._is_empty_value(normalized_results):
            return normalized_results

        if not self._is_empty_value(raw_results):
            return raw_results

        return []

    def _count_data_items(self, data: Any) -> int:
        if data is None:
            return 0

        if isinstance(data, list):
            return len(data)

        if isinstance(data, dict):
            items = data.get("items")
            if isinstance(items, list):
                return len(items)
            return 1

        return 1

    # ------------------------------------------------------------------
    # Failure extraction
    # ------------------------------------------------------------------

    def _extract_failed_tasks(
        self,
        tasks: List[PlanTask],
        raw_results: Any,
        normalized_results: Any,
    ) -> List[Dict[str, Any]]:
        failed: List[Dict[str, Any]] = []
        seen = set()

        for task in tasks:
            metadata = task.metadata or {}
            if metadata.get("is_ready") is False:
                entry = {
                    "task_id": task.task_id,
                    "task_name": task.task_name,
                    "tool_name": task.tool_name,
                    "reason": "task_not_ready",
                    "missing_slots": metadata.get("missing_slots") or [],
                }
                dedup = (
                    entry.get("task_id"),
                    entry.get("task_name"),
                    entry.get("tool_name"),
                    entry.get("reason"),
                )
                if dedup not in seen:
                    seen.add(dedup)
                    failed.append(entry)

        for source in [raw_results, normalized_results]:
            source = self._to_dict(source)

            if isinstance(source, list):
                iterable = source
            elif isinstance(source, dict):
                iterable = source.get("items") if isinstance(source.get("items"), list) else []
            else:
                iterable = []

            for item in iterable:
                item = self._to_dict(item) or {}
                if not isinstance(item, dict):
                    continue

                if item.get("success") is False or item.get("ok") is False or item.get("error") is not None:
                    reason = item.get("error")
                    if isinstance(reason, dict):
                        reason = reason.get("error_message") or reason.get("message") or "execution_failed"
                    reason = (
                        reason
                        or item.get("error_message")
                        or item.get("message")
                        or "execution_failed"
                    )

                    entry = {
                        "task_id": item.get("task_id"),
                        "task_name": item.get("task_name"),
                        "tool_name": item.get("tool_name") or item.get("tool"),
                        "reason": reason,
                    }
                    dedup = (
                        entry.get("task_id"),
                        entry.get("task_name"),
                        entry.get("tool_name"),
                        entry.get("reason"),
                    )
                    if dedup not in seen:
                        seen.add(dedup)
                        failed.append(entry)

        return failed

    # ------------------------------------------------------------------
    # Message builder
    # ------------------------------------------------------------------

    def _build_message(
        self,
        success: bool,
        data_count: int,
        ready_tasks: int,
        total_tasks: int,
        errors: List[Any],
    ) -> str:
        if success:
            if total_tasks == 0:
                return "No plan tasks found, output assembled successfully."
            return (
                f"Output assembled successfully. "
                f"{ready_tasks}/{total_tasks} task(s) ready, "
                f"{data_count} item(s) in final data."
            )

        if errors:
            return (
                f"Output assembled with errors. "
                f"{ready_tasks}/{total_tasks} task(s) ready, "
                f"{len(errors)} error(s) captured."
            )

        return (
            f"Output assembled but not fully successful. "
            f"{ready_tasks}/{total_tasks} task(s) ready."
        )

    def _fallback_draft_answer(
        self,
        request_dict: Dict[str, Any],
        normalized_results: Any,
        success: bool,
        message: str,
    ) -> str:
        query = request_dict.get("query") or ""
        data_count = self._count_data_items(normalized_results)

        if success and data_count > 0:
            return (
                f"For the query '{query}', the system retrieved {data_count} relevant normalized result item(s). "
                f"Please summarize the findings based only on the provided structured results."
            )

        return (
            f"For the query '{query}', no reliable structured findings were available. "
            f"{message}"
        )

    # ------------------------------------------------------------------
    # LLM runners
    # ------------------------------------------------------------------

    def _run_prompt_bundle(self, bundle: Dict[str, str]) -> Any:
        system_prompt = bundle.get("system_prompt", "")
        user_prompt = bundle.get("user_prompt", "")

        if self.prompt_runner is not None:
            if hasattr(self.prompt_runner, "run") and callable(getattr(self.prompt_runner, "run")):
                try:
                    return self.prompt_runner.run(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                    )
                except TypeError:
                    pass
                except Exception:
                    pass

            if hasattr(self.prompt_runner, "run") and callable(getattr(self.prompt_runner, "run")):
                try:
                    return self.prompt_runner.run(prompt_bundle=bundle)
                except Exception:
                    pass

            if hasattr(self.prompt_runner, "invoke") and callable(getattr(self.prompt_runner, "invoke")):
                try:
                    return self.prompt_runner.invoke(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                    )
                except TypeError:
                    pass
                except Exception:
                    pass

            if hasattr(self.prompt_runner, "invoke") and callable(getattr(self.prompt_runner, "invoke")):
                try:
                    return self.prompt_runner.invoke(bundle)
                except Exception:
                    pass

        if self.llm_client is not None:
            if hasattr(self.llm_client, "run") and callable(getattr(self.llm_client, "run")):
                try:
                    return self.llm_client.run(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                    )
                except TypeError:
                    pass
                except Exception:
                    pass

            if hasattr(self.llm_client, "generate") and callable(getattr(self.llm_client, "generate")):
                try:
                    return self.llm_client.generate(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                    )
                except TypeError:
                    pass
                except Exception:
                    pass

            if hasattr(self.llm_client, "chat") and callable(getattr(self.llm_client, "chat")):
                try:
                    return self.llm_client.chat(
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ]
                    )
                except Exception:
                    pass

        raise RuntimeError(
            "No compatible prompt_runner / llm_client interface available for assemble_output."
        )

    def _normalize_llm_text_result(self, raw_output: Any) -> Optional[str]:
        if raw_output is None:
            return None

        if isinstance(raw_output, str):
            text = raw_output.strip()
            return text if text else None

        if isinstance(raw_output, dict):
            for key in ["content", "text", "output_text", "answer", "response", "final_response"]:
                value = raw_output.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()

            parsed = self._safe_json_loads(json.dumps(raw_output, ensure_ascii=False))
            if isinstance(parsed, dict):
                for key in ["content", "text", "output_text", "answer", "response", "final_response"]:
                    value = parsed.get(key)
                    if isinstance(value, str) and value.strip():
                        return value.strip()

        for attr in ["content", "text", "output_text", "answer", "response", "final_response"]:
            value = getattr(raw_output, attr, None)
            if isinstance(value, str) and value.strip():
                return value.strip()

        return None

    # ------------------------------------------------------------------
    # Compose answer stage
    # ------------------------------------------------------------------

    def _attempt_compose_answer(
        self,
        state: GeneDataState,
        request_dict: Dict[str, Any],
        parsed_query_dict: Dict[str, Any],
        normalized_results: Any,
        evidence: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        try:
            user_query = request_dict.get("query") or parsed_query_dict.get("raw_query") or ""
            extra_instruction = self.config.get("compose_answer", {}).get("extra_instruction")
            answer_style_hint = self.config.get("compose_answer", {}).get("answer_style_hint")

            bundle = build_compose_answer_prompt_bundle(
                user_query=user_query,
                normalized_results=self._safe_list_or_object(normalized_results),
                semantic_parse=parsed_query_dict,
                evidence=evidence or None,
                answer_style_hint=answer_style_hint,
                extra_instruction=extra_instruction,
            )

            raw_llm_output = self._run_prompt_bundle(bundle)
            draft_answer = self._normalize_llm_text_result(raw_llm_output)

            if not draft_answer:
                return {
                    "ok": False,
                    "reason": "Compose answer returned empty text.",
                    "summary": {},
                }

            return {
                "ok": True,
                "reason": "Compose answer succeeded.",
                "draft_answer": draft_answer,
                "summary": {
                    "chars": len(draft_answer),
                    "preview": draft_answer[:160],
                },
            }

        except Exception as e:
            return {
                "ok": False,
                "reason": f"{type(e).__name__}: {str(e)}",
                "summary": {},
            }

    # ------------------------------------------------------------------
    # Final response stage
    # ------------------------------------------------------------------

    def _attempt_final_response(
        self,
        state: GeneDataState,
        request_dict: Dict[str, Any],
        parsed_query_dict: Dict[str, Any],
        draft_answer: str,
        normalized_results: Any,
        evidence: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        try:
            user_query = request_dict.get("query") or parsed_query_dict.get("raw_query") or ""
            extra_instruction = self.config.get("final_response", {}).get("extra_instruction")
            response_style_hint = self.config.get("final_response", {}).get("response_style_hint")

            bundle = build_final_response_prompt_bundle(
                user_query=user_query,
                draft_answer=draft_answer,
                semantic_parse=parsed_query_dict,
                normalized_results=self._safe_list_or_object(normalized_results),
                evidence=evidence or None,
                response_style_hint=response_style_hint,
                extra_instruction=extra_instruction,
            )

            raw_llm_output = self._run_prompt_bundle(bundle)
            final_response = self._normalize_llm_text_result(raw_llm_output)

            if not final_response:
                return {
                    "ok": False,
                    "reason": "Final response returned empty text.",
                    "summary": {},
                }

            return {
                "ok": True,
                "reason": "Final response refinement succeeded.",
                "final_response": final_response,
                "summary": {
                    "chars": len(final_response),
                    "preview": final_response[:160],
                },
            }

        except Exception as e:
            return {
                "ok": False,
                "reason": f"{type(e).__name__}: {str(e)}",
                "summary": {},
            }

    def _safe_list_or_object(self, value: Any) -> Any:
        value = self._to_dict(value)
        if value is None:
            return []
        return value

    # ------------------------------------------------------------------
    # Small extraction helpers for builder calls
    # ------------------------------------------------------------------

    def _extract_request_query(self, state: GeneDataState) -> str:
        request_dict = self._to_dict(getattr(state, "request", None)) or {}
        parsed_query_dict = self._to_dict(getattr(state, "parsed_query", None)) or {}
        return request_dict.get("query") or parsed_query_dict.get("raw_query") or parsed_query_dict.get("query") or ""

    def _extract_state_intent(self, state: GeneDataState) -> str:
        parsed_query_dict = self._to_dict(getattr(state, "parsed_query", None)) or {}
        semantic_dict = self._to_dict(getattr(state, "semantic", None)) or {}
        intent = self._extract_intent(parsed_query_dict, semantic_dict)
        if isinstance(intent, list):
            return ",".join([str(x) for x in intent if x is not None])
        return str(intent) if intent is not None else ""

    def _extract_state_gene(self, state: GeneDataState, normalized_results: Any) -> str:
        parsed_query_dict = self._to_dict(getattr(state, "parsed_query", None)) or {}
        return self._extract_gene_name(parsed_query_dict, normalized_results) or ""

    def _raw_results_dict(self, raw_results: Any) -> Dict[str, Any]:
        raw_results = self._to_dict(raw_results)
        if isinstance(raw_results, dict):
            return raw_results
        return {}



if __name__ == "__main__":
    print("=" * 80)
    print("ASSEMBLE OUTPUT NODE TEST")
    print("=" * 80)

    from AGT.branches.gene_data.schemas.request_schema import GeneDataRequest
    from AGT.branches.gene_data.schemas.state_schema import GeneDataState
    from AGT.branches.gene_data.schemas.plan_schema import ExecutionPlan, PlanTask

    class DummyPromptRunner:
        def run(self, system_prompt: str, user_prompt: str) -> str:
            system_prompt = system_prompt or ""
            user_prompt = user_prompt or ""

            if "draft biomedical answer" in system_prompt.lower() or "final answer based only" in system_prompt.lower():
                return (
                    "TP53 has alias findings and multiple disease associations in the normalized results. "
                    "Supporting literature evidence is also available in the retrieved records."
                )

            if "response refinement assistant" in system_prompt.lower():
                return (
                    "Based on the retrieved structured results, TP53 has reported aliases, disease associations, "
                    "and supporting literature evidence in this demo output."
                )

            return "No refined response generated."

    request = GeneDataRequest(
        request_id="demo-request-001",
        query="查 TP53 的别名和相关疾病",
        user_id="demo_user",
        source="local_test",
    )

    plan = ExecutionPlan(
        tasks=[
            PlanTask(
                task_id="task_001",
                task_name="gene_alias_search",
                tool_name="gene_alias_search_tool",
                action="search_alias",
                parameters={"gene_symbol": "TP53"},
                priority=10,
                metadata={
                    "required_slots": ["symbol"],
                    "missing_slots": [],
                    "is_ready": True,
                },
            ),
            PlanTask(
                task_id="task_002",
                task_name="gene_disease_association_search",
                tool_name="gene_disease_association_tool",
                action="search_association",
                parameters={"gene_symbol": "TP53"},
                priority=20,
                metadata={
                    "required_slots": ["symbol"],
                    "missing_slots": [],
                    "is_ready": True,
                },
            ),
        ],
        dependencies=[],
        execution_mode="sequential",
        status="ready",
        is_valid=True,
        confidence=0.95,
        metadata={"source": "local_test"},
    )

    state = GeneDataState(
        request=request,
        branch_name="gene_data",
        status="results_normalized",
        plan=plan,
        slot_status=[
            {
                "task_id": "task_001",
                "task_name": "gene_alias_search",
                "tool_name": "gene_alias_search_tool",
                "missing_slots": [],
                "is_ready": True,
            },
            {
                "task_id": "task_002",
                "task_name": "gene_disease_association_search",
                "tool_name": "gene_disease_association_tool",
                "missing_slots": [],
                "is_ready": True,
            },
        ],
        raw_results=[],
        normalized_results=[
            {
                "endpoint": "gene_alias_search",
                "category": "alias_candidate",
                "shape": "flat_list",
                "task_id": "task_001",
                "task_name": "gene_alias_search",
                "tool_name": "gene_alias_search_tool",
                "success": True,
                "query_gene": "TP53",
                "items": [
                    {"gene": "TP53", "matched_symbol": "P53", "gene_id": "TP53"},
                    {"gene": "TP53", "matched_symbol": "BCC7", "gene_id": "TP53"},
                ],
                "count": 2,
                "summary": "Found 2 alias candidate item(s).",
                "highlights": ["Matched symbol: P53"],
            },
            {
                "endpoint": "gene_associated_diseases",
                "category": "disease_association",
                "shape": "grouped_buckets",
                "task_id": "task_002",
                "task_name": "gene_disease_association_search",
                "tool_name": "gene_disease_association_tool",
                "success": True,
                "query_gene": "TP53",
                "items": [
                    {
                        "disease_name": "Li-Fraumeni syndrome",
                        "source_name": "clingen",
                        "source_id": "MONDO:0018875",
                        "inheritance": "AD",
                        "evidence_level": "Definitive",
                        "curie": "MONDO:0018875",
                    },
                    {
                        "disease_name": "Breast cancer",
                        "source_name": "panel",
                        "source_id": None,
                        "inheritance": "MONOALLELIC",
                        "evidence_level": "Expert Review Green",
                        "curie": None,
                    },
                ],
                "groups": {
                    "clingen": [{"disease_name": "Li-Fraumeni syndrome"}],
                    "panel": [{"panel_name": "Breast cancer panel"}],
                },
                "stats": {"source_counts": {"clingen": 1, "panel": 1}},
                "count": 2,
                "summary": "TP53 is associated with diseases such as Li-Fraumeni syndrome.",
                "highlights": ["Li-Fraumeni syndrome", "Breast cancer"],
            },
            {
                "endpoint": "gene_literature",
                "category": "literature",
                "shape": "grouped_buckets",
                "task_id": "task_003",
                "task_name": "gene_literature",
                "tool_name": "gene_evidence_search_tool",
                "success": True,
                "query_gene": "TP53",
                "items": [
                    {
                        "title": "TP53 and breast cancer",
                        "abstract": "Study of TP53 in breast cancer.",
                        "pub_year": 2024,
                        "pmid": "12345678",
                        "rank": 1,
                    }
                ],
                "stats": {"total_count": 1},
                "count": 1,
                "summary": "Found 1 literature record for TP53.",
                "highlights": ["TP53 and breast cancer"],
            },
        ],
        errors=[],
        meta={
            "fill_slots_node": {"node": "fill_slots_node", "ok": True},
            "execute_tools_node": {"node": "execute_tools_node", "ok": True},
            "normalize_results_node": {"node": "normalize_results_node", "ok": True},
            "normalized_merged_view": {
                "categories": ["alias_candidate", "disease_association", "literature"],
                "successful_count": 3,
                "failed_count": 0,
                "query_genes": ["TP53"],
                "merged_summary": "Found 2 alias candidate item(s). TP53 is associated with diseases such as Li-Fraumeni syndrome. Found 1 literature record for TP53.",
                "preview_by_category": {
                    "alias_candidate": [{"gene": "TP53", "matched_symbol": "P53"}],
                    "disease_association": [{"disease_name": "Li-Fraumeni syndrome"}],
                    "literature": [{"title": "TP53 and breast cancer"}],
                },
            },
        },
    )

    print("\n--- Rule-only mode ---")
    node_rule = AssembleOutputNode(config={"debug": True})
    new_state_rule = node_rule.run(state)

    print("\nState Status:")
    print(new_state_rule.status)

    print("\nFinal Output:")
    print(json.dumps(new_state_rule.output, ensure_ascii=False, indent=2))

    print("\nAssemble Node Meta:")
    print(json.dumps(new_state_rule.meta.get("assemble_output_node"), ensure_ascii=False, indent=2))

    print("\n--- Rule + LLM mode ---")
    node_llm = AssembleOutputNode(
        config={
            "debug": True,
            "enable_llm_output": True,
            "force_llm_output": True,
            "compose_answer": {"enabled": True},
            "final_response": {"enabled": True, "allow_without_draft": True},
        },
        prompt_runner=DummyPromptRunner(),
    )
    new_state_llm = node_llm.run(state)

    print("\nState Status:")
    print(new_state_llm.status)

    print("\nFinal Output:")
    print(json.dumps(new_state_llm.output, ensure_ascii=False, indent=2))

    print("\nAssemble Node Meta:")
    print(json.dumps(new_state_llm.meta.get("assemble_output_node"), ensure_ascii=False, indent=2))