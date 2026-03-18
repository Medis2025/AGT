#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Gene Data Fill Slots Node

fill_slots_node.py
==================

职责
----
1. 从 state 中读取 request / parsed_query / semantic / plan
2. 为 ExecutionPlan.tasks 中每一个 PlanTask 补齐 parameters
3. 标记每个 task 的 missing_slots / is_ready
4. 生成 state.slot_status 摘要
5. 将更新后的结果写回 state.plan
6. 在保留原有规则填槽路径的前提下，增加 LLM-compatible slot filling fallback / enhancement

设计原则
--------
- build_plan_node 负责“生成要执行的任务”
- fill_slots_node 负责“把任务参数补齐”
- execute_tools_node 负责“执行已经补齐的任务”
- 内部统一 canonical slot 命名，避免 endpoint payload 命名污染内部状态
- 优先保留规则路径（rule-based trails），LLM 仅作为增强或兜底，不破坏原逻辑

当前版本
--------
- 内部 canonical gene slot 统一为: gene_symbol
- 兼容 request / parsed_query / semantic 为 dataclass / pydantic / 普通对象
- 兼容 parsed_query.entities 为 list[str] / list[dict] / dict
- 支持从 raw query 中做轻量规则抽取基因 symbol
- task.parameters 写入“内部统一参数”，由 execute_tools / payload builder 再映射到具体 API payload
- 新增:
  * 可选 LLM slot filling
  * 支持 prompt_runner / llm_client 多种接口
  * 支持 rule-first, llm-second
  * 支持对单 task / 全局 parsed query 做补槽
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, List, Optional, Tuple

from AGT.branches.gene_data.schemas.state_schema import GeneDataState
from AGT.branches.gene_data.schemas.plan_schema import ExecutionPlan, PlanTask
from AGT.branches.gene_data.prompts import build_slot_filling_prompt_bundle


class FillSlotsNode:
    """
    Fill missing parameters for tasks in ExecutionPlan.

    Strategy
    --------
    1. Rule-based candidate extraction and task filling
    2. Optional LLM enhancement for unresolved / low-confidence tasks
    3. Merge LLM outputs carefully without destroying existing valid rule-based results
    """

    GENE_SYMBOL_PATTERN = re.compile(r"\b[A-Z0-9][A-Z0-9\-]{1,19}\b")

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        llm_client: Optional[Any] = None,
        prompt_runner: Optional[Any] = None,
    ) -> None:
        self.config = config or {}
        self.llm_client = llm_client
        self.prompt_runner = prompt_runner

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, state: GeneDataState) -> GeneDataState:
        """
        Execute fill_slots node.
        """
        self._validate_state(state)

        if state.errors is None:
            state.errors = []
        if state.meta is None:
            state.meta = {}

        request_dict = self._to_dict(state.request) or {}
        parsed_query_dict = self._to_dict(state.parsed_query) or {}
        semantic_dict = self._to_dict(getattr(state, "semantic", None)) or {}

        node_meta: Dict[str, Any] = {
            "node": "fill_slots_node",
            "ok": True,
            "mode": "rule_first",
            "llm_enabled": self._llm_slot_filling_enabled(),
            "llm_used": False,
            "llm_success": False,
            "num_tasks": 0,
            "num_ready_tasks": 0,
            "num_unready_tasks": 0,
            "candidate_keys": [],
            "candidate_preview": {},
            "rule_stage": {},
            "llm_stage": {},
        }

        try:
            # ----------------------------------------------------------
            # Stage 1: rule-based candidate extraction
            # ----------------------------------------------------------
            candidates = self._collect_candidate_slots(
                request=request_dict,
                parsed_query=parsed_query_dict,
                semantic=semantic_dict,
            )

            node_meta["candidate_keys"] = sorted(list(candidates.keys()))
            node_meta["candidate_preview"] = {
                k: candidates.get(k)
                for k in [
                    "query",
                    "raw_query",
                    "gene_symbol",
                    "gene_name",
                    "alias",
                    "disease_name",
                    "focus",
                    "species",
                    "limit",
                ]
                if k in candidates
            }

            slot_status_list: List[Dict[str, Any]] = []

            for task in state.plan.tasks:
                slot_status = self._fill_single_task(task, candidates)
                slot_status_list.append(slot_status)

            num_ready = sum(1 for x in slot_status_list if x.get("is_ready") is True)
            num_total = len(slot_status_list)

            node_meta["num_tasks"] = num_total
            node_meta["num_ready_tasks"] = num_ready
            node_meta["num_unready_tasks"] = num_total - num_ready
            node_meta["rule_stage"] = {
                "num_tasks": num_total,
                "num_ready_tasks": num_ready,
                "num_unready_tasks": num_total - num_ready,
            }

            # ----------------------------------------------------------
            # Stage 2: optional LLM enhancement/fallback
            # ----------------------------------------------------------
            if self._should_attempt_llm_fill(
                state=state,
                current_slot_status=slot_status_list,
            ):
                node_meta["llm_used"] = True
                node_meta["mode"] = "rule_then_llm"

                llm_result = self._attempt_llm_fill(
                    state=state,
                    request_dict=request_dict,
                    parsed_query_dict=parsed_query_dict,
                    semantic_dict=semantic_dict,
                    current_candidates=candidates,
                )

                node_meta["llm_stage"] = {
                    "attempted": True,
                    "ok": llm_result.get("ok", False),
                    "reason": llm_result.get("reason", ""),
                    "summary": llm_result.get("summary", {}),
                }

                if llm_result.get("ok"):
                    node_meta["llm_success"] = True

                    merged_candidates = dict(candidates)
                    llm_candidates = llm_result.get("candidate_slots") or {}
                    for k, v in llm_candidates.items():
                        if self._is_empty_value(merged_candidates.get(k)) and not self._is_empty_value(v):
                            merged_candidates[k] = v

                    llm_task_overrides = llm_result.get("task_slot_overrides") or {}
                    llm_global_result = llm_result.get("global_slot_result") or {}

                    # refill tasks using merged candidates but preserve existing valid parameters
                    refreshed_slot_status: List[Dict[str, Any]] = []
                    for task in state.plan.tasks:
                        task_override = llm_task_overrides.get(task.task_id) or {}
                        self._merge_task_override_into_task(task, task_override)

                        # Refill after merge, using merged candidates
                        refreshed_status = self._fill_single_task(
                            task=task,
                            candidates=merged_candidates,
                        )
                        refreshed_status["llm_enhanced"] = True
                        refreshed_slot_status.append(refreshed_status)

                    slot_status_list = refreshed_slot_status
                    candidates = merged_candidates

                    num_ready = sum(1 for x in slot_status_list if x.get("is_ready") is True)
                    num_total = len(slot_status_list)

                    node_meta["num_tasks"] = num_total
                    node_meta["num_ready_tasks"] = num_ready
                    node_meta["num_unready_tasks"] = num_total - num_ready
                    node_meta["llm_stage"]["post_llm_counts"] = {
                        "num_tasks": num_total,
                        "num_ready_tasks": num_ready,
                        "num_unready_tasks": num_total - num_ready,
                    }

                    # optional trace
                    node_meta["llm_stage"]["global_slot_result_preview"] = {
                        k: llm_global_result.get(k)
                        for k in [
                            "intent",
                            "tool_name",
                            "gene",
                            "missing_slots",
                            "ready_for_execution",
                            "confidence",
                        ]
                        if k in llm_global_result
                    }

            else:
                node_meta["llm_stage"] = {
                    "attempted": False,
                    "reason": "LLM slot filling not enabled or not needed.",
                }

            state.slot_status = slot_status_list
            state.meta["fill_slots_node"] = node_meta
            state.status = "slots_filled"

            return state

        except Exception as e:
            node_meta["ok"] = False
            node_meta["error"] = f"{type(e).__name__}: {str(e)}"

            state.errors.append(
                {
                    "node": "fill_slots_node",
                    "type": type(e).__name__,
                    "message": str(e),
                }
            )
            state.meta["fill_slots_node"] = node_meta
            return state

    def invoke(self, state: GeneDataState) -> GeneDataState:
        return self.run(state)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_state(self, state: Any) -> None:
        if state is None:
            raise ValueError("FillSlotsNode received empty state.")

        if not isinstance(state, GeneDataState):
            raise TypeError(
                f"FillSlotsNode expects GeneDataState, got {type(state).__name__}."
            )

        if state.plan is None:
            raise ValueError("GeneDataState.plan cannot be None for fill_slots.")

        if not isinstance(state.plan, ExecutionPlan):
            raise TypeError(
                f"FillSlotsNode expects ExecutionPlan, got {type(state.plan).__name__}."
            )

        if state.plan.tasks is None:
            raise ValueError("ExecutionPlan.tasks cannot be None.")

    # ------------------------------------------------------------------
    # Base helpers
    # ------------------------------------------------------------------

    def _to_dict(self, obj: Any) -> Any:
        """
        Convert object to dict / primitive if possible.
        """
        if obj is None:
            return None

        if isinstance(obj, dict):
            return obj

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

    def _is_empty_value(self, v: Any) -> bool:
        return v is None or v == "" or v == [] or v == {}

    def _first_non_empty(self, *values: Any) -> Any:
        for v in values:
            if not self._is_empty_value(v):
                return v
        return None

    def _safe_get(self, obj: Any, key: str, default: Any = None) -> Any:
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    def _safe_json_loads(self, text: str) -> Optional[Any]:
        """
        Best-effort JSON parse from raw text.
        """
        if not isinstance(text, str) or not text.strip():
            return None

        text = text.strip()

        try:
            return json.loads(text)
        except Exception:
            pass

        # try extracting the first JSON object / array block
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

    # ------------------------------------------------------------------
    # LLM control helpers
    # ------------------------------------------------------------------

    def _llm_slot_filling_enabled(self) -> bool:
        """
        Whether LLM slot filling is enabled by config.
        """
        return bool(
            self.config.get("enable_llm_slot_filling")
            or self.config.get("use_llm_slot_filling")
            or self.config.get("llm_slot_filling", {}).get("enabled", False)
        )

    def _llm_force_fill(self) -> bool:
        return bool(
            self.config.get("force_llm_slot_filling")
            or self.config.get("llm_slot_filling", {}).get("force", False)
        )

    def _should_attempt_llm_fill(
        self,
        state: GeneDataState,
        current_slot_status: List[Dict[str, Any]],
    ) -> bool:
        """
        Decide whether to invoke LLM slot filling.
        """
        if not self._llm_slot_filling_enabled():
            return False

        if self.prompt_runner is None and self.llm_client is None:
            return False

        if self._llm_force_fill():
            return True

        if not current_slot_status:
            return True

        # any unready task -> attempt llm
        for st in current_slot_status:
            if st.get("is_ready") is not True:
                return True

        # allow config to always enhance even if ready
        if bool(self.config.get("llm_slot_filling", {}).get("enhance_even_if_ready", False)):
            return True

        return False

    def _build_available_tools_spec(self, state: GeneDataState) -> List[Dict[str, Any]]:
        """
        Convert current plan tasks into a lightweight available-tools spec
        for prompt consumption.
        """
        tools: List[Dict[str, Any]] = []
        for task in state.plan.tasks:
            task_meta = self._to_dict(task.metadata) or {}
            tools.append(
                {
                    "task_id": task.task_id,
                    "task_name": task.task_name,
                    "tool_name": task.tool_name,
                    "action": task.action,
                    "required_slots": task_meta.get("required_slots") or self._infer_required_slots_from_task(task),
                    "optional_slots": task_meta.get("optional_slots") or self._infer_optional_slots_from_task(task),
                    "current_parameters": self._to_dict(task.parameters) or {},
                }
            )
        return tools

    def _attempt_llm_fill(
        self,
        state: GeneDataState,
        request_dict: Dict[str, Any],
        parsed_query_dict: Dict[str, Any],
        semantic_dict: Dict[str, Any],
        current_candidates: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Run LLM slot filling and return a structured result.
        """
        try:
            raw_query = self._first_non_empty(
                request_dict.get("query"),
                request_dict.get("raw_query"),
                parsed_query_dict.get("raw_query"),
                current_candidates.get("raw_query"),
                "",
            )

            available_tools = self._build_available_tools_spec(state)
            extra_instruction = self.config.get("llm_slot_filling", {}).get("extra_instruction")

            bundle = build_slot_filling_prompt_bundle(
                raw_query=raw_query,
                parsed_query=parsed_query_dict,
                available_tools=available_tools,
                extra_instruction=extra_instruction,
            )

            raw_llm_output = self._run_prompt_bundle(bundle)
            llm_result_dict = self._normalize_llm_slot_result(raw_llm_output)

            if not isinstance(llm_result_dict, dict):
                return {
                    "ok": False,
                    "reason": "LLM output could not be parsed into JSON object.",
                    "summary": {
                        "raw_type": type(raw_llm_output).__name__,
                    },
                }

            candidate_slots = self._extract_candidate_slots_from_llm_result(llm_result_dict)
            task_slot_overrides = self._convert_llm_result_to_task_overrides(
                llm_result=llm_result_dict,
                state=state,
            )

            return {
                "ok": True,
                "reason": "LLM slot filling succeeded.",
                "global_slot_result": llm_result_dict,
                "candidate_slots": candidate_slots,
                "task_slot_overrides": task_slot_overrides,
                "summary": {
                    "candidate_slot_keys": sorted(list(candidate_slots.keys())),
                    "num_task_overrides": len(task_slot_overrides),
                    "ready_for_execution": llm_result_dict.get("ready_for_execution"),
                    "missing_slots": llm_result_dict.get("missing_slots", []),
                },
            }

        except Exception as e:
            return {
                "ok": False,
                "reason": f"{type(e).__name__}: {str(e)}",
                "summary": {},
            }

    def _run_prompt_bundle(self, bundle: Dict[str, str]) -> Any:
        """
        Try multiple prompt runner / llm client interfaces.

        Expected bundle:
        {
            "system_prompt": "...",
            "user_prompt": "..."
        }
        """
        system_prompt = bundle.get("system_prompt", "")
        user_prompt = bundle.get("user_prompt", "")

        # --------------------------------------------------------------
        # prompt_runner paths
        # --------------------------------------------------------------
        if self.prompt_runner is not None:
            # 1) prompt_runner.run(system_prompt=..., user_prompt=...)
            if hasattr(self.prompt_runner, "run") and callable(getattr(self.prompt_runner, "run")):
                try:
                    return self.prompt_runner.run(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                    )
                except TypeError:
                    pass
                except Exception:
                    # continue trying other interfaces
                    pass

            # 2) prompt_runner.run(prompt_bundle=...)
            if hasattr(self.prompt_runner, "run") and callable(getattr(self.prompt_runner, "run")):
                try:
                    return self.prompt_runner.run(prompt_bundle=bundle)
                except Exception:
                    pass

            # 3) prompt_runner.invoke(system_prompt=..., user_prompt=...)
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

            # 4) prompt_runner.invoke(bundle)
            if hasattr(self.prompt_runner, "invoke") and callable(getattr(self.prompt_runner, "invoke")):
                try:
                    return self.prompt_runner.invoke(bundle)
                except Exception:
                    pass

        # --------------------------------------------------------------
        # llm_client paths
        # --------------------------------------------------------------
        if self.llm_client is not None:
            # 1) llm_client.run(system_prompt=..., user_prompt=...)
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

            # 2) llm_client.generate(system_prompt=..., user_prompt=...)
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

            # 3) llm_client.chat(messages=[...])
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
            "No compatible prompt_runner / llm_client interface available for slot filling."
        )

    def _normalize_llm_slot_result(self, raw_output: Any) -> Optional[Dict[str, Any]]:
        """
        Normalize LLM tool response into a dict.
        """
        if raw_output is None:
            return None

        # direct dict
        if isinstance(raw_output, dict):
            # common wrappers
            if "content" in raw_output and isinstance(raw_output["content"], str):
                parsed = self._safe_json_loads(raw_output["content"])
                if isinstance(parsed, dict):
                    return parsed

            if "text" in raw_output and isinstance(raw_output["text"], str):
                parsed = self._safe_json_loads(raw_output["text"])
                if isinstance(parsed, dict):
                    return parsed

            if "output_text" in raw_output and isinstance(raw_output["output_text"], str):
                parsed = self._safe_json_loads(raw_output["output_text"])
                if isinstance(parsed, dict):
                    return parsed

            # maybe already the JSON object
            if "intent" in raw_output or "filled_slots" in raw_output or "missing_slots" in raw_output:
                return raw_output

        # raw str
        if isinstance(raw_output, str):
            parsed = self._safe_json_loads(raw_output)
            if isinstance(parsed, dict):
                return parsed
            return None

        # object with content/text/output_text attributes
        for attr in ["content", "text", "output_text"]:
            value = getattr(raw_output, attr, None)
            if isinstance(value, str):
                parsed = self._safe_json_loads(value)
                if isinstance(parsed, dict):
                    return parsed

        return None

    def _extract_candidate_slots_from_llm_result(
        self,
        llm_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Convert global LLM slot result into canonical candidates pool.
        """
        filled_slots = self._to_dict(llm_result.get("filled_slots")) or {}
        optional_context = self._to_dict(llm_result.get("optional_context")) or {}

        out: Dict[str, Any] = {}

        gene = self._first_non_empty(
            llm_result.get("gene"),
            filled_slots.get("gene"),
            filled_slots.get("gene_symbol"),
            filled_slots.get("genename"),
        )
        if not self._is_empty_value(gene):
            out["gene_symbol"] = gene
            out["gene_name"] = gene
            out["gene"] = gene
            out["symbol"] = gene
            out["genename"] = gene

        canonical_keys = [
            "gene_symbol",
            "gene_name",
            "alias",
            "gene_id",
            "ncbi_gene_id",
            "ensembl_id",
            "disease_name",
            "focus",
            "species",
            "organism",
            "query",
            "limit",
            "page",
            "page_size",
            "top_k",
            "offset",
            "source",
        ]

        for key in canonical_keys:
            value = self._first_non_empty(
                filled_slots.get(key),
                optional_context.get(key),
            )
            if not self._is_empty_value(value):
                out[key] = value

        # compatibility aliases
        if "gene_symbol" in out:
            out["gene"] = out["gene_symbol"]
            out["symbol"] = out["gene_symbol"]
            out["genename"] = out.get("gene_name", out["gene_symbol"])

        # special mappings
        if not self._is_empty_value(optional_context.get("disease_name")) and self._is_empty_value(out.get("disease_name")):
            out["disease_name"] = optional_context["disease_name"]

        return out

    def _convert_llm_result_to_task_overrides(
        self,
        llm_result: Dict[str, Any],
        state: GeneDataState,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Convert global LLM result to per-task parameter overrides.

        Current prompt returns one global slot object, not one object per task.
        We therefore project its filled_slots into tasks whose required/optional
        slots overlap.
        """
        task_overrides: Dict[str, Dict[str, Any]] = {}
        filled_slots = self._to_dict(llm_result.get("filled_slots")) or {}

        if not filled_slots:
            return task_overrides

        for task in state.plan.tasks:
            required_slots = (self._to_dict(task.metadata) or {}).get("required_slots")
            if required_slots is None:
                required_slots = self._infer_required_slots_from_task(task)

            optional_slots = (self._to_dict(task.metadata) or {}).get("optional_slots")
            if optional_slots is None:
                optional_slots = self._infer_optional_slots_from_task(task)

            candidate_task_params: Dict[str, Any] = {}

            for slot_name in list(required_slots) + list(optional_slots):
                slot_norm = self._normalize_slot_name(slot_name)
                task_param_key = self._map_slot_to_parameter_key(slot_norm, task)

                # search multiple key aliases inside filled_slots
                candidate_value = self._first_non_empty(
                    filled_slots.get(slot_norm),
                    filled_slots.get(task_param_key),
                    filled_slots.get("gene") if slot_norm == "gene_symbol" else None,
                )

                if not self._is_empty_value(candidate_value):
                    candidate_task_params[task_param_key] = candidate_value

            if candidate_task_params:
                task_overrides[task.task_id] = candidate_task_params

        return task_overrides

    def _merge_task_override_into_task(
        self,
        task: PlanTask,
        task_override: Dict[str, Any],
    ) -> None:
        """
        Merge LLM task override into task.parameters conservatively.
        Existing non-empty rule-based parameters are preserved.
        """
        if not task_override:
            return

        if task.parameters is None:
            task.parameters = {}

        for k, v in task_override.items():
            if self._is_empty_value(task.parameters.get(k)) and not self._is_empty_value(v):
                task.parameters[k] = v

        if task.metadata is None:
            task.metadata = {}

        task.metadata["llm_override_applied"] = True
        task.metadata["llm_override_keys"] = sorted(list(task_override.keys()))

    # ------------------------------------------------------------------
    # Entity extraction helpers
    # ------------------------------------------------------------------

    def _extract_gene_symbol_from_text(self, text: Any) -> Optional[str]:
        """
        从自然语言 query 中做轻量规则抽取。
        只用于兜底，不替代 parse_query 的结构化输出。
        """
        if not isinstance(text, str) or not text.strip():
            return None

        matches = self.GENE_SYMBOL_PATTERN.findall(text)
        if not matches:
            return None

        stopwords = {
            "AND", "OR", "NOT", "THE", "GENE", "DNA", "RNA",
            "API", "GET", "POST", "HTTP", "JSON", "QUERY",
        }

        for m in matches:
            if m in stopwords:
                continue
            if len(m) >= 2:
                return m

        return matches[0]

    def _extract_first_gene_from_entities(self, entities: Any) -> Optional[str]:
        """
        兼容:
        - ["TP53"]
        - [{"text":"TP53","type":"gene"}]
        - {"gene":"TP53"}
        """
        if entities is None:
            return None

        if isinstance(entities, dict):
            return self._first_non_empty(
                entities.get("gene_symbol"),
                entities.get("symbol"),
                entities.get("gene"),
                entities.get("genename"),
                entities.get("name"),
            )

        if isinstance(entities, list):
            for item in entities:
                value = self._extract_first_gene_from_entities(item)
                if not self._is_empty_value(value):
                    return value
            return None

        if isinstance(entities, str):
            guess = self._extract_gene_symbol_from_text(entities)
            return guess or entities

        return None

    def _extract_gene_from_query_units(self, query_units: Any) -> Optional[str]:
        if not isinstance(query_units, list):
            return None

        for unit in query_units:
            unit_dict = self._to_dict(unit) or {}
            entity_type = str(unit_dict.get("entity_type", "")).lower()
            normalized_entity = unit_dict.get("normalized_entity")
            entity_text = unit_dict.get("entity_text")

            if entity_type == "gene":
                return self._first_non_empty(
                    normalized_entity,
                    entity_text,
                )

        for unit in query_units:
            unit_dict = self._to_dict(unit) or {}
            value = self._first_non_empty(
                unit_dict.get("normalized_entity"),
                unit_dict.get("entity_text"),
            )
            if not self._is_empty_value(value):
                guess = self._extract_gene_symbol_from_text(value)
                if guess:
                    return guess

        return None

    # ------------------------------------------------------------------
    # Candidate extraction
    # ------------------------------------------------------------------

    def _collect_candidate_slots(
        self,
        request: Optional[Dict[str, Any]],
        parsed_query: Optional[Dict[str, Any]],
        semantic: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Flatten useful values from request / parsed_query / semantic.

        内部统一 canonical keys:
        - gene_symbol
        - gene_name
        - disease_name
        - query
        - raw_query
        - limit / page / offset / ...
        """
        request = request or {}
        parsed_query = parsed_query or {}
        semantic = semantic or {}

        req_query = request.get("query")
        req_params = request.get("params") or {}
        req_filters = request.get("filters") or {}

        pq_constraints = parsed_query.get("constraints") or {}
        pq_entities = parsed_query.get("entities")
        pq_intents = parsed_query.get("intents") or []
        pq_units = parsed_query.get("query_units") or []

        sem_slots = semantic.get("slots") or {}
        sem_entities = semantic.get("entities") or {}
        sem_constraints = semantic.get("constraints") or {}

        gene_from_entities = self._extract_first_gene_from_entities(pq_entities)
        gene_from_query_units = self._extract_gene_from_query_units(pq_units)
        gene_from_query_text = self._extract_gene_symbol_from_text(req_query)

        candidates: Dict[str, Any] = {}

        # -------- query / raw_query / intent --------
        candidates["query"] = self._first_non_empty(
            req_query,
            parsed_query.get("raw_query"),
        )
        candidates["raw_query"] = self._first_non_empty(
            request.get("raw_query"),
            req_query,
            parsed_query.get("raw_query"),
        )
        candidates["intent"] = self._first_non_empty(
            request.get("intent"),
            pq_intents[0] if pq_intents else None,
            semantic.get("intent"),
            parsed_query.get("intent"),
        )
        candidates["intents"] = pq_intents

        # -------- canonical gene slots --------
        candidates["gene_symbol"] = self._first_non_empty(
            req_params.get("gene_symbol"),
            req_params.get("symbol"),
            req_params.get("genename"),
            req_params.get("gene"),
            req_params.get("gene_name"),
            parsed_query.get("gene"),
            sem_slots.get("gene_symbol"),
            sem_slots.get("symbol"),
            sem_slots.get("genename"),
            sem_slots.get("gene"),
            sem_entities.get("gene_symbol"),
            sem_entities.get("symbol"),
            sem_entities.get("gene"),
            gene_from_query_units,
            gene_from_entities,
            gene_from_query_text,
        )

        candidates["gene_name"] = self._first_non_empty(
            req_params.get("gene_name"),
            req_params.get("genename"),
            parsed_query.get("gene"),
            sem_slots.get("gene_name"),
            sem_slots.get("genename"),
            sem_entities.get("gene_name"),
            sem_entities.get("genename"),
            candidates["gene_symbol"],
        )

        candidates["alias"] = self._first_non_empty(
            req_params.get("alias"),
            sem_slots.get("alias"),
            sem_entities.get("alias"),
        )

        candidates["gene_id"] = self._first_non_empty(
            req_params.get("gene_id"),
            req_params.get("id"),
            sem_slots.get("gene_id"),
            sem_entities.get("gene_id"),
        )

        candidates["ncbi_gene_id"] = self._first_non_empty(
            req_params.get("ncbi_gene_id"),
            sem_slots.get("ncbi_gene_id"),
            sem_entities.get("ncbi_gene_id"),
        )

        candidates["ensembl_id"] = self._first_non_empty(
            req_params.get("ensembl_id"),
            sem_slots.get("ensembl_id"),
            sem_entities.get("ensembl_id"),
        )

        # -------- disease / focus --------
        candidates["disease_name"] = self._first_non_empty(
            req_params.get("disease_name"),
            req_params.get("disease"),
            pq_constraints.get("disease_name"),
            pq_constraints.get("disease"),
            sem_slots.get("disease_name"),
            sem_slots.get("disease"),
            sem_entities.get("disease_name"),
            sem_entities.get("disease"),
        )

        candidates["focus"] = self._first_non_empty(
            req_params.get("focus"),
            req_filters.get("focus"),
            pq_constraints.get("focus"),
            sem_constraints.get("focus"),
            candidates["disease_name"],
        )

        # -------- constraints --------
        candidates["species"] = self._first_non_empty(
            req_params.get("species"),
            req_filters.get("species"),
            pq_constraints.get("species"),
            sem_constraints.get("species"),
        )

        candidates["organism"] = self._first_non_empty(
            req_params.get("organism"),
            req_filters.get("organism"),
            pq_constraints.get("organism"),
            sem_constraints.get("organism"),
        )

        candidates["source"] = self._first_non_empty(
            req_params.get("source"),
            req_filters.get("source"),
            sem_constraints.get("source"),
        )

        # -------- pagination / control --------
        candidates["page"] = self._first_non_empty(
            req_params.get("page"),
            request.get("page"),
        )

        candidates["page_size"] = self._first_non_empty(
            req_params.get("page_size"),
            req_params.get("limit"),
            request.get("page_size"),
            request.get("limit"),
        )

        candidates["limit"] = self._first_non_empty(
            req_params.get("limit"),
            req_params.get("page_size"),
            request.get("limit"),
            request.get("page_size"),
            pq_constraints.get("limit"),
        )

        candidates["top_k"] = self._first_non_empty(
            req_params.get("top_k"),
            pq_constraints.get("top_k"),
            sem_constraints.get("top_k"),
        )

        candidates["offset"] = self._first_non_empty(
            req_params.get("offset"),
            request.get("offset"),
        )

        # -------- compatibility aliases for downstream debugging --------
        candidates["genename"] = candidates["gene_name"]
        candidates["symbol"] = candidates["gene_symbol"]
        candidates["gene"] = candidates["gene_symbol"]

        return candidates

    # ------------------------------------------------------------------
    # Slot mapping rules
    # ------------------------------------------------------------------

    def _normalize_slot_name(self, slot_name: str) -> str:
        """
        Normalize slot name to canonical internal slot name.
        """
        s = (slot_name or "").strip().lower()

        alias_map = {
            # gene related
            "gene": "gene_symbol",
            "genename": "gene_symbol",
            "gene_name": "gene_symbol",
            "name": "gene_symbol",
            "symbol": "gene_symbol",
            "gene_symbol": "gene_symbol",
            "symbol_name": "gene_symbol",

            # alias
            "gene_alias": "alias",
            "synonym": "alias",
            "synonyms": "alias",

            # ids
            "id": "gene_id",
            "gid": "gene_id",

            # disease
            "disease": "disease_name",
            "disease_name": "disease_name",

            # taxonomy
            "organism_name": "organism",
            "taxon": "species",
            "species_name": "species",

            # query
            "q": "query",
            "keyword": "query",
            "text": "query",
        }

        return alias_map.get(s, s)

    def _resolve_slot_value(self, slot_name: str, candidates: Dict[str, Any]) -> Any:
        """
        Resolve one canonical slot value from candidate pool.
        """
        slot_name = self._normalize_slot_name(slot_name)

        if slot_name in candidates and not self._is_empty_value(candidates[slot_name]):
            return candidates[slot_name]

        fallback_map = {
            "gene_symbol": ["gene_name", "alias", "query"],
            "gene_name": ["gene_symbol", "alias"],
            "alias": ["gene_symbol", "gene_name"],
            "gene_id": ["ncbi_gene_id", "ensembl_id"],
            "species": ["organism"],
            "organism": ["species"],
            "query": ["gene_symbol", "gene_name", "alias"],
            "limit": ["page_size", "top_k"],
            "page_size": ["limit", "top_k"],
            "focus": ["disease_name"],
            "disease_name": ["focus"],
        }

        for alt in fallback_map.get(slot_name, []):
            v = candidates.get(alt)
            if not self._is_empty_value(v):
                return v

        return None

    def _infer_required_slots_from_task(self, task: PlanTask) -> List[str]:
        """
        Infer required slots from task_name / tool_name / action.
        内部统一使用 canonical slot names.
        """
        task_name = (task.task_name or "").lower()
        tool_name = (task.tool_name or "").lower()
        action = (task.action or "").lower()
        merged = " ".join([task_name, tool_name, action])

        if "alias" in merged:
            return ["gene_symbol"]

        if "disease" in merged and "association" in merged:
            return ["gene_symbol"]

        if "evidence" in merged or "literature" in merged or "pubmed" in merged:
            return ["gene_symbol"]

        if "phenotype" in merged or "hpo" in merged:
            return ["gene_symbol"]

        if "summary" in merged:
            return ["gene_symbol"]

        if "position" in merged:
            return ["gene_symbol"]

        if "lof" in merged:
            return ["gene_symbol"]

        if "drug" in merged or "connection" in merged:
            return ["gene_symbol"]

        if "search_gene" in merged or "gene_search" in merged:
            return ["query"]

        return []

    def _infer_optional_slots_from_task(self, task: PlanTask) -> List[str]:
        task_name = (task.task_name or "").lower()
        tool_name = (task.tool_name or "").lower()
        action = (task.action or "").lower()
        merged = " ".join([task_name, tool_name, action])

        optional: List[str] = []

        if any(x in merged for x in ["alias", "association", "evidence", "literature", "pubmed"]):
            optional.extend(["focus", "species", "limit"])

        if any(x in merged for x in ["drug", "connection"]):
            optional.extend(["limit"])

        if "search_gene" in merged or "gene_search" in merged:
            optional.extend(["gene_symbol", "species", "limit"])

        seen = set()
        uniq: List[str] = []
        for x in optional:
            x_norm = self._normalize_slot_name(x)
            if x_norm not in seen:
                seen.add(x_norm)
                uniq.append(x_norm)

        return uniq

    def _map_slot_to_parameter_key(self, slot_name: str, task: PlanTask) -> str:
        """
        Map canonical slot name to canonical task.parameters key.
        这里不再映射成 endpoint payload 的 genename / gene。
        具体 API payload 映射留给 execute_tools / payload_builder。
        """
        slot_name = self._normalize_slot_name(slot_name)

        mapping = {
            "gene_symbol": "gene_symbol",
            "gene_name": "gene_name",
            "alias": "alias",
            "gene_id": "gene_id",
            "ncbi_gene_id": "ncbi_gene_id",
            "ensembl_id": "ensembl_id",
            "disease_name": "disease_name",
            "species": "species",
            "organism": "organism",
            "query": "query",
            "focus": "focus",
            "limit": "limit",
            "page": "page",
            "page_size": "page_size",
            "top_k": "top_k",
            "offset": "offset",
            "source": "source",
        }

        return mapping.get(slot_name, slot_name)

    # ------------------------------------------------------------------
    # Task filling
    # ------------------------------------------------------------------

    def _fill_single_task(
        self,
        task: PlanTask,
        candidates: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Fill one PlanTask.parameters in-place and return slot status.
        """
        if task.parameters is None:
            task.parameters = {}

        if task.metadata is None:
            task.metadata = {}

        existing_args: Dict[str, Any] = dict(task.parameters)

        required_slots = task.metadata.get("required_slots")
        if required_slots is None:
            required_slots = self._infer_required_slots_from_task(task)

        optional_slots = task.metadata.get("optional_slots")
        if optional_slots is None:
            optional_slots = self._infer_optional_slots_from_task(task)

        required_slots = [self._normalize_slot_name(x) for x in required_slots]
        optional_slots = [self._normalize_slot_name(x) for x in optional_slots]

        missing_slots: List[str] = []
        resolved_from: Dict[str, str] = {}

        # fill required
        for slot in required_slots:
            param_key = self._map_slot_to_parameter_key(slot, task)

            if not self._is_empty_value(existing_args.get(param_key)):
                resolved_from[slot] = "existing_parameters"
                continue

            value = self._resolve_slot_value(slot, candidates)
            if self._is_empty_value(value):
                missing_slots.append(slot)
            else:
                existing_args[param_key] = value
                resolved_from[slot] = "candidates"

        # fill optional
        for slot in optional_slots:
            param_key = self._map_slot_to_parameter_key(slot, task)

            if not self._is_empty_value(existing_args.get(param_key)):
                resolved_from[slot] = resolved_from.get(slot, "existing_parameters")
                continue

            value = self._resolve_slot_value(slot, candidates)
            if not self._is_empty_value(value):
                existing_args[param_key] = value
                resolved_from[slot] = "candidates"

        # special handling:
        # generic gene search 通常要求 query；如果 query 是自然语言，也附带 gene_symbol 方便下游决定用哪个字段
        merged_name = " ".join([
            str(task.task_name or "").lower(),
            str(task.tool_name or "").lower(),
            str(task.action or "").lower(),
        ])

        if ("search_gene" in merged_name or "gene_search" in merged_name):
            if self._is_empty_value(existing_args.get("query")):
                if not self._is_empty_value(candidates.get("gene_symbol")):
                    existing_args["query"] = candidates["gene_symbol"]
                    resolved_from["query"] = "gene_symbol_fallback"

        is_ready = len(missing_slots) == 0

        task.parameters = existing_args
        task.metadata["required_slots"] = required_slots
        task.metadata["optional_slots"] = optional_slots
        task.metadata["missing_slots"] = missing_slots
        task.metadata["is_ready"] = is_ready

        slot_status = {
            "task_id": task.task_id,
            "task_name": task.task_name,
            "tool_name": task.tool_name,
            "action": task.action,
            "required_slots": required_slots,
            "optional_slots": optional_slots,
            "filled_args": existing_args,
            "missing_slots": missing_slots,
            "is_ready": is_ready,
            "resolved_from": resolved_from,
        }

        return slot_status


# ----------------------------------------------------------------------
# Local test
# ----------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 80)
    print("FillSlotsNode Test")
    print("=" * 80)

    from AGT.branches.gene_data.schemas.request_schema import GeneDataRequest
    from AGT.branches.gene_data.schemas.state_schema import GeneDataState
    from AGT.branches.gene_data.schemas.parsed_query_schema import ParsedQuery, QueryUnit
    from AGT.branches.gene_data.schemas.plan_schema import ExecutionPlan, PlanTask

    class DummyPromptRunner:
        """
        Minimal compatible prompt runner for local demo.
        Returns JSON string in the format expected by slot_filling_prompt.py
        """

        def run(self, system_prompt: str, user_prompt: str) -> str:
            _ = system_prompt
            _ = user_prompt
            return json.dumps(
                {
                    "intent": "gene_literature",
                    "tool_name": "gene_literature",
                    "gene": "TP53",
                    "filled_slots": {
                        "gene_symbol": "TP53",
                        "gene": "TP53",
                        "query": "TP53",
                        "focus": "乳腺癌",
                        "limit": 5,
                    },
                    "missing_slots": [],
                    "optional_context": {
                        "disease_name": "乳腺癌"
                    },
                    "ready_for_execution": True,
                    "confidence": 0.93,
                    "raw_query": "查 TP53 的别名和相关疾病，重点看乳腺癌",
                    "notes": [
                        "Demo LLM response."
                    ],
                },
                ensure_ascii=False,
            )

    request = GeneDataRequest(
        query="查 TP53 的别名和相关疾病，重点看乳腺癌",
        user_id="demo_user",
        source="local_test",
    )

    parsed_query = ParsedQuery(
        raw_query=request.query,
        entities=["TP53"],
        intents=["alias_search", "disease_association"],
        query_units=[
            QueryUnit(
                entity_text="TP53",
                intent="alias_search",
                entity_type="gene",
                normalized_entity="TP53",
            ),
            QueryUnit(
                entity_text="TP53",
                intent="disease_association",
                entity_type="gene",
                normalized_entity="TP53",
                constraints={"focus": "乳腺癌"},
            ),
        ],
        constraints={"focus": "乳腺癌"},
        semantic_tags=["gene_query", "multi_intent"],
        needs_disambiguation=False,
        confidence=0.92,
        metadata={"source": "local_test"},
    )

    plan = ExecutionPlan(
        tasks=[
            PlanTask(
                task_id="task_001",
                task_name="gene_alias_search",
                tool_name="gene_alias_search_tool",
                action="search_alias",
                parameters={},
                priority=10,
                metadata={},
            ),
            PlanTask(
                task_id="task_002",
                task_name="gene_disease_association_search",
                tool_name="gene_disease_association_tool",
                action="search_association",
                parameters={},
                priority=20,
                metadata={},
            ),
            PlanTask(
                task_id="task_003",
                task_name="gene_evidence_search",
                tool_name="gene_evidence_search_tool",
                action="search_evidence",
                parameters={},
                priority=25,
                metadata={},
            ),
            PlanTask(
                task_id="task_004",
                task_name="generic_gene_search",
                tool_name="gene_search_tool",
                action="search_gene",
                parameters={},
                priority=30,
                metadata={},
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
        status="plan_built",
        parsed_query=parsed_query,
        plan=plan,
        errors=[],
        meta={},
    )

    print("\n--- Rule-only mode ---")
    node_rule = FillSlotsNode(config={"debug": True})
    new_state_rule = node_rule.run(state)

    print("\nState Status:")
    print(new_state_rule.status)

    print("\nSlot Status:")
    print(json.dumps(new_state_rule.slot_status, ensure_ascii=False, indent=2))

    print("\nNode Meta:")
    print(json.dumps(new_state_rule.meta.get("fill_slots_node", {}), ensure_ascii=False, indent=2))

    print("\nUpdated Tasks:")
    for task in new_state_rule.plan.tasks:
        print(
            json.dumps(
                {
                    "task_id": task.task_id,
                    "task_name": task.task_name,
                    "tool_name": task.tool_name,
                    "action": task.action,
                    "parameters": task.parameters,
                    "metadata": task.metadata,
                },
                ensure_ascii=False,
                indent=2,
            )
        )

    # rebuild fresh state for llm demo to avoid in-place carry-over confusion
    plan2 = ExecutionPlan(
        tasks=[
            PlanTask(
                task_id="task_001",
                task_name="gene_alias_search",
                tool_name="gene_alias_search_tool",
                action="search_alias",
                parameters={},
                priority=10,
                metadata={},
            ),
            PlanTask(
                task_id="task_002",
                task_name="gene_disease_association_search",
                tool_name="gene_disease_association_tool",
                action="search_association",
                parameters={},
                priority=20,
                metadata={},
            ),
            PlanTask(
                task_id="task_003",
                task_name="gene_evidence_search",
                tool_name="gene_evidence_search_tool",
                action="search_evidence",
                parameters={},
                priority=25,
                metadata={},
            ),
            PlanTask(
                task_id="task_004",
                task_name="generic_gene_search",
                tool_name="gene_search_tool",
                action="search_gene",
                parameters={},
                priority=30,
                metadata={},
            ),
        ],
        dependencies=[],
        execution_mode="sequential",
        status="ready",
        is_valid=True,
        confidence=0.95,
        metadata={"source": "local_test"},
    )

    state2 = GeneDataState(
        request=request,
        branch_name="gene_data",
        status="plan_built",
        parsed_query=parsed_query,
        plan=plan2,
        errors=[],
        meta={},
    )

    print("\n--- Rule + LLM mode ---")
    node_llm = FillSlotsNode(
        config={
            "debug": True,
            "enable_llm_slot_filling": True,
            "force_llm_slot_filling": True,
        },
        prompt_runner=DummyPromptRunner(),
    )
    new_state_llm = node_llm.run(state2)

    print("\nState Status:")
    print(new_state_llm.status)

    print("\nSlot Status:")
    print(json.dumps(new_state_llm.slot_status, ensure_ascii=False, indent=2))

    print("\nNode Meta:")
    print(json.dumps(new_state_llm.meta.get("fill_slots_node", {}), ensure_ascii=False, indent=2))

    print("\nUpdated Tasks:")
    for task in new_state_llm.plan.tasks:
        print(
            json.dumps(
                {
                    "task_id": task.task_id,
                    "task_name": task.task_name,
                    "tool_name": task.tool_name,
                    "action": task.action,
                    "parameters": task.parameters,
                    "metadata": task.metadata,
                },
                ensure_ascii=False,
                indent=2,
            )
        )