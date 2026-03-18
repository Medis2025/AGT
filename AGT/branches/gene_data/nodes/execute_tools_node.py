#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Gene Data Execute Tools Node

AGT.branches.gene_data.nodes.execute_tools_node
===============================================

职责
----
1. 读取 state.plan
2. 将 PlanTask 转换为 ToolCall
3. 通过 registry + executor + api_client 执行工具
4. 将结果统一封装为 ToolResult + RawResult
5. 写回 state.raw_results / state.raw_result_bundle
6. 尽量兼容当前工程中多种 task/tool/action 命名
7. 显式区分：
   - canonical task name
   - requested endpoint name
   - resolved endpoint name

LLM Enhanced 增强点
-------------------
- 保留原始顺序执行主链路
- 增加 llm_client / prompt_runner 兼容入口
- 支持 execution_mode = rule | llm | hybrid
- 支持 LLM 对 endpoint 选择 / 参数补强 / fallback 建议
- 支持执行失败后 LLM-assisted retry / reroute
- 支持 LLM 生成 execution hint，但不破坏原有 executor / registry 轨迹
- 默认仍然以程序化执行链路为主，LLM 只是增强，不直接替代低层工具执行

当前实现
--------
- 支持顺序执行
- 兼容 fill_slots_node 写入的 task.metadata["is_ready"] / ["missing_slots"]
- 对未补齐的 task 不硬执行，而是记录 skipped raw result
- 默认优先使用 tools.executors.GeneToolExecutor
- 默认通过 tools.registry 解析 task/tool/action -> endpoint
- 不在这里做 normalize
- 与新版 payload_builders / executors 对齐
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional, Tuple

from AGT.branches.gene_data.schemas.state_schema import GeneDataState
from AGT.branches.gene_data.schemas.plan_schema import ExecutionPlan, PlanTask
from AGT.branches.gene_data.schemas.tool_schema import ToolCall, ToolResult, ToolBatch
from AGT.branches.gene_data.schemas.raw_result_schema import (
    ResultSource,
    RawRecord,
    RawResult,
    RawResultBundle,
)

from AGT.branches.gene_data.tools.executors import GeneToolExecutor
from AGT.branches.gene_data.tools.registry import (
    get_canonical_task_name,
    get_endpoint_for_task,
    has_task,
)
from AGT.branches.gene_data.tools.endpoint_map import resolve_endpoint_name


class ExecuteToolsNode:
    """
    Execute tool calls generated from ExecutionPlan.

    Supported execution modes
    -------------------------
    1. rule:
        完全按程序规则执行，不调用 LLM 增强
    2. llm:
        优先尝试 LLM 生成 execution hint；失败则回退到规则执行
    3. hybrid:
        规则执行为主，LLM 用于 endpoint/params 增强与失败重试建议
    """

    DEFAULT_EXECUTION_MODE = "hybrid"

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        api_client: Optional[Any] = None,
        registry: Optional[Any] = None,
        executor: Optional[Any] = None,
        llm_client: Optional[Any] = None,
        prompt_runner: Optional[Any] = None,
    ) -> None:
        self.config = config or {}
        self.api_client = api_client
        self.registry = registry
        self.llm_client = llm_client
        self.prompt_runner = prompt_runner

        self.debug = bool(self.config.get("debug", False))
        self.execution_mode = str(
            self.config.get("execution_mode", self.DEFAULT_EXECUTION_MODE)
        ).strip().lower()

        if self.execution_mode not in {"rule", "llm", "hybrid"}:
            self.execution_mode = self.DEFAULT_EXECUTION_MODE

        self.enable_llm_retry = bool(self.config.get("enable_llm_retry", True))
        self.enable_llm_task_hint = bool(self.config.get("enable_llm_task_hint", True))
        self.max_llm_retry_per_task = int(self.config.get("max_llm_retry_per_task", 1) or 1)

        self.executor = executor or self._try_build_executor()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, state: GeneDataState) -> GeneDataState:
        """
        Execute all tasks in state.plan.
        """
        self._validate_state(state)

        if state.raw_results is None:
            state.raw_results = []
        if state.errors is None:
            state.errors = []
        if state.meta is None:
            state.meta = {}

        plan = state.plan
        tasks = plan.get_tasks_in_priority_order()

        request_id = getattr(state.request, "request_id", None) or "unknown_request"

        tool_batch = ToolBatch(
            batch_id=f"batch_{request_id}",
            request_id=request_id,
            execution_mode=getattr(plan, "execution_mode", "sequential"),
            status="running",
            metadata={
                "generated_from": "execute_tools_node",
                "execution_mode": self.execution_mode,
                "llm_available": self._llm_available(),
            },
        )

        raw_result_bundle = RawResultBundle(
            results=[],
            request_id=request_id,
            batch_id=tool_batch.batch_id,
            status="running",
            success=True,
            metadata={
                "generated_from": "execute_tools_node",
                "execution_mode": self.execution_mode,
            },
        )

        node_meta: Dict[str, Any] = {
            "node": "execute_tools_node",
            "ok": True,
            "total_tasks": len(tasks),
            "executed_tasks": 0,
            "skipped_tasks": 0,
            "failed_tasks": 0,
            "successful_tasks": 0,
            "llm_suggested_tasks": 0,
            "llm_retry_attempts": 0,
            "llm_retry_successes": 0,
            "executor_name": self.executor.__class__.__name__ if self.executor else None,
            "api_client_name": self.api_client.__class__.__name__ if self.api_client else None,
            "endpoint_resolution_mode": "registry_then_endpoint_map_then_fallback",
            "execution_mode": self.execution_mode,
        }

        llm_trace: List[Dict[str, Any]] = []

        try:
            for idx, task in enumerate(tasks, start=1):
                task_ready = self._is_task_ready(task)

                llm_hint: Optional[Dict[str, Any]] = None
                if self.execution_mode in {"llm", "hybrid"} and self.enable_llm_task_hint:
                    try:
                        llm_hint = self._build_task_execution_hint(task=task, state=state)
                        if llm_hint:
                            node_meta["llm_suggested_tasks"] += 1
                            llm_trace.append(
                                {
                                    "task_id": task.task_id,
                                    "type": "task_execution_hint",
                                    "hint": llm_hint,
                                }
                            )
                    except Exception as exc:
                        llm_trace.append(
                            {
                                "task_id": task.task_id,
                                "type": "task_execution_hint_error",
                                "error": f"{type(exc).__name__}: {str(exc)}",
                            }
                        )

                tool_call = self._task_to_tool_call(
                    task=task,
                    request_id=request_id,
                    call_index=idx,
                    llm_hint=llm_hint,
                )
                tool_batch.add_call(tool_call)

                if not task_ready:
                    tool_result = self._build_not_ready_tool_result(tool_call, task, llm_hint=llm_hint)
                    raw_result = self._tool_result_to_raw_result(tool_call, task, tool_result)

                    self._append_raw_result_to_state(state, raw_result)
                    raw_result_bundle.add_result(raw_result)

                    raw_result_bundle.success = False
                    node_meta["skipped_tasks"] += 1
                    node_meta["failed_tasks"] += 1
                    continue

                tool_result = self._execute_one_tool_call(tool_call, task, state=state, llm_hint=llm_hint)

                if (
                    not tool_result.success
                    and self.execution_mode in {"llm", "hybrid"}
                    and self.enable_llm_retry
                    and self._llm_available()
                    and self.max_llm_retry_per_task > 0
                ):
                    retry_result, retry_trace = self._try_llm_repair_and_retry(
                        original_tool_call=tool_call,
                        task=task,
                        state=state,
                        failed_result=tool_result,
                    )
                    llm_trace.extend(retry_trace)

                    if retry_result is not None:
                        node_meta["llm_retry_attempts"] += 1
                        if retry_result.success:
                            node_meta["llm_retry_successes"] += 1
                        tool_result = retry_result

                raw_result = self._tool_result_to_raw_result(tool_call, task, tool_result)

                self._append_raw_result_to_state(state, raw_result)
                raw_result_bundle.add_result(raw_result)

                node_meta["executed_tasks"] += 1
                if tool_result.success:
                    node_meta["successful_tasks"] += 1
                else:
                    raw_result_bundle.success = False
                    node_meta["failed_tasks"] += 1

            tool_batch.status = "completed"
            raw_result_bundle.status = "completed" if raw_result_bundle.success else "partial_failed"

            state.raw_result_bundle = raw_result_bundle
            state.meta["tool_batch"] = tool_batch.to_dict()
            state.meta["execute_tools_node"] = node_meta
            state.meta["execute_tools_node_llm_trace"] = llm_trace
            state.status = "tools_executed"

            return state

        except Exception as e:
            node_meta["ok"] = False
            node_meta["error"] = f"{type(e).__name__}: {str(e)}"

            state.errors.append(
                {
                    "node": "execute_tools_node",
                    "type": type(e).__name__,
                    "message": str(e),
                }
            )

            tool_batch.status = "failed"
            raw_result_bundle.status = "failed"
            raw_result_bundle.success = False

            state.raw_result_bundle = raw_result_bundle
            state.meta["tool_batch"] = tool_batch.to_dict()
            state.meta["execute_tools_node"] = node_meta
            state.meta["execute_tools_node_llm_trace"] = llm_trace
            state.status = "tool_execution_failed"

            return state

    def invoke(self, state: GeneDataState) -> GeneDataState:
        """
        Alias of run().
        """
        return self.run(state)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_state(self, state: Any) -> None:
        """
        Validate state and plan.
        """
        if state is None:
            raise ValueError("ExecuteToolsNode received empty state.")

        if not isinstance(state, GeneDataState):
            raise TypeError(
                f"ExecuteToolsNode expects GeneDataState, got {type(state).__name__}."
            )

        if state.plan is None:
            raise ValueError("GeneDataState.plan cannot be None for execute_tools.")

        if not isinstance(state.plan, ExecutionPlan):
            raise TypeError(
                f"ExecuteToolsNode expects ExecutionPlan, got {type(state.plan).__name__}."
            )

        if state.plan.tasks is None:
            raise ValueError("ExecutionPlan.tasks cannot be None.")

    # ------------------------------------------------------------------
    # Executor setup
    # ------------------------------------------------------------------

    def _try_build_executor(self) -> Optional[Any]:
        """
        Build default executor when api_client is available.
        """
        if self.api_client is None:
            return None

        try:
            return GeneToolExecutor(self.api_client, config=self.config)
        except Exception:
            return None

    # ------------------------------------------------------------------
    # LLM availability / compatibility
    # ------------------------------------------------------------------

    def _llm_available(self) -> bool:
        """
        Whether LLM enhancement path is available.
        """
        return self.prompt_runner is not None or self.llm_client is not None

    def _call_prompt_runner(self, prompt: str) -> Any:
        """
        Compatible prompt_runner invocations.
        """
        runner = self.prompt_runner
        if runner is None:
            return None

        if hasattr(runner, "run"):
            try:
                return runner.run(prompt=prompt)
            except TypeError:
                pass
            try:
                return runner.run(prompt)
            except TypeError:
                pass
            try:
                return runner.run(
                    system_prompt="You are a gene tool routing assistant. Return JSON only.",
                    user_prompt=prompt,
                )
            except TypeError:
                pass

        if hasattr(runner, "invoke"):
            try:
                return runner.invoke(prompt=prompt)
            except TypeError:
                pass
            try:
                return runner.invoke(prompt)
            except TypeError:
                pass
            try:
                return runner.invoke(
                    system_prompt="You are a gene tool routing assistant. Return JSON only.",
                    user_prompt=prompt,
                )
            except TypeError:
                pass

        raise RuntimeError(
            "prompt_runner exists but no compatible run()/invoke() signature succeeded."
        )

    def _call_llm_client(self, prompt: str) -> Any:
        """
        Compatible llm_client invocations.
        """
        client = self.llm_client
        if client is None:
            return None

        if hasattr(client, "generate"):
            try:
                return client.generate(prompt=prompt)
            except TypeError:
                pass
            try:
                return client.generate(prompt)
            except TypeError:
                pass

        if hasattr(client, "complete"):
            try:
                return client.complete(prompt=prompt)
            except TypeError:
                pass
            try:
                return client.complete(prompt)
            except TypeError:
                pass

        if hasattr(client, "invoke"):
            try:
                return client.invoke(prompt=prompt)
            except TypeError:
                pass
            try:
                return client.invoke(prompt)
            except TypeError:
                pass

        if hasattr(client, "chat"):
            try:
                return client.chat(
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a gene tool routing assistant. Return JSON only.",
                        },
                        {"role": "user", "content": prompt},
                    ]
                )
            except TypeError:
                pass

        raise RuntimeError(
            "llm_client exists but no compatible generate()/complete()/invoke()/chat() signature succeeded."
        )

    def _extract_json_from_llm_output(self, llm_output: Any) -> Dict[str, Any]:
        """
        Extract JSON object from various LLM payloads.
        """
        if llm_output is None:
            raise ValueError("LLM output is empty.")

        if isinstance(llm_output, dict):
            if self._looks_like_llm_hint_payload(llm_output):
                return llm_output

            for key in ("text", "content", "response", "output", "answer"):
                if key in llm_output and isinstance(llm_output[key], str):
                    return self._parse_json_text(llm_output[key])

            nested_text = self._extract_text_from_nested_payload(llm_output)
            if nested_text:
                return self._parse_json_text(nested_text)

            raise ValueError("Unable to extract JSON from dict-like LLM output.")

        if isinstance(llm_output, str):
            return self._parse_json_text(llm_output)

        return self._parse_json_text(str(llm_output))

    def _parse_json_text(self, text: str) -> Dict[str, Any]:
        """
        Parse JSON from text.
        """
        if not text or not text.strip():
            raise ValueError("Empty LLM text output.")

        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.lstrip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()

        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = cleaned[start : end + 1]
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed

        raise ValueError("Failed to parse JSON from LLM output.")

    def _extract_text_from_nested_payload(self, payload: Dict[str, Any]) -> Optional[str]:
        """
        Extract nested text from common LLM response payloads.
        """
        direct_keys = ["text", "content", "message", "output", "response", "answer"]
        for key in direct_keys:
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value

        if isinstance(payload.get("message"), dict):
            msg = payload.get("message", {})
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

        if isinstance(payload.get("data"), dict):
            return self._extract_text_from_nested_payload(payload["data"])

        return None

    def _looks_like_llm_hint_payload(self, payload: Dict[str, Any]) -> bool:
        """
        Heuristic for task execution hint payload.
        """
        expected_keys = {
            "suggested_endpoint_name",
            "resolved_endpoint_name",
            "parameters_patch",
            "retryable",
            "reason",
        }
        return len(expected_keys.intersection(set(payload.keys()))) >= 2

    # ------------------------------------------------------------------
    # Task readiness
    # ------------------------------------------------------------------

    def _is_task_ready(self, task: PlanTask) -> bool:
        """
        Read readiness from task.metadata filled by FillSlotsNode.

        Default strategy:
        - if metadata["is_ready"] exists -> use it
        - else assume ready
        """
        metadata = task.metadata or {}
        is_ready = metadata.get("is_ready")
        if is_ready is None:
            return True
        return bool(is_ready)

    def _build_not_ready_tool_result(
        self,
        tool_call: ToolCall,
        task: PlanTask,
        llm_hint: Optional[Dict[str, Any]] = None,
    ) -> ToolResult:
        """
        Build a failure-like ToolResult for tasks not ready to execute.
        """
        metadata = task.metadata or {}
        missing_slots = metadata.get("missing_slots") or []

        result_metadata = {
            "action": tool_call.action,
            "requested_endpoint_name": tool_call.metadata.get("requested_endpoint_name"),
            "resolved_endpoint_name": tool_call.metadata.get("resolved_endpoint_name"),
            "missing_slots": missing_slots,
            "task_name": task.task_name,
            "canonical_task_name": tool_call.metadata.get("canonical_task_name"),
        }
        if llm_hint:
            result_metadata["llm_hint"] = llm_hint

        return ToolResult(
            call_id=tool_call.call_id,
            tool_name=tool_call.tool_name,
            success=False,
            status="skipped",
            raw_payload=None,
            parsed_payload=None,
            error_type="TaskNotReady",
            error_message=(
                f"Task '{task.task_id}' is not ready for execution. "
                f"Missing slots: {missing_slots}"
            ),
            latency_ms=0.0,
            http_status=None,
            metadata=result_metadata,
        )

    # ------------------------------------------------------------------
    # LLM task execution hint
    # ------------------------------------------------------------------

    def _build_task_execution_hint(
        self,
        task: PlanTask,
        state: GeneDataState,
    ) -> Optional[Dict[str, Any]]:
        """
        Ask LLM for execution hint.

        The LLM should only provide hints, not perform execution itself.
        """
        if not self._llm_available():
            return None

        prompt = self._build_task_execution_hint_prompt(task=task, state=state)

        llm_raw = None
        if self.prompt_runner is not None:
            llm_raw = self._call_prompt_runner(prompt)

        if llm_raw is None and self.llm_client is not None:
            llm_raw = self._call_llm_client(prompt)

        if llm_raw is None:
            return None

        payload = self._extract_json_from_llm_output(llm_raw)
        return self._sanitize_llm_hint(payload)

    def _build_task_execution_hint_prompt(
        self,
        task: PlanTask,
        state: GeneDataState,
    ) -> str:
        """
        Build JSON-only prompt for execution hint.
        """
        parsed_query_dict = None
        if getattr(state, "parsed_query", None) is not None:
            try:
                parsed_query_dict = state.parsed_query.to_dict()
            except Exception:
                parsed_query_dict = str(state.parsed_query)

        task_dict = self._plan_task_to_dict(task)

        return f"""
You are a biomedical tool-routing assistant for a gene-data runtime.

Your job is to provide execution hints for one planned task.
You are NOT executing the tool. You only suggest:
1. best endpoint name
2. resolved endpoint name
3. optional parameter patch
4. whether retry/fallback would make sense
5. short reason

Return JSON only.

JSON schema:
{{
  "suggested_endpoint_name": "gene_alias_search",
  "resolved_endpoint_name": "gene_alias_search",
  "parameters_patch": {{"genename": "TP53"}},
  "retryable": true,
  "fallback_endpoint_name": "gene_obscure_search",
  "reason": "alias intent should map to gene_alias_search",
  "confidence": 0.95
}}

Current task:
{json.dumps(task_dict, ensure_ascii=False, indent=2)}

Parsed query:
{json.dumps(parsed_query_dict, ensure_ascii=False, indent=2)}

Allowed rule:
- Do not invent unsupported gene tasks unless clearly necessary.
- Keep parameters_patch minimal.
- Return JSON only.
""".strip()

    def _sanitize_llm_hint(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Sanitize LLM hint payload.
        """
        if not isinstance(payload, dict):
            raise TypeError("LLM hint payload must be dict.")

        suggested_endpoint_name = payload.get("suggested_endpoint_name")
        resolved_endpoint_name = payload.get("resolved_endpoint_name")
        fallback_endpoint_name = payload.get("fallback_endpoint_name")
        parameters_patch = payload.get("parameters_patch") or {}
        retryable = bool(payload.get("retryable", False))
        reason = str(payload.get("reason", "") or "").strip()
        confidence = self._safe_float(payload.get("confidence"), 0.80)

        if suggested_endpoint_name is not None:
            suggested_endpoint_name = str(suggested_endpoint_name).strip() or None
        if resolved_endpoint_name is not None:
            resolved_endpoint_name = str(resolved_endpoint_name).strip() or None
        if fallback_endpoint_name is not None:
            fallback_endpoint_name = str(fallback_endpoint_name).strip() or None

        if not isinstance(parameters_patch, dict):
            parameters_patch = {}

        return {
            "suggested_endpoint_name": suggested_endpoint_name,
            "resolved_endpoint_name": resolved_endpoint_name,
            "parameters_patch": parameters_patch,
            "retryable": retryable,
            "fallback_endpoint_name": fallback_endpoint_name,
            "reason": reason,
            "confidence": confidence,
        }

    # ------------------------------------------------------------------
    # Task -> ToolCall
    # ------------------------------------------------------------------

    def _task_to_tool_call(
        self,
        task: PlanTask,
        request_id: str,
        call_index: int,
        llm_hint: Optional[Dict[str, Any]] = None,
    ) -> ToolCall:
        """
        Convert one PlanTask to ToolCall.

        Naming priority for identifying task semantics:
        1. task.task_name
        2. task.tool_name
        3. task.action

        Endpoint resolution priority:
        1. task.action
        2. registry mapping from task/tool/action
        3. endpoint_map alias resolution
        4. optional LLM hint enhancement
        """
        timeout_seconds = None
        if isinstance(self.config, dict):
            runtime_cfg = self.config.get("runtime", {})
            if isinstance(runtime_cfg, dict):
                timeout_seconds = runtime_cfg.get("tool_timeout_seconds")

        task_metadata = task.metadata or {}

        raw_identity_name = task.task_name or task.tool_name or task.action or f"task_{call_index}"
        canonical_task_name = self._resolve_canonical_task_name(task)

        requested_endpoint_name = self._resolve_requested_endpoint_name(task)
        resolved_endpoint_name = self._resolve_real_endpoint_name(
            task=task,
            requested_endpoint_name=requested_endpoint_name,
        )

        parameters = (task.parameters or {}).copy()

        if llm_hint:
            if llm_hint.get("suggested_endpoint_name"):
                requested_endpoint_name = llm_hint["suggested_endpoint_name"]

            if llm_hint.get("resolved_endpoint_name"):
                resolved_endpoint_name = llm_hint["resolved_endpoint_name"]

            parameters_patch = llm_hint.get("parameters_patch") or {}
            if isinstance(parameters_patch, dict) and parameters_patch:
                parameters = self._merge_parameters(parameters, parameters_patch)

        return ToolCall(
            call_id=f"call_{call_index:03d}",
            tool_name=task.tool_name or raw_identity_name,
            action=resolved_endpoint_name or requested_endpoint_name or task.action or raw_identity_name,
            parameters=parameters,
            related_task_id=task.task_id,
            request_id=request_id,
            priority=task.priority,
            status="pending",
            retry_count=0,
            max_retries=1 if task.retryable else 0,
            timeout_seconds=timeout_seconds,
            confidence=task.confidence,
            metadata={
                "task_name": task.task_name,
                "canonical_task_name": canonical_task_name,
                "requested_endpoint_name": requested_endpoint_name,
                "resolved_endpoint_name": resolved_endpoint_name,
                "generated_from": "plan_task",
                "task_metadata": task_metadata,
                "llm_hint": llm_hint,
            },
        )

    def _resolve_canonical_task_name(self, task: PlanTask) -> Optional[str]:
        """
        Resolve canonical task name from task/tool/action.
        """
        candidate_names = [
            task.task_name,
            task.tool_name,
            task.action,
        ]

        for name in candidate_names:
            canonical = self._safe_get_canonical_task_name(name)
            if canonical:
                return canonical

        return None

    def _resolve_requested_endpoint_name(self, task: PlanTask) -> Optional[str]:
        """
        Resolve the endpoint name requested by the plan layer.

        优先认为 task.action 是 plan 层最直接的 endpoint/action 请求；
        如果没有，再尝试 registry 映射。
        """
        if task.action:
            return task.action

        candidate_names = [
            task.task_name,
            task.tool_name,
        ]
        for name in candidate_names:
            endpoint_name = self._safe_get_endpoint_name(name)
            if endpoint_name:
                return endpoint_name

        return None

    def _resolve_real_endpoint_name(
        self,
        task: PlanTask,
        requested_endpoint_name: Optional[str],
    ) -> Optional[str]:
        """
        Resolve the actual endpoint key in gene_api.yaml.

        Strategy:
        1. resolve requested_endpoint_name via endpoint_map
        2. try registry-derived endpoint and resolve again
        3. try task.action / task_name / tool_name directly via endpoint_map
        4. fallback to unresolved requested name
        """
        candidate_names: List[Optional[str]] = [
            requested_endpoint_name,
            self._safe_get_endpoint_name(task.task_name),
            self._safe_get_endpoint_name(task.tool_name),
            self._safe_get_endpoint_name(task.action),
            task.action,
            task.task_name,
            task.tool_name,
        ]

        gene_api_cfg = self._get_gene_api_config()

        for name in candidate_names:
            if not name:
                continue
            try:
                return resolve_endpoint_name(gene_api_cfg, name)
            except Exception:
                continue

        return requested_endpoint_name

    # ------------------------------------------------------------------
    # Core execution
    # ------------------------------------------------------------------

    def _execute_one_tool_call(
        self,
        tool_call: ToolCall,
        task: PlanTask,
        state: Optional[GeneDataState] = None,
        llm_hint: Optional[Dict[str, Any]] = None,
    ) -> ToolResult:
        """
        Execute one tool call through executor / registry / api_client.

        Strategy:
        1. preferred: self.executor.execute(...)
        2. fallback: registry-like object custom methods
        3. fallback failure ToolResult
        """
        start = time.perf_counter()

        try:
            raw_response = None

            requested_endpoint_name = (
                tool_call.metadata.get("requested_endpoint_name")
                or tool_call.action
            )
            resolved_endpoint_name = (
                tool_call.metadata.get("resolved_endpoint_name")
                or tool_call.action
            )
            canonical_task_name = (
                tool_call.metadata.get("canonical_task_name")
                or task.task_name
                or tool_call.tool_name
            )

            if self.executor is not None:
                raw_response = self._try_executor_execute(
                    executor=self.executor,
                    canonical_task_name=canonical_task_name,
                    requested_endpoint_name=requested_endpoint_name,
                    resolved_endpoint_name=resolved_endpoint_name,
                    tool_call=tool_call,
                )

            if raw_response is None and self.registry is not None:
                raw_response = self._try_registry_execute(
                    registry=self.registry,
                    canonical_task_name=canonical_task_name,
                    requested_endpoint_name=requested_endpoint_name,
                    resolved_endpoint_name=resolved_endpoint_name,
                    tool_call=tool_call,
                )

            if raw_response is None:
                return ToolResult(
                    call_id=tool_call.call_id,
                    tool_name=tool_call.tool_name,
                    success=False,
                    status="failed",
                    raw_payload=None,
                    parsed_payload=None,
                    error_type="ExecutionUnavailable",
                    error_message=(
                        "No compatible executor/registry execution path available "
                        f"for tool '{tool_call.tool_name}'."
                    ),
                    latency_ms=(time.perf_counter() - start) * 1000.0,
                    http_status=None,
                    metadata={
                        "action": tool_call.action,
                        "task_name": task.task_name,
                        "canonical_task_name": canonical_task_name,
                        "requested_endpoint_name": requested_endpoint_name,
                        "resolved_endpoint_name": resolved_endpoint_name,
                        "llm_hint": llm_hint,
                    },
                )

            result = self._coerce_tool_result(tool_call, raw_response)
            result.latency_ms = (time.perf_counter() - start) * 1000.0

            if result.metadata is None:
                result.metadata = {}

            result.metadata.setdefault("task_name", task.task_name)
            result.metadata.setdefault("canonical_task_name", canonical_task_name)
            result.metadata.setdefault("requested_endpoint_name", requested_endpoint_name)
            result.metadata.setdefault("resolved_endpoint_name", resolved_endpoint_name)
            if llm_hint:
                result.metadata.setdefault("llm_hint", llm_hint)

            return result

        except Exception as exc:
            return ToolResult(
                call_id=tool_call.call_id,
                tool_name=tool_call.tool_name,
                success=False,
                status="failed",
                raw_payload=None,
                parsed_payload=None,
                error_type=exc.__class__.__name__,
                error_message=str(exc),
                latency_ms=(time.perf_counter() - start) * 1000.0,
                http_status=None,
                metadata={
                    "action": tool_call.action,
                    "task_name": task.task_name,
                    "canonical_task_name": tool_call.metadata.get("canonical_task_name"),
                    "requested_endpoint_name": tool_call.metadata.get("requested_endpoint_name"),
                    "resolved_endpoint_name": tool_call.metadata.get("resolved_endpoint_name"),
                    "llm_hint": llm_hint,
                },
            )

    def _try_executor_execute(
        self,
        executor: Any,
        canonical_task_name: Optional[str],
        requested_endpoint_name: Optional[str],
        resolved_endpoint_name: Optional[str],
        tool_call: ToolCall,
    ) -> Any:
        """
        Try multiple executor execution method signatures.

        Preferred:
            execute(endpoint_name, params)

        Compatible:
            execute(task_name=..., params=...)
            execute(tool_name=..., parameters=..., action=..., endpoint_name=...)
            execute(canonical_task_name=..., requested_endpoint_name=..., resolved_endpoint_name=..., parameters=...)
            execute(tool_call=...)
        """
        candidate_methods = ["execute", "run", "invoke"]

        primary_name = resolved_endpoint_name or requested_endpoint_name or canonical_task_name or tool_call.tool_name

        for method_name in candidate_methods:
            method = getattr(executor, method_name, None)
            if not callable(method):
                continue

            call_patterns = [
                lambda: method(primary_name, tool_call.parameters),
                lambda: method(endpoint_name=primary_name, params=tool_call.parameters),
                lambda: method(task_name=primary_name, params=tool_call.parameters),
                lambda: method(tool_name=primary_name, parameters=tool_call.parameters),
                lambda: method(
                    tool_name=tool_call.tool_name,
                    parameters=tool_call.parameters,
                    action=requested_endpoint_name,
                    endpoint_name=resolved_endpoint_name,
                ),
                lambda: method(
                    canonical_task_name=canonical_task_name,
                    requested_endpoint_name=requested_endpoint_name,
                    resolved_endpoint_name=resolved_endpoint_name,
                    parameters=tool_call.parameters,
                ),
                lambda: method(tool_call=tool_call),
            ]

            for fn in call_patterns:
                try:
                    return fn()
                except TypeError:
                    continue

        return None

    def _try_registry_execute(
        self,
        registry: Any,
        canonical_task_name: Optional[str],
        requested_endpoint_name: Optional[str],
        resolved_endpoint_name: Optional[str],
        tool_call: ToolCall,
    ) -> Any:
        """
        Compatibility path for a custom registry object supplied externally.
        """
        candidate_methods = ["execute", "execute_tool", "run", "dispatch", "invoke"]

        primary_name = resolved_endpoint_name or requested_endpoint_name or canonical_task_name or tool_call.tool_name

        for method_name in candidate_methods:
            method = getattr(registry, method_name, None)
            if not callable(method):
                continue

            call_patterns = [
                lambda: method(primary_name, tool_call.parameters),
                lambda: method(endpoint_name=primary_name, params=tool_call.parameters),
                lambda: method(task_name=primary_name, params=tool_call.parameters),
                lambda: method(tool_name=primary_name, parameters=tool_call.parameters),
                lambda: method(
                    canonical_task_name=canonical_task_name,
                    requested_endpoint_name=requested_endpoint_name,
                    resolved_endpoint_name=resolved_endpoint_name,
                    parameters=tool_call.parameters,
                ),
                lambda: method(tool_call=tool_call, api_client=self.api_client),
                lambda: method(tool_call=tool_call),
            ]

            for fn in call_patterns:
                try:
                    return fn()
                except TypeError:
                    continue

        return None

    # ------------------------------------------------------------------
    # LLM retry / repair
    # ------------------------------------------------------------------

    def _try_llm_repair_and_retry(
        self,
        original_tool_call: ToolCall,
        task: PlanTask,
        state: GeneDataState,
        failed_result: ToolResult,
    ) -> Tuple[Optional[ToolResult], List[Dict[str, Any]]]:
        """
        Ask LLM whether to retry with patched endpoint / parameters.

        Returns:
            (retry_result or None, retry_trace)
        """
        retry_trace: List[Dict[str, Any]] = []

        try:
            hint = self._build_retry_hint_for_failed_task(
                original_tool_call=original_tool_call,
                task=task,
                state=state,
                failed_result=failed_result,
            )
            retry_trace.append(
                {
                    "task_id": task.task_id,
                    "type": "retry_hint",
                    "hint": hint,
                }
            )

            if not hint:
                return None, retry_trace

            if not hint.get("retryable", False):
                return None, retry_trace

            repaired_tool_call = self._clone_tool_call_with_retry_hint(
                original_tool_call=original_tool_call,
                retry_hint=hint,
            )

            retry_result = self._execute_one_tool_call(
                repaired_tool_call,
                task,
                state=state,
                llm_hint=hint,
            )

            if retry_result.metadata is None:
                retry_result.metadata = {}
            retry_result.metadata["retry_from_call_id"] = original_tool_call.call_id
            retry_result.metadata["retry_reason"] = hint.get("reason")
            retry_result.metadata["retry_hint"] = hint

            return retry_result, retry_trace

        except Exception as exc:
            retry_trace.append(
                {
                    "task_id": task.task_id,
                    "type": "retry_hint_error",
                    "error": f"{type(exc).__name__}: {str(exc)}",
                }
            )
            return None, retry_trace

    def _build_retry_hint_for_failed_task(
        self,
        original_tool_call: ToolCall,
        task: PlanTask,
        state: GeneDataState,
        failed_result: ToolResult,
    ) -> Optional[Dict[str, Any]]:
        """
        Ask LLM for retry suggestion after a failed execution.
        """
        if not self._llm_available():
            return None

        prompt = self._build_retry_hint_prompt(
            original_tool_call=original_tool_call,
            task=task,
            state=state,
            failed_result=failed_result,
        )

        llm_raw = None
        if self.prompt_runner is not None:
            llm_raw = self._call_prompt_runner(prompt)

        if llm_raw is None and self.llm_client is not None:
            llm_raw = self._call_llm_client(prompt)

        if llm_raw is None:
            return None

        payload = self._extract_json_from_llm_output(llm_raw)
        return self._sanitize_llm_hint(payload)

    def _build_retry_hint_prompt(
        self,
        original_tool_call: ToolCall,
        task: PlanTask,
        state: GeneDataState,
        failed_result: ToolResult,
    ) -> str:
        """
        Build retry prompt.
        """
        parsed_query_dict = None
        if getattr(state, "parsed_query", None) is not None:
            try:
                parsed_query_dict = state.parsed_query.to_dict()
            except Exception:
                parsed_query_dict = str(state.parsed_query)

        failed_result_dict = self._tool_result_to_dict(failed_result)
        tool_call_dict = self._tool_call_to_dict(original_tool_call)
        task_dict = self._plan_task_to_dict(task)

        return f"""
You are a biomedical tool-repair assistant for a gene-data runtime.

A tool execution failed. Your job is to decide whether a retry with patched
endpoint or parameters is reasonable.

Return JSON only.

JSON schema:
{{
  "retryable": true,
  "suggested_endpoint_name": "gene_obscure_search",
  "resolved_endpoint_name": "gene_obscure_search",
  "fallback_endpoint_name": "gene_summary",
  "parameters_patch": {{"genename": "TP53"}},
  "reason": "search_alias may be unsupported; obscure search can help retrieve canonical gene",
  "confidence": 0.82
}}

Original task:
{json.dumps(task_dict, ensure_ascii=False, indent=2)}

Original tool call:
{json.dumps(tool_call_dict, ensure_ascii=False, indent=2)}

Failed result:
{json.dumps(failed_result_dict, ensure_ascii=False, indent=2)}

Parsed query:
{json.dumps(parsed_query_dict, ensure_ascii=False, indent=2)}

Rules:
- Retry only if there is a plausible endpoint or parameter correction.
- Keep parameters_patch minimal.
- Do not fabricate unsupported biology facts.
- Return JSON only.
""".strip()

    def _clone_tool_call_with_retry_hint(
        self,
        original_tool_call: ToolCall,
        retry_hint: Dict[str, Any],
    ) -> ToolCall:
        """
        Create a repaired ToolCall for retry while preserving original trail.
        """
        requested_endpoint_name = (
            retry_hint.get("suggested_endpoint_name")
            or original_tool_call.metadata.get("requested_endpoint_name")
            or original_tool_call.action
        )
        resolved_endpoint_name = (
            retry_hint.get("resolved_endpoint_name")
            or retry_hint.get("fallback_endpoint_name")
            or original_tool_call.metadata.get("resolved_endpoint_name")
            or original_tool_call.action
        )

        parameters = self._merge_parameters(
            original_tool_call.parameters or {},
            retry_hint.get("parameters_patch") or {},
        )

        return ToolCall(
            call_id=f"{original_tool_call.call_id}_retry1",
            tool_name=original_tool_call.tool_name,
            action=resolved_endpoint_name or requested_endpoint_name or original_tool_call.action,
            parameters=parameters,
            related_task_id=original_tool_call.related_task_id,
            request_id=original_tool_call.request_id,
            priority=original_tool_call.priority,
            status="pending",
            retry_count=(original_tool_call.retry_count or 0) + 1,
            max_retries=original_tool_call.max_retries,
            timeout_seconds=original_tool_call.timeout_seconds,
            confidence=original_tool_call.confidence,
            metadata={
                **(original_tool_call.metadata or {}),
                "requested_endpoint_name": requested_endpoint_name,
                "resolved_endpoint_name": resolved_endpoint_name,
                "retry_hint": retry_hint,
                "retry_parent_call_id": original_tool_call.call_id,
            },
        )

    # ------------------------------------------------------------------
    # Registry / config helpers
    # ------------------------------------------------------------------

    def _safe_get_canonical_task_name(self, name: Optional[str]) -> Optional[str]:
        """
        Best-effort canonical task resolution.
        """
        if not name:
            return None

        try:
            if has_task(name):
                return get_canonical_task_name(name)
        except Exception:
            pass
        return None

    def _safe_get_endpoint_name(self, name: Optional[str]) -> Optional[str]:
        """
        Best-effort endpoint resolution from registry.
        """
        if not name:
            return None

        try:
            if has_task(name):
                return get_endpoint_for_task(name)
        except Exception:
            pass
        return None

    def _get_gene_api_config(self) -> Dict[str, Any]:
        """
        Get gene_api config shape compatible with endpoint_map.
        """
        if not isinstance(self.config, dict):
            return {}

        if "gene_api" in self.config and isinstance(self.config["gene_api"], dict):
            return self.config["gene_api"]

        return self.config

    # ------------------------------------------------------------------
    # Result coercion
    # ------------------------------------------------------------------

    def _coerce_tool_result(self, tool_call: ToolCall, raw_response: Any) -> ToolResult:
        """
        Convert arbitrary execution response into ToolResult.
        """
        if isinstance(raw_response, ToolResult):
            return raw_response

        if isinstance(raw_response, dict):
            success = bool(raw_response.get("success", True))
            status = raw_response.get("status", "completed" if success else "failed")

            raw_payload = raw_response.get("raw_payload")
            if raw_payload is None and "response" in raw_response:
                raw_payload = raw_response["response"]
            if raw_payload is None:
                raw_payload = raw_response

            metadata = raw_response.get("metadata", {}) or {}

            if "endpoint" in raw_response and "resolved_endpoint_name" not in metadata:
                metadata["resolved_endpoint_name"] = raw_response.get("endpoint")

            metadata.setdefault(
                "requested_endpoint_name",
                tool_call.metadata.get("requested_endpoint_name"),
            )
            metadata.setdefault(
                "resolved_endpoint_name",
                tool_call.metadata.get("resolved_endpoint_name"),
            )
            metadata.setdefault(
                "canonical_task_name",
                tool_call.metadata.get("canonical_task_name"),
            )

            return ToolResult(
                call_id=raw_response.get("call_id", tool_call.call_id),
                tool_name=raw_response.get("tool_name", tool_call.tool_name),
                success=success,
                status=status,
                raw_payload=raw_payload,
                parsed_payload=raw_response.get("parsed_payload"),
                error_type=raw_response.get("error_type"),
                error_message=raw_response.get("error_message"),
                latency_ms=raw_response.get("latency_ms"),
                http_status=raw_response.get("http_status"),
                metadata=metadata,
            )

        return ToolResult(
            call_id=tool_call.call_id,
            tool_name=tool_call.tool_name,
            success=True,
            status="completed",
            raw_payload=raw_response,
            parsed_payload=None,
            error_type=None,
            error_message=None,
            latency_ms=None,
            http_status=None,
            metadata={
                "requested_endpoint_name": tool_call.metadata.get("requested_endpoint_name"),
                "resolved_endpoint_name": tool_call.metadata.get("resolved_endpoint_name"),
                "canonical_task_name": tool_call.metadata.get("canonical_task_name"),
            },
        )

    def _tool_result_to_raw_result(
        self,
        tool_call: ToolCall,
        task: PlanTask,
        tool_result: ToolResult,
    ) -> RawResult:
        """
        Convert ToolResult into RawResult.
        """
        requested_endpoint = (
            (tool_result.metadata or {}).get("requested_endpoint_name")
            or tool_call.metadata.get("requested_endpoint_name")
            or task.action
        )

        resolved_endpoint = (
            (tool_result.metadata or {}).get("resolved_endpoint_name")
            or tool_call.metadata.get("resolved_endpoint_name")
            or tool_call.action
            or requested_endpoint
        )

        canonical_task_name = (
            (tool_result.metadata or {}).get("canonical_task_name")
            or tool_call.metadata.get("canonical_task_name")
            or self._safe_get_canonical_task_name(task.task_name or task.tool_name or task.action)
        )

        source = ResultSource(
            tool_name=tool_call.tool_name,
            endpoint_name=resolved_endpoint,
            executor_name=self._infer_executor_name(),
            service_name="gene_data_tools",
            source_type="api" if tool_result.success else "error",
            request_url=None,
            http_method=None,
            metadata={
                "related_task_id": task.task_id,
                "canonical_task_name": canonical_task_name,
                "requested_endpoint_name": requested_endpoint,
                "resolved_endpoint_name": resolved_endpoint,
            },
        )

        records = self._extract_records_from_payload(tool_result.raw_payload)

        raw_result = RawResult(
            result_id=f"result_{tool_call.call_id}",
            call_id=tool_call.call_id,
            task_id=task.task_id,
            request_id=tool_call.request_id,
            result_type=task.task_name or canonical_task_name or tool_call.tool_name,
            status=tool_result.status,
            success=tool_result.success,
            source=source,
            raw_payload=tool_result.raw_payload,
            records=records,
            total_count=len(records),
            latency_ms=tool_result.latency_ms,
            http_status=tool_result.http_status,
            error_type=tool_result.error_type,
            error_message=tool_result.error_message,
            debug_info={
                "task_parameters": task.parameters,
                "tool_parameters": tool_call.parameters,
                "task_metadata": task.metadata or {},
                "tool_call_metadata": tool_call.metadata or {},
            },
            metadata={
                "task_name": task.task_name,
                "tool_name": tool_call.tool_name,
                "canonical_task_name": canonical_task_name,
                "action": task.action,
                "requested_endpoint_name": requested_endpoint,
                "resolved_endpoint_name": resolved_endpoint,
            },
        )
        return raw_result

    def _extract_records_from_payload(self, payload: Any) -> List[RawRecord]:
        """
        Convert payload into a list of RawRecord.

        简单规则：
        - list[dict] -> multiple records
        - dict with 'items' or 'results' list -> multiple records
        - dict with 'response' list -> multiple records
        - dict -> one record
        - other -> one generic record
        """
        records: List[RawRecord] = []

        if payload is None:
            return records

        if isinstance(payload, dict):
            if isinstance(payload.get("items"), list):
                for idx, item in enumerate(payload["items"], start=1):
                    records.append(
                        RawRecord(
                            record_id=f"rec_{idx:03d}",
                            category="item",
                            payload=item if isinstance(item, dict) else {"value": item},
                            score=item.get("score") if isinstance(item, dict) else None,
                            rank=idx,
                            metadata={},
                        )
                    )
                return records

            if isinstance(payload.get("results"), list):
                for idx, item in enumerate(payload["results"], start=1):
                    records.append(
                        RawRecord(
                            record_id=f"rec_{idx:03d}",
                            category="result",
                            payload=item if isinstance(item, dict) else {"value": item},
                            score=item.get("score") if isinstance(item, dict) else None,
                            rank=idx,
                            metadata={},
                        )
                    )
                return records

            if isinstance(payload.get("response"), list):
                for idx, item in enumerate(payload["response"], start=1):
                    records.append(
                        RawRecord(
                            record_id=f"rec_{idx:03d}",
                            category="response_item",
                            payload=item if isinstance(item, dict) else {"value": item},
                            score=item.get("score") if isinstance(item, dict) else None,
                            rank=idx,
                            metadata={},
                        )
                    )
                return records

            records.append(
                RawRecord(
                    record_id="rec_001",
                    category="payload",
                    payload=payload,
                    score=payload.get("score") if isinstance(payload, dict) else None,
                    rank=1,
                    metadata={},
                )
            )
            return records

        if isinstance(payload, list):
            for idx, item in enumerate(payload, start=1):
                records.append(
                    RawRecord(
                        record_id=f"rec_{idx:03d}",
                        category="list_item",
                        payload=item if isinstance(item, dict) else {"value": item},
                        score=item.get("score") if isinstance(item, dict) else None,
                        rank=idx,
                        metadata={},
                    )
                )
            return records

        records.append(
            RawRecord(
                record_id="rec_001",
                category="value",
                payload={"value": payload},
                score=None,
                rank=1,
                metadata={},
            )
        )
        return records

    def _infer_executor_name(self) -> Optional[str]:
        """
        Infer executor name for provenance.
        """
        if self.executor is not None:
            return self.executor.__class__.__name__
        if self.registry is not None:
            return self.registry.__class__.__name__
        return None

    def _append_raw_result_to_state(self, state: GeneDataState, raw_result: RawResult) -> None:
        """
        Append raw result to state with compatibility fallback.
        """
        if hasattr(state, "add_raw_result") and callable(state.add_raw_result):
            state.add_raw_result(raw_result)
        else:
            state.raw_results.append(raw_result)

    # ------------------------------------------------------------------
    # Helper utilities
    # ------------------------------------------------------------------

    def _merge_parameters(self, base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Shallow merge parameters with patch override.
        """
        merged = dict(base or {})
        for key, value in (patch or {}).items():
            if value is not None:
                merged[key] = value
        return merged

    def _safe_float(self, value: Any, fallback: float = 0.0) -> float:
        """
        Safe float conversion.
        """
        try:
            return float(value)
        except Exception:
            return float(fallback)

    def _plan_task_to_dict(self, task: PlanTask) -> Dict[str, Any]:
        """
        Best-effort PlanTask serialization.
        """
        if hasattr(task, "to_dict") and callable(task.to_dict):
            try:
                return task.to_dict()
            except Exception:
                pass

        return {
            "task_id": getattr(task, "task_id", None),
            "task_name": getattr(task, "task_name", None),
            "tool_name": getattr(task, "tool_name", None),
            "action": getattr(task, "action", None),
            "parameters": getattr(task, "parameters", None),
            "priority": getattr(task, "priority", None),
            "metadata": getattr(task, "metadata", None),
            "retryable": getattr(task, "retryable", None),
            "confidence": getattr(task, "confidence", None),
        }

    def _tool_call_to_dict(self, tool_call: ToolCall) -> Dict[str, Any]:
        """
        Best-effort ToolCall serialization.
        """
        if hasattr(tool_call, "to_dict") and callable(tool_call.to_dict):
            try:
                return tool_call.to_dict()
            except Exception:
                pass

        return {
            "call_id": getattr(tool_call, "call_id", None),
            "tool_name": getattr(tool_call, "tool_name", None),
            "action": getattr(tool_call, "action", None),
            "parameters": getattr(tool_call, "parameters", None),
            "related_task_id": getattr(tool_call, "related_task_id", None),
            "request_id": getattr(tool_call, "request_id", None),
            "priority": getattr(tool_call, "priority", None),
            "status": getattr(tool_call, "status", None),
            "retry_count": getattr(tool_call, "retry_count", None),
            "max_retries": getattr(tool_call, "max_retries", None),
            "timeout_seconds": getattr(tool_call, "timeout_seconds", None),
            "confidence": getattr(tool_call, "confidence", None),
            "metadata": getattr(tool_call, "metadata", None),
        }

    def _tool_result_to_dict(self, tool_result: ToolResult) -> Dict[str, Any]:
        """
        Best-effort ToolResult serialization.
        """
        if hasattr(tool_result, "to_dict") and callable(tool_result.to_dict):
            try:
                return tool_result.to_dict()
            except Exception:
                pass

        return {
            "call_id": getattr(tool_result, "call_id", None),
            "tool_name": getattr(tool_result, "tool_name", None),
            "success": getattr(tool_result, "success", None),
            "status": getattr(tool_result, "status", None),
            "error_type": getattr(tool_result, "error_type", None),
            "error_message": getattr(tool_result, "error_message", None),
            "latency_ms": getattr(tool_result, "latency_ms", None),
            "http_status": getattr(tool_result, "http_status", None),
            "metadata": getattr(tool_result, "metadata", None),
        }


# ----------------------------------------------------------------------
# Local test
# ----------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("ExecuteToolsNode Test")
    print("=" * 60)

    from AGT.branches.gene_data.schemas.request_schema import GeneDataRequest
    from AGT.branches.gene_data.schemas.state_schema import GeneDataState
    from AGT.branches.gene_data.schemas.plan_schema import ExecutionPlan, PlanTask

    class DemoExecutor:
        """
        Minimal demo executor for local testing.
        """

        def execute(self, endpoint_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
            if endpoint_name in ("gene_alias_search",):
                return {
                    "success": True,
                    "status": "completed",
                    "response": {
                        "items": [
                            {"alias": "P53", "score": 0.98},
                            {"alias": "BCC7", "score": 0.95},
                        ]
                    },
                    "http_status": 200,
                    "metadata": {
                        "demo": True,
                        "resolved_endpoint_name": "gene_alias_search",
                    },
                }

            if endpoint_name in ("gene_associated_diseases",):
                return {
                    "success": True,
                    "status": "completed",
                    "response": {
                        "results": [
                            {
                                "disease": "breast cancer",
                                "association_score": 0.91,
                                "score": 0.91,
                            }
                        ]
                    },
                    "http_status": 200,
                    "metadata": {
                        "demo": True,
                        "resolved_endpoint_name": "gene_associated_diseases",
                    },
                }

            if endpoint_name in ("gene_literature",):
                return {
                    "success": True,
                    "status": "completed",
                    "response": {
                        "results": [
                            {
                                "title": "TP53 and breast cancer",
                                "year": 2024,
                                "score": 0.97,
                            }
                        ]
                    },
                    "http_status": 200,
                    "metadata": {
                        "demo": True,
                        "resolved_endpoint_name": "gene_literature",
                    },
                }

            if endpoint_name in ("gene_obscure_search",):
                return {
                    "success": True,
                    "status": "completed",
                    "response": {
                        "results": [
                            {
                                "name": "TP53",
                                "symbol": "TP53",
                                "score": 0.88,
                            }
                        ]
                    },
                    "http_status": 200,
                    "metadata": {
                        "demo": True,
                        "resolved_endpoint_name": "gene_obscure_search",
                    },
                }

            return {
                "success": False,
                "status": "failed",
                "error_type": "UnknownTool",
                "error_message": f"Unsupported demo endpoint: {endpoint_name}",
                "http_status": 400,
                "metadata": {
                    "resolved_endpoint_name": endpoint_name,
                },
            }

    class FakePromptRunner:
        """
        Fake LLM prompt runner for local testing.
        """

        def run(self, prompt: str) -> str:
            prompt_lower = prompt.lower()

            if "failed result" in prompt_lower:
                return json.dumps(
                    {
                        "retryable": True,
                        "suggested_endpoint_name": "gene_obscure_search",
                        "resolved_endpoint_name": "gene_obscure_search",
                        "parameters_patch": {"genename": "TP53"},
                        "fallback_endpoint_name": "gene_summary",
                        "reason": "fallback to obscure search after endpoint failure",
                        "confidence": 0.82,
                    },
                    ensure_ascii=False,
                )

            if "alias" in prompt_lower:
                return json.dumps(
                    {
                        "suggested_endpoint_name": "gene_alias_search",
                        "resolved_endpoint_name": "gene_alias_search",
                        "parameters_patch": {"genename": "TP53"},
                        "retryable": True,
                        "fallback_endpoint_name": "gene_obscure_search",
                        "reason": "alias intent should map to alias endpoint",
                        "confidence": 0.95,
                    },
                    ensure_ascii=False,
                )

            if "disease" in prompt_lower:
                return json.dumps(
                    {
                        "suggested_endpoint_name": "gene_associated_diseases",
                        "resolved_endpoint_name": "gene_associated_diseases",
                        "parameters_patch": {"genename": "TP53"},
                        "retryable": True,
                        "fallback_endpoint_name": "gene_obscure_search",
                        "reason": "disease association intent",
                        "confidence": 0.93,
                    },
                    ensure_ascii=False,
                )

            if "evidence" in prompt_lower or "literature" in prompt_lower:
                return json.dumps(
                    {
                        "suggested_endpoint_name": "gene_literature",
                        "resolved_endpoint_name": "gene_literature",
                        "parameters_patch": {"genename": "TP53"},
                        "retryable": True,
                        "fallback_endpoint_name": "gene_summary",
                        "reason": "literature intent",
                        "confidence": 0.91,
                    },
                    ensure_ascii=False,
                )

            return json.dumps(
                {
                    "retryable": False,
                    "reason": "no change needed",
                    "confidence": 0.60,
                },
                ensure_ascii=False,
            )

    request = GeneDataRequest(
        query="查 TP53 的别名和相关疾病",
        user_id="demo_user",
        source="local_test",
    )

    plan = ExecutionPlan(
        tasks=[
            PlanTask(
                task_id="task_001",
                task_name="gene.alias",
                tool_name="gene_alias_search_tool",
                action="search_alias",
                parameters={"gene_symbol": "TP53"},
                priority=10,
                metadata={
                    "required_slots": ["gene_symbol"],
                    "missing_slots": [],
                    "is_ready": True,
                },
            ),
            PlanTask(
                task_id="task_002",
                task_name="gene.disease",
                tool_name="gene_disease_association_tool",
                action="search_association",
                parameters={"gene_symbol": "TP53", "focus": "乳腺癌"},
                priority=20,
                metadata={
                    "required_slots": ["gene_symbol"],
                    "missing_slots": [],
                    "is_ready": True,
                },
            ),
            PlanTask(
                task_id="task_003",
                task_name="gene.evidence",
                tool_name="gene_evidence_search_tool",
                action="search_evidence",
                parameters={"gene_symbol": "TP53", "focus": "乳腺癌", "limit": 10},
                priority=30,
                metadata={
                    "required_slots": ["gene_symbol"],
                    "missing_slots": [],
                    "is_ready": True,
                },
            ),
            PlanTask(
                task_id="task_004",
                task_name="gene.search",
                tool_name="gene_search_tool",
                action="search_gene",
                parameters={},
                priority=40,
                metadata={
                    "required_slots": ["query"],
                    "missing_slots": ["query"],
                    "is_ready": False,
                },
            ),
        ],
        dependencies=[],
        execution_mode="sequential",
        status="ready",
        is_valid=True,
        confidence=0.95,
    )

    state = GeneDataState(
        request=request,
        branch_name="gene_data",
        status="slots_filled",
        plan=plan,
        raw_results=[],
        errors=[],
        meta={},
    )

    node = ExecuteToolsNode(
        config={
            "execution_mode": "hybrid",
            "enable_llm_retry": True,
            "enable_llm_task_hint": True,
            "gene_api": {
                "endpoint_aliases": {
                    "search_alias": "gene_alias_search",
                    "search_association": "gene_associated_diseases",
                    "search_evidence": "gene_literature",
                    "search_gene": "gene_obscure_search",
                },
                "endpoints": {
                    "gene_alias_search": {"path": "/gene/ncbisymbols/test", "method": "POST"},
                    "gene_associated_diseases": {
                        "path": "/demo/associated_conditions/panel",
                        "method": "POST",
                    },
                    "gene_literature": {
                        "path": "/gene/pubmed/message",
                        "method": "POST",
                    },
                    "gene_obscure_search": {
                        "path": "/test/gene/obscure/search",
                        "method": "POST",
                    },
                },
            }
        },
        executor=DemoExecutor(),
        prompt_runner=FakePromptRunner(),
    )

    new_state = node.run(state)

    print("\nState Status:")
    print(new_state.status)

    print("\nRaw Results Count:")
    print(len(new_state.raw_results))

    print("\nRaw Result Bundle:")
    print(new_state.raw_result_bundle.to_dict() if new_state.raw_result_bundle else None)

    print("\nExecute Node Meta:")
    print(new_state.meta.get("execute_tools_node"))

    print("\nLLM Trace:")
    print(new_state.meta.get("execute_tools_node_llm_trace"))

    print("\nState Meta Tool Batch:")
    print(new_state.meta.get("tool_batch"))