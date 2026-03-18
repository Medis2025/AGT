#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT/runtimes/base_runtime.py

Base runtime for AGT branch runtimes.

职责：
1. 提供所有 branch runtime 的统一基类
2. 提供 pipeline 顺序执行能力
3. 提供 node 执行适配能力
4. 提供 trace / error / fallback output
5. 提供 hook 扩展点

设计原则：
- BaseRuntime 不绑定具体业务
- 只负责 orchestration
- 具体 branch runtime 负责：
    * 初始化 state
    * 注册 nodes
    * 定义 pipeline
    * 提取 output
"""

from __future__ import annotations

import json
import traceback
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Dict, List, Optional


class BaseRuntime:
    """
    Base runtime for all AGT branch runtimes.
    """

    runtime_name: str = "base"

    def __init__(self) -> None:
        """
        初始化 runtime 基础属性。
        """
        self.nodes: Dict[str, Any] = {}
        self.pipeline: List[str] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, request: Any) -> Any:
        """
        Runtime main entry.

        标准流程：
            request
                -> _init_state
                -> before_run
                -> _run_pipeline
                -> after_run
                -> _extract_output
        """
        state = self._init_state(request)

        try:
            self.before_run(state)
            state = self._run_pipeline(state)
            self.after_run(state)
            return self._extract_output(state)

        except Exception as exc:
            state = self._handle_runtime_error(state, exc)
            return self._fallback_output(state, exc)

    def invoke(self, request: Any) -> Any:
        """
        Alias of run().
        """
        return self.run(request)

    # ------------------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------------------

    def _run_pipeline(self, state: Any) -> Any:
        """
        Run registered pipeline in sequence.
        """
        if not self.pipeline:
            raise RuntimeError("Runtime pipeline is empty.")

        for step in self.pipeline:
            node = self.nodes.get(step)
            if node is None:
                raise RuntimeError(f"Node '{step}' is not registered in runtime.")

            self.before_node(step, state)
            state = self._execute_node(node=node, state=state, step_name=step)
            self.after_node(step, state)

        return state

    def _execute_node(self, node: Any, state: Any, step_name: str) -> Any:
        """
        Execute one node.

        Supported forms:
        - node(state)
        - node.run(state)
        - node.invoke(state)
        """
        try:
            if callable(node):
                return node(state)

            if hasattr(node, "run") and callable(node.run):
                return node.run(state)

            if hasattr(node, "invoke") and callable(node.invoke):
                return node.invoke(state)

            raise RuntimeError(f"Node '{step_name}' is not executable.")

        except Exception as exc:
            raise RuntimeError(f"Node '{step_name}' execution failed: {exc}") from exc

    # ------------------------------------------------------------------
    # To be implemented by subclass
    # ------------------------------------------------------------------

    def _init_state(self, request: Any) -> Any:
        """
        Initialize runtime state from request.
        Must be implemented by subclass.
        """
        raise NotImplementedError("Subclasses must implement _init_state().")

    def _extract_output(self, state: Any) -> Any:
        """
        Extract final output from state.
        Must be implemented by subclass.
        """
        raise NotImplementedError("Subclasses must implement _extract_output().")

    # ------------------------------------------------------------------
    # Error handling
    # ------------------------------------------------------------------

    def _handle_runtime_error(self, state: Any, error: Exception) -> Any:
        """
        Attach runtime error into state if state supports it.
        """
        if hasattr(state, "status"):
            try:
                state.status = "failed"
            except Exception:
                pass

        if hasattr(state, "errors"):
            try:
                if state.errors is None:
                    state.errors = []
                state.errors.append(
                    {
                        "type": error.__class__.__name__,
                        "message": str(error),
                        "traceback": traceback.format_exc(),
                    }
                )
            except Exception:
                pass

        if hasattr(state, "trace"):
            try:
                if state.trace is None:
                    state.trace = []
                state.trace.append(
                    {
                        "step": "runtime",
                        "status": "failed",
                        "error": str(error),
                    }
                )
            except Exception:
                pass

        return state

    def _fallback_output(self, state: Any, error: Exception) -> Dict[str, Any]:
        """
        Fallback output when runtime fails.
        """
        return {
            "status": "failed",
            "runtime": self.runtime_name,
            "error": {
                "type": error.__class__.__name__,
                "message": str(error),
            },
            "traceback": traceback.format_exc(),
            "trace": getattr(state, "trace", []),
            "errors": getattr(state, "errors", []),
        }

    # ------------------------------------------------------------------
    # Hooks
    # ------------------------------------------------------------------

    def before_run(self, state: Any) -> None:
        """
        Hook before pipeline starts.
        """
        if hasattr(state, "status"):
            try:
                state.status = "running"
            except Exception:
                pass

    def after_run(self, state: Any) -> None:
        """
        Hook after pipeline finishes.
        """
        if hasattr(state, "status"):
            try:
                if getattr(state, "status", None) != "failed":
                    state.status = "completed"
            except Exception:
                pass

    def before_node(self, step: str, state: Any) -> None:
        """
        Hook before each node execution.
        """
        if hasattr(state, "trace"):
            try:
                if state.trace is None:
                    state.trace = []
                state.trace.append(
                    {
                        "step": step,
                        "status": "started",
                    }
                )
            except Exception:
                pass

    def after_node(self, step: str, state: Any) -> None:
        """
        Hook after each node execution.
        """
        if hasattr(state, "trace"):
            try:
                if state.trace is None:
                    state.trace = []
                state.trace.append(
                    {
                        "step": step,
                        "status": "finished",
                    }
                )
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Utils
    # ------------------------------------------------------------------

    @staticmethod
    def to_dict(obj: Any) -> Any:
        """
        Convert common schema/dataclass object to dict-friendly form.
        """
        if obj is None:
            return None

        if isinstance(obj, dict):
            return obj

        if is_dataclass(obj):
            return asdict(obj)

        if hasattr(obj, "model_dump") and callable(obj.model_dump):
            return obj.model_dump()

        if hasattr(obj, "dict") and callable(obj.dict):
            return obj.dict()

        return obj


# ----------------------------------------------------------------------
# Local smoke test
# ----------------------------------------------------------------------

@dataclass
class _DemoState:
    """
    Minimal demo state for local testing.
    """
    request: Any
    status: str = "initialized"
    value: int = 0
    output: Optional[Dict[str, Any]] = None
    errors: List[Dict[str, Any]] = field(default_factory=list)
    trace: List[Dict[str, Any]] = field(default_factory=list)


class _AddOneNode:
    """
    Demo node: value += 1
    """

    def run(self, state: _DemoState) -> _DemoState:
        state.value += 1
        return state


class _MultiplyByTwoNode:
    """
    Demo node: value *= 2
    """

    def __call__(self, state: _DemoState) -> _DemoState:
        state.value *= 2
        return state


class _DemoRuntime(BaseRuntime):
    """
    Demo runtime for smoke test.
    """

    runtime_name = "demo_runtime"

    def __init__(self) -> None:
        super().__init__()
        self.nodes = {
            "add_one": _AddOneNode(),
            "multiply_by_two": _MultiplyByTwoNode(),
        }
        self.pipeline = [
            "add_one",
            "multiply_by_two",
        ]

    def _init_state(self, request: Any) -> _DemoState:
        init_value = 0
        if isinstance(request, dict):
            init_value = int(request.get("value", 0))
        return _DemoState(request=request, value=init_value)

    def _extract_output(self, state: _DemoState) -> Dict[str, Any]:
        state.output = {
            "status": state.status,
            "value": state.value,
            "trace": state.trace,
            "errors": state.errors,
        }
        return state.output


if __name__ == "__main__":
    print("=" * 80)
    print("BaseRuntime local smoke test")
    print("=" * 80)

    runtime = _DemoRuntime()
    demo_request = {"value": 3}

    result = runtime.run(demo_request)

    print(json.dumps(BaseRuntime.to_dict(result), ensure_ascii=False, indent=2))