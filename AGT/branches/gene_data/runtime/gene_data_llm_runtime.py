#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.runtime.gene_data_llm_runtime

GeneDataLLMRuntime
==================

职责
----
1. 作为 gene_data branch 的 LLM-enhanced 总控入口
2. 支持自然语言输入 / dict / GeneDataRequest
3. 初始化 branch 级依赖
4. 顺序编排各 node 执行
5. 统一处理 state / trace / error output
6. 对外暴露:
   - run()
   - invoke()
   - run_nl()
   - run_with_state()
   - stream()
   - stream_nl()
7. 输出适合作为上层 router / app / renderer 使用的结构化结果

标准 pipeline
-------------
receive_request
    -> parse_query
    -> build_plan
    -> fill_slots
    -> execute_tools
    -> normalize_results
    -> build_evidence_index      (optional / enabled by pipeline_order)
    -> assemble_output
    -> validate_citation         (optional / enabled by pipeline_order)

说明
----
- 统一使用 ParseQueryNode
- parse_mode 仅允许:
    - rule
    - llm
    - hybrid
- 本版本支持 strict_llm_parse:
    - True  时：parse_query 阶段禁止 fallback，LLM 失败直接报错
    - False 时：交由 ParseQueryNode 自身决定是否 fallback
- runtime 自身不做“静默降级”；节点失败会直接进入 failed 状态
- assemble_output_node 已成为最终 answer / response_text / final_response 的主出口
- runtime / service 层不应再重复二次拼装 answer，避免输出不同步
- 已对齐 revised state_schema / normalized_results / evidence_index / citations / output trail
- 支持 streaming 输出：
    - step_started / step_finished
    - 节点若实现 stream()/invoke_stream()，则可透传 node-level 事件
    - final / error 事件
"""

from __future__ import annotations

import inspect
import json
import time
import traceback
from dataclasses import asdict, fields, is_dataclass
from typing import Any, Dict, Generator, Iterable, List, Optional, Union

# ----------------------------------------------------------------------
# Shared / Base Runtime Imports
# ----------------------------------------------------------------------
from AGT.shared.config_loader import ConfigLoader
from AGT.shared.errors.exceptions import AGTError
from AGT.shared.logging.logger import get_logger
from AGT.runtimes.base_runtime import BaseRuntime

# ----------------------------------------------------------------------
# Shared LLM Imports
# ----------------------------------------------------------------------
from AGT.shared.llm.client import LLMClient
from AGT.shared.llm.prompt_runner import PromptRunner

# ----------------------------------------------------------------------
# Gene Data Schemas
# ----------------------------------------------------------------------
from AGT.branches.gene_data.schemas.request_schema import GeneDataRequest
from AGT.branches.gene_data.schemas.state_schema import GeneDataState
from AGT.branches.gene_data.schemas.output_schema import GeneDataOutput
from AGT.branches.gene_data.schemas.parsed_query_schema import ParsedQuery

# ----------------------------------------------------------------------
# Gene Data Nodes
# ----------------------------------------------------------------------
from AGT.branches.gene_data.nodes.receive_request_node import ReceiveRequestNode
from AGT.branches.gene_data.nodes.parse_query_node import ParseQueryNode
from AGT.branches.gene_data.nodes.build_plan_node import BuildPlanNode
from AGT.branches.gene_data.nodes.fill_slots_node import FillSlotsNode
from AGT.branches.gene_data.nodes.execute_tools_node import ExecuteToolsNode
from AGT.branches.gene_data.nodes.normalize_results_node import NormalizeResultsNode
from AGT.branches.gene_data.nodes.assemble_output_node import AssembleOutputNode
from AGT.branches.gene_data.nodes.build_evidence_index_node import BuildEvidenceIndexNode
from AGT.branches.gene_data.nodes.validate_citation_node import ValidateCitationNode

# ----------------------------------------------------------------------
# Gene Data Tools
# ----------------------------------------------------------------------
from AGT.branches.gene_data.tools import GeneAPIClient


logger = get_logger(__name__)


class GeneDataLLMRuntime(BaseRuntime):
    """
    LLM-enhanced gene_data branch runtime.
    """

    branch_name = "gene_data"

    DEFAULT_PIPELINE_ORDER = [
        "receive_request",
        "parse_query",
        "build_plan",
        "fill_slots",
        "execute_tools",
        "normalize_results",
        "build_evidence_index",
        "assemble_output",
        "validate_citation",
    ]

    DEFAULT_PARSE_MODE = "hybrid"

    def __init__(
        self,
        config_loader: Optional[ConfigLoader] = None,
        config: Optional[Dict[str, Any]] = None,
        llm_client: Optional[Any] = None,
        prompt_runner: Optional[Any] = None,
        api_client: Optional[Any] = None,
    ) -> None:
        super().__init__()

        self.config_loader = config_loader
        self.config = config if config is not None else self._load_branch_config(config_loader)
        self.runtime_config = self._extract_runtime_config(self.config)

        self.llm_client = llm_client
        self.prompt_runner = prompt_runner
        self.api_client = api_client or self._build_api_client()

        self.debug = bool(self.runtime_config.get("debug", False))
        self.return_renderable_output_by_default = bool(
            self.runtime_config.get("return_renderable_output_by_default", True)
        )

        self.parse_mode = self._extract_parse_mode(self.config, self.runtime_config)
        self.strict_llm_parse = self._extract_strict_llm_parse(self.config, self.runtime_config)

        self.pipeline_order = self._normalize_pipeline_order(
            self.runtime_config.get("pipeline_order", self.DEFAULT_PIPELINE_ORDER)
        )

        self._validate_dependencies()
        self.nodes = self._build_nodes()

        logger.info(
            (
                "GeneDataLLMRuntime initialized. branch=%s, nodes=%s, api_client=%s, "
                "llm=%s, prompt_runner=%s, parse_mode=%s, strict_llm_parse=%s"
            ),
            self.branch_name,
            list(self.nodes.keys()),
            self.api_client.__class__.__name__ if self.api_client else None,
            self.llm_client.__class__.__name__ if self.llm_client else None,
            self.prompt_runner.__class__.__name__ if self.prompt_runner else None,
            self.parse_mode,
            self.strict_llm_parse,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        request: Union[str, GeneDataRequest, Dict[str, Any]],
        return_state: bool = False,
        return_trace: bool = False,
        renderable_output: Optional[bool] = None,
    ) -> Union[GeneDataOutput, Dict[str, Any], GeneDataState]:
        state = self._init_state(request)
        started_at = time.perf_counter()

        if renderable_output is None:
            renderable_output = self.return_renderable_output_by_default

        try:
            state = self._run_pipeline(state)
            total_latency_ms = (time.perf_counter() - started_at) * 1000.0
            self._attach_runtime_meta(state, total_latency_ms=total_latency_ms, success=True)

            if return_state:
                return state

            output = self._extract_output(state)

            if renderable_output:
                return self._wrap_renderable_output(
                    state=state,
                    output=output,
                    include_trace=return_trace,
                    success=True,
                )

            output_dict = self._to_printable(output)
            if return_trace and isinstance(output_dict, dict):
                output_dict = dict(output_dict)
                output_dict["trace"] = self._safe_state_get(state, "trace", [])
                output_dict["runtime_meta"] = (
                    self._safe_state_get(state, "meta", {}) or {}
                ).get("runtime", {})
            return output_dict

        except AGTError as exc:
            logger.exception("GeneDataLLMRuntime AGTError: %s", exc)
            state = self._mark_failed_state(state, exc)
            total_latency_ms = (time.perf_counter() - started_at) * 1000.0
            self._attach_runtime_meta(state, total_latency_ms=total_latency_ms, success=False)

            if return_state:
                return state

            failed = self._failure_output(state, exc)
            if renderable_output:
                return self._wrap_renderable_output(
                    state=state,
                    output=failed,
                    include_trace=return_trace,
                    success=False,
                )
            return failed

        except Exception as exc:
            logger.exception("GeneDataLLMRuntime unexpected error: %s", exc)
            state = self._mark_failed_state(state, exc)
            total_latency_ms = (time.perf_counter() - started_at) * 1000.0
            self._attach_runtime_meta(state, total_latency_ms=total_latency_ms, success=False)

            if return_state:
                return state

            failed = self._failure_output(state, exc)
            if renderable_output:
                return self._wrap_renderable_output(
                    state=state,
                    output=failed,
                    include_trace=return_trace,
                    success=False,
                )
            return failed

    def invoke(
        self,
        request: Union[str, GeneDataRequest, Dict[str, Any]],
        return_state: bool = False,
        return_trace: bool = False,
        renderable_output: Optional[bool] = None,
    ) -> Union[GeneDataOutput, Dict[str, Any], GeneDataState]:
        return self.run(
            request=request,
            return_state=return_state,
            return_trace=return_trace,
            renderable_output=renderable_output,
        )

    def run_nl(
        self,
        query: str,
        user_id: str = "runtime_user",
        source: str = "natural_language_runtime",
        metadata: Optional[Dict[str, Any]] = None,
        return_state: bool = False,
        return_trace: bool = False,
        renderable_output: Optional[bool] = None,
    ) -> Union[GeneDataOutput, Dict[str, Any], GeneDataState]:
        md = dict(metadata or {})
        md.setdefault("input_type", "natural_language")

        request = {
            "query": query,
            "user_id": user_id,
            "source": source,
            "metadata": md,
        }
        return self.run(
            request=request,
            return_state=return_state,
            return_trace=return_trace,
            renderable_output=renderable_output,
        )

    def run_with_state(
        self,
        request: Union[str, GeneDataRequest, Dict[str, Any]],
    ) -> GeneDataState:
        result = self.run(request=request, return_state=True)
        if isinstance(result, GeneDataState):
            return result
        raise RuntimeError("run_with_state expected GeneDataState but got unexpected result type.")

    # ------------------------------------------------------------------
    # Streaming Public API
    # ------------------------------------------------------------------

    def stream(
        self,
        request: Union[str, GeneDataRequest, Dict[str, Any]],
        return_trace: bool = False,
        renderable_output: Optional[bool] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Stream runtime execution as structured events.

        Event examples
        --------------
        {"type": "start", ...}
        {"type": "step_started", "step": "parse_query", ...}
        {"type": "step_event", "step": "assemble_output", "event": {...}}
        {"type": "step_finished", "step": "parse_query", "snapshot": {...}}
        {"type": "final", "payload": {...}}
        {"type": "error", "error": {...}, "partial_payload": {...}}
        """
        state = self._init_state(request)
        started_at = time.perf_counter()

        if renderable_output is None:
            renderable_output = self.return_renderable_output_by_default

        request_obj = self._safe_state_get(state, "request")
        yield {
            "type": "start",
            "branch": self.branch_name,
            "request_id": self._extract_attr_or_key(request_obj, "request_id"),
            "query": self._extract_attr_or_key(request_obj, "query"),
            "parse_mode": self.parse_mode,
            "strict_llm_parse": self.strict_llm_parse,
            "pipeline_order": list(self.pipeline_order),
        }

        try:
            state = yield from self._stream_pipeline(state=state)

            total_latency_ms = (time.perf_counter() - started_at) * 1000.0
            self._attach_runtime_meta(state, total_latency_ms=total_latency_ms, success=True)

            output = self._extract_output(state)

            if renderable_output:
                final_payload = self._wrap_renderable_output(
                    state=state,
                    output=output,
                    include_trace=return_trace,
                    success=True,
                )
            else:
                final_payload = self._to_printable(output)
                if return_trace and isinstance(final_payload, dict):
                    final_payload = dict(final_payload)
                    final_payload["trace"] = self._safe_state_get(state, "trace", [])
                    final_payload["runtime_meta"] = (
                        self._safe_state_get(state, "meta", {}) or {}
                    ).get("runtime", {})

            yield {
                "type": "final",
                "branch": self.branch_name,
                "payload": self._to_printable(final_payload),
                "runtime_meta": self._to_printable(
                    (self._safe_state_get(state, "meta", {}) or {}).get("runtime", {})
                ),
            }

        except AGTError as exc:
            logger.exception("GeneDataLLMRuntime AGTError during streaming: %s", exc)
            state = self._mark_failed_state(state, exc)
            total_latency_ms = (time.perf_counter() - started_at) * 1000.0
            self._attach_runtime_meta(state, total_latency_ms=total_latency_ms, success=False)

            failed = self._failure_output(state, exc)
            error_payload = (
                self._wrap_renderable_output(
                    state=state,
                    output=failed,
                    include_trace=return_trace,
                    success=False,
                )
                if renderable_output
                else failed
            )

            yield {
                "type": "error",
                "branch": self.branch_name,
                "error": {
                    "type": exc.__class__.__name__,
                    "message": str(exc),
                },
                "partial_payload": self._to_printable(error_payload),
                "runtime_meta": self._to_printable(
                    (self._safe_state_get(state, "meta", {}) or {}).get("runtime", {})
                ),
            }

        except Exception as exc:
            logger.exception("GeneDataLLMRuntime unexpected streaming error: %s", exc)
            state = self._mark_failed_state(state, exc)
            total_latency_ms = (time.perf_counter() - started_at) * 1000.0
            self._attach_runtime_meta(state, total_latency_ms=total_latency_ms, success=False)

            failed = self._failure_output(state, exc)
            error_payload = (
                self._wrap_renderable_output(
                    state=state,
                    output=failed,
                    include_trace=return_trace,
                    success=False,
                )
                if renderable_output
                else failed
            )

            yield {
                "type": "error",
                "branch": self.branch_name,
                "error": {
                    "type": exc.__class__.__name__,
                    "message": str(exc),
                },
                "partial_payload": self._to_printable(error_payload),
                "runtime_meta": self._to_printable(
                    (self._safe_state_get(state, "meta", {}) or {}).get("runtime", {})
                ),
            }

    def invoke_stream(
        self,
        request: Union[str, GeneDataRequest, Dict[str, Any]],
        return_trace: bool = False,
        renderable_output: Optional[bool] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        return self.stream(
            request=request,
            return_trace=return_trace,
            renderable_output=renderable_output,
        )

    def stream_nl(
        self,
        query: str,
        user_id: str = "runtime_user",
        source: str = "natural_language_runtime",
        metadata: Optional[Dict[str, Any]] = None,
        return_trace: bool = False,
        renderable_output: Optional[bool] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        md = dict(metadata or {})
        md.setdefault("input_type", "natural_language")

        request = {
            "query": query,
            "user_id": user_id,
            "source": source,
            "metadata": md,
        }

        yield from self.stream(
            request=request,
            return_trace=return_trace,
            renderable_output=renderable_output,
        )

    # ------------------------------------------------------------------
    # Config / Client / Node Construction
    # ------------------------------------------------------------------

    def _extract_runtime_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(config, dict):
            return {}
        runtime_cfg = config.get("runtime", {})
        return runtime_cfg if isinstance(runtime_cfg, dict) else {}

    def _normalize_pipeline_order(self, value: Any) -> List[str]:
        """
        Normalize pipeline order and keep only unique non-empty step names.
        """
        if not isinstance(value, list):
            value = list(self.DEFAULT_PIPELINE_ORDER)

        seen = set()
        out: List[str] = []

        for item in value:
            if not item:
                continue
            name = str(item).strip()
            if not name:
                continue
            if name in seen:
                continue
            seen.add(name)
            out.append(name)

        if not out:
            out = list(self.DEFAULT_PIPELINE_ORDER)

        return out

    def _extract_parse_mode(
        self,
        config: Dict[str, Any],
        runtime_cfg: Dict[str, Any],
    ) -> str:
        """
        Parse mode resolution priority:
        1. runtime.parse_mode
        2. top-level parse_mode
        3. backward compatibility:
           - runtime.use_llm_parse_node=True -> hybrid
        4. default -> hybrid
        """
        parse_mode = None

        if isinstance(runtime_cfg, dict):
            parse_mode = runtime_cfg.get("parse_mode")

        if not parse_mode and isinstance(config, dict):
            parse_mode = config.get("parse_mode")

        if not parse_mode and isinstance(runtime_cfg, dict):
            if bool(runtime_cfg.get("use_llm_parse_node", False)):
                parse_mode = "hybrid"

        parse_mode = str(parse_mode or self.DEFAULT_PARSE_MODE).strip().lower()
        if parse_mode not in {"rule", "llm", "hybrid"}:
            parse_mode = self.DEFAULT_PARSE_MODE

        return parse_mode

    def _extract_strict_llm_parse(
        self,
        config: Dict[str, Any],
        runtime_cfg: Dict[str, Any],
    ) -> bool:
        """
        strict_llm_parse resolution priority:
        1. runtime.strict_llm_parse
        2. top-level strict_llm_parse
        3. backward compatibility:
           - runtime.strict_llm=True
        4. default:
           - True when parse_mode == "llm"
           - False otherwise
        """
        value: Optional[bool] = None

        if isinstance(runtime_cfg, dict) and "strict_llm_parse" in runtime_cfg:
            value = bool(runtime_cfg.get("strict_llm_parse"))

        if value is None and isinstance(config, dict) and "strict_llm_parse" in config:
            value = bool(config.get("strict_llm_parse"))

        if value is None and isinstance(runtime_cfg, dict) and "strict_llm" in runtime_cfg:
            value = bool(runtime_cfg.get("strict_llm"))

        if value is None:
            value = self.parse_mode == "llm"

        return bool(value)

    def _merge_dicts(self, left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(left or {})
        for key, value in (right or {}).items():
            if key in out and isinstance(out[key], dict) and isinstance(value, dict):
                out[key] = self._merge_dicts(out[key], value)
            else:
                out[key] = value
        return out

    def _build_node_config(self, node_name: str) -> Dict[str, Any]:
        """
        Build config passed into each node.

        Strategy
        --------
        1. preserve top-level config for backward compatibility
        2. merge runtime defaults (debug etc.)
        3. merge node-specific subtree if present:
           - config[node_name]
           - runtime[node_name]
        """
        cfg = dict(self.config) if isinstance(self.config, dict) else {}
        runtime_cfg = dict(cfg.get("runtime", {}) or {})
        cfg["runtime"] = runtime_cfg
        cfg.setdefault("debug", self.debug)
        runtime_cfg.setdefault("debug", self.debug)

        top_node_cfg = cfg.get(node_name, {})
        rt_node_cfg = runtime_cfg.get(node_name, {})

        if isinstance(top_node_cfg, dict):
            cfg = self._merge_dicts(cfg, top_node_cfg)
        if isinstance(rt_node_cfg, dict):
            cfg = self._merge_dicts(cfg, rt_node_cfg)

        return cfg

    def _build_parse_node_config(self) -> Dict[str, Any]:
        cfg = self._build_node_config("parse_query")
        cfg["debug"] = self.debug
        cfg["parse_mode"] = self.parse_mode
        cfg["strict_llm"] = self.strict_llm_parse
        cfg["strict_llm_parse"] = self.strict_llm_parse
        return cfg

    def _build_assemble_node_config(self) -> Dict[str, Any]:
        cfg = self._build_node_config("assemble_output")
        cfg.setdefault("debug", self.debug)
        return cfg

    def _load_branch_config(self, config_loader: Optional[ConfigLoader]) -> Dict[str, Any]:
        if config_loader is None:
            raise RuntimeError("GeneDataLLMRuntime requires a valid ConfigLoader or explicit config.")

        expected_keys = ["defaults", "env", "runtime", "gene_api", "llm"]

        try:
            if hasattr(config_loader, "load_all") and callable(config_loader.load_all):
                loaded = config_loader.load_all()
                if not isinstance(loaded, dict):
                    raise RuntimeError(
                        f"ConfigLoader.load_all() must return dict, got {type(loaded).__name__}"
                    )
                config = {key: loaded.get(key, {}) for key in expected_keys}
                logger.info(
                    "GeneDataLLMRuntime configs loaded via load_all(): %s",
                    {k: type(v).__name__ for k, v in config.items()},
                )
                return config

            if hasattr(config_loader, "load_one") and callable(config_loader.load_one):
                filenames = {
                    "defaults": "defaults.yaml",
                    "env": "env.yaml",
                    "runtime": "runtime.yaml",
                    "gene_api": "gene_api.yaml",
                    "llm": "llm.yaml",
                }

                config: Dict[str, Any] = {}
                for key, filename in filenames.items():
                    loaded_one = config_loader.load_one(filename)
                    if not isinstance(loaded_one, dict):
                        raise RuntimeError(
                            f"ConfigLoader.load_one('{filename}') must return dict, "
                            f"got {type(loaded_one).__name__}"
                        )
                    if key in loaded_one and isinstance(loaded_one[key], dict):
                        config[key] = loaded_one[key]
                    else:
                        config[key] = loaded_one

                logger.info(
                    "GeneDataLLMRuntime configs loaded via load_one(): %s",
                    {k: type(v).__name__ for k, v in config.items()},
                )
                return config

            raise RuntimeError(
                "Unsupported ConfigLoader interface. Expected load_all() or load_one(filename)."
            )

        except Exception as exc:
            logger.exception("Failed to load gene_data configs: %s", exc)
            raise RuntimeError(f"Failed to load gene_data config: {exc}") from exc

    def _validate_dependencies(self) -> None:
        if self.parse_mode in {"llm", "hybrid"}:
            if self.llm_client is None and self.prompt_runner is None:
                raise RuntimeError(
                    f"parse_mode='{self.parse_mode}' requires llm_client or prompt_runner."
                )

        if self.strict_llm_parse and self.parse_mode != "llm":
            logger.warning(
                "strict_llm_parse=True while parse_mode=%s. Strict mode is mainly meaningful when parse_mode='llm'.",
                self.parse_mode,
            )

        if self.api_client is None:
            raise RuntimeError("GeneDataLLMRuntime requires a valid api_client.")

    def _build_api_client(self) -> Any:
        gene_api_cfg = self.config.get("gene_api", {}) if isinstance(self.config, dict) else {}
        if not gene_api_cfg:
            raise RuntimeError("No gene_api config found. Cannot build GeneAPIClient.")

        client = GeneAPIClient(gene_api_cfg)
        logger.info("GeneAPIClient built successfully: %s", client)
        return client

    def _build_nodes(self) -> Dict[str, Any]:
        parse_node = ParseQueryNode(
            config=self._build_parse_node_config(),
            llm_client=self.llm_client,
            prompt_runner=self.prompt_runner,
        )

        nodes = {
            "receive_request": ReceiveRequestNode(
                config=self._build_node_config("receive_request"),
            ),
            "parse_query": parse_node,
            "build_plan": BuildPlanNode(
                config=self._build_node_config("build_plan"),
            ),
            "fill_slots": FillSlotsNode(
                config=self._build_node_config("fill_slots"),
                llm_client=self.llm_client,
                prompt_runner=self.prompt_runner,
            ),
            "execute_tools": ExecuteToolsNode(
                config=self._build_node_config("execute_tools"),
                api_client=self.api_client,
                llm_client=self.llm_client,
                prompt_runner=self.prompt_runner,
            ),
            "normalize_results": NormalizeResultsNode(
                config=self._build_node_config("normalize_results"),
                llm_client=self.llm_client,
                prompt_runner=self.prompt_runner,
            ),
            "build_evidence_index": BuildEvidenceIndexNode(
                config=self._build_node_config("build_evidence_index"),
            ),
            "assemble_output": AssembleOutputNode(
                config=self._build_assemble_node_config(),
                llm_client=self.llm_client,
                prompt_runner=self.prompt_runner,
            ),
            "validate_citation": ValidateCitationNode(
                config=self._build_node_config("validate_citation"),
            ),
        }

        return nodes

    # ------------------------------------------------------------------
    # State Lifecycle
    # ------------------------------------------------------------------

    def _init_state(self, request: Union[str, GeneDataRequest, Dict[str, Any]]) -> GeneDataState:
        req_obj = self._coerce_request(request)

        state = GeneDataState(
            request=req_obj,
            branch_name=self.branch_name,
            status="initialized",
            parsed_query=None,
            semantic=None,
            slots=None,
            slot_status=[],
            plan=None,
            raw_results=[],
            normalized_results=[],
            raw_result_bundle=None,
            evidence=[],
            supporting_evidence=[],
            evidence_index=None,
            retrieved_evidence=[],
            citations=[],
            citation_map={},
            citation_lookup={},
            citation_validation=None,
            output=None,
            draft_answer=None,
            final_response=None,
            response_text=None,
            llm_artifacts={},
            errors=[],
            trace=[],
            meta={},
        )
        return state

    def _coerce_request(self, request: Union[str, GeneDataRequest, Dict[str, Any]]) -> GeneDataRequest:
        if isinstance(request, GeneDataRequest):
            return request

        if isinstance(request, str):
            query = request.strip()
            if not query:
                raise RuntimeError("Natural language query cannot be empty.")
            return GeneDataRequest(
                query=query,
                user_id="runtime_user",
                source="natural_language_runtime",
                metadata={"input_type": "str"},
            )

        if isinstance(request, dict):
            request_payload = dict(request)

            query = (
                request_payload.get("query")
                or request_payload.get("user_query")
                or request_payload.get("raw_query")
            )
            if not isinstance(query, str) or not query.strip():
                raise RuntimeError("Request dict must contain non-empty 'query'.")

            request_payload["query"] = query.strip()
            request_payload.setdefault("user_id", "runtime_user")
            request_payload.setdefault("source", "runtime_dict_input")
            request_payload.setdefault("metadata", {})

            if isinstance(request_payload.get("metadata"), dict):
                request_payload["metadata"].setdefault("input_type", "dict")

            try:
                return GeneDataRequest(**request_payload)
            except TypeError as exc:
                raise RuntimeError(f"Invalid request payload for GeneDataRequest: {exc}") from exc

        raise TypeError(f"Unsupported request type: {type(request).__name__}")

    def _run_pipeline(self, state: GeneDataState) -> GeneDataState:
        self._safe_state_set(state, "status", "running")
        self._ensure_trace_container(state)

        for step in self.pipeline_order:
            if step not in self.nodes:
                raise RuntimeError(f"Pipeline step '{step}' not found in nodes.")

            logger.info("Running node: %s", step)

            node_started = time.perf_counter()
            self._append_trace(state, step=step, status="started")

            node = self.nodes[step]
            state = self._execute_node(node=node, state=state, step_name=step)
            state = self._normalize_state_contracts(state)

            node_latency_ms = (time.perf_counter() - node_started) * 1000.0
            self._append_trace(
                state,
                step=step,
                status="finished",
                extra={
                    "latency_ms": round(node_latency_ms, 3),
                    "state_status": self._safe_state_get(state, "status"),
                },
            )

        self._safe_state_set(state, "status", "completed")
        return state

    def _stream_pipeline(self, state: GeneDataState) -> Generator[Dict[str, Any], None, GeneDataState]:
        self._safe_state_set(state, "status", "running")
        self._ensure_trace_container(state)

        for step in self.pipeline_order:
            if step not in self.nodes:
                raise RuntimeError(f"Pipeline step '{step}' not found in nodes.")

            logger.info("Streaming node: %s", step)
            node_started = time.perf_counter()
            self._append_trace(state, step=step, status="started")

            yield {
                "type": "step_started",
                "branch": self.branch_name,
                "step": step,
                "snapshot": self._build_step_snapshot(state=state, step=step),
            }

            node = self.nodes[step]
            state = yield from self._execute_node_stream(
                node=node,
                state=state,
                step_name=step,
            )
            state = self._normalize_state_contracts(state)

            node_latency_ms = (time.perf_counter() - node_started) * 1000.0
            self._append_trace(
                state,
                step=step,
                status="finished",
                extra={
                    "latency_ms": round(node_latency_ms, 3),
                    "state_status": self._safe_state_get(state, "status"),
                },
            )

            yield {
                "type": "step_finished",
                "branch": self.branch_name,
                "step": step,
                "latency_ms": round(node_latency_ms, 3),
                "snapshot": self._build_step_snapshot(state=state, step=step),
            }

        self._safe_state_set(state, "status", "completed")
        return state

    def _execute_node(self, node: Any, state: GeneDataState, step_name: str) -> GeneDataState:
        try:
            result: Any

            if hasattr(node, "run") and callable(node.run):
                result = node.run(state)
            elif hasattr(node, "invoke") and callable(node.invoke):
                result = node.invoke(state)
            elif callable(node):
                result = node(state)
            else:
                raise RuntimeError(f"Node '{step_name}' is not executable.")

            if not self._looks_like_state(result):
                raise RuntimeError(
                    f"Node '{step_name}' returned invalid state type: {type(result).__name__}"
                )

            return result

        except Exception as exc:
            logger.exception("Node '%s' execution failed: %s", step_name, exc)
            self._append_trace(
                state,
                step=step_name,
                status="failed",
                extra={"error": str(exc), "error_type": exc.__class__.__name__},
            )
            raise

    def _execute_node_stream(
        self,
        node: Any,
        state: GeneDataState,
        step_name: str,
    ) -> Generator[Dict[str, Any], None, GeneDataState]:
        """
        Stream-aware node execution.

        Supported node contracts
        ------------------------
        1. node.stream(state) -> generator of events
        2. node.invoke_stream(state) -> generator of events
        3. fallback to node.run(state) / node.invoke(state) / node(state)

        Streamed node event formats accepted
        ------------------------------------
        - dict with "state" key      -> updates runtime state
        - dict with "payload" key    -> forwarded as step_event
        - dict with arbitrary fields -> forwarded as step_event
        - GeneDataState              -> treated as updated state
        - final non-dict object      -> treated as updated state
        """
        try:
            stream_iter: Optional[Iterable[Any]] = None

            if hasattr(node, "stream") and callable(node.stream):
                stream_iter = node.stream(state)
            elif hasattr(node, "invoke_stream") and callable(node.invoke_stream):
                stream_iter = node.invoke_stream(state)

            if stream_iter is not None:
                last_state: Any = state

                for raw_event in stream_iter:
                    if raw_event is None:
                        continue

                    if self._looks_like_state(raw_event):
                        last_state = raw_event
                        continue

                    if isinstance(raw_event, dict):
                        if "state" in raw_event and self._looks_like_state(raw_event.get("state")):
                            last_state = raw_event["state"]

                        event_type = str(raw_event.get("type", "step_event"))
                        forwarded = dict(raw_event)
                        forwarded.setdefault("type", event_type)
                        forwarded.setdefault("step", step_name)
                        forwarded.setdefault("branch", self.branch_name)

                        if "state" in forwarded:
                            forwarded["state_snapshot"] = self._build_step_snapshot(
                                state=raw_event["state"],
                                step=step_name,
                            )
                            forwarded.pop("state", None)

                        yield self._to_printable(forwarded)
                        continue

                    yield {
                        "type": "step_event",
                        "branch": self.branch_name,
                        "step": step_name,
                        "event": self._to_printable(raw_event),
                    }

                if self._looks_like_state(last_state):
                    return last_state

                return state

            return self._execute_node(node=node, state=state, step_name=step_name)

        except Exception as exc:
            logger.exception("Node '%s' streaming execution failed: %s", step_name, exc)
            self._append_trace(
                state,
                step=step_name,
                status="failed",
                extra={"error": str(exc), "error_type": exc.__class__.__name__},
            )
            raise

    def _normalize_state_contracts(self, state: GeneDataState) -> GeneDataState:
        """
        Defensive normalization after each node, so downstream nodes always
        receive stable contracts.
        """
        parsed = self._safe_state_get(state, "parsed_query")
        if isinstance(parsed, dict):
            self._safe_state_set(
                state,
                "parsed_query",
                self._coerce_parsed_query(parsed),
            )

        trace = self._safe_state_get(state, "trace")
        if not isinstance(trace, list):
            meta = self._safe_state_get(state, "meta")
            if not isinstance(meta, dict):
                meta = {}
                self._safe_state_set(state, "meta", meta)
            meta["legacy_trace"] = self._to_printable(trace)
            self._safe_state_set(state, "trace", [])

        errors = self._safe_state_get(state, "errors")
        if errors is None:
            self._safe_state_set(state, "errors", [])
        elif not isinstance(errors, list):
            meta = self._safe_state_get(state, "meta")
            if not isinstance(meta, dict):
                meta = {}
                self._safe_state_set(state, "meta", meta)
            meta["legacy_errors"] = self._to_printable(errors)
            self._safe_state_set(state, "errors", [])

        for field_name, default in [
            ("slot_status", []),
            ("raw_results", []),
            ("normalized_results", []),
            ("evidence", []),
            ("supporting_evidence", []),
            ("retrieved_evidence", []),
            ("citations", []),
            ("trace", []),
            ("errors", []),
        ]:
            value = self._safe_state_get(state, field_name)
            if value is None:
                self._safe_state_set(state, field_name, list(default))
            elif not isinstance(value, list):
                self._safe_state_set(state, field_name, [value])

        for field_name in [
            "meta",
            "llm_artifacts",
            "citation_map",
            "citation_lookup",
        ]:
            value = self._safe_state_get(state, field_name)
            if value is None:
                self._safe_state_set(state, field_name, {})
            elif not isinstance(value, dict):
                self._safe_state_set(
                    state,
                    field_name,
                    {"legacy_value": self._to_printable(value)},
                )

        output = self._safe_state_get(state, "output")
        if output is not None and not (
            isinstance(output, dict) or is_dataclass(output) or isinstance(output, GeneDataOutput)
        ):
            self._safe_state_set(state, "output", self._to_printable(output))

        return state

    def _coerce_parsed_query(self, parsed: Dict[str, Any]) -> ParsedQuery:
        """
        Coerce dict-style parsed query into the real ParsedQuery schema.
        """
        data = dict(parsed)

        data.setdefault("raw_query", "")
        data.setdefault("entities", [])
        data.setdefault("intents", [])
        data.setdefault("query_units", [])
        data.setdefault("constraints", {})
        data.setdefault("semantic_tags", [])
        data.setdefault("needs_disambiguation", False)
        data.setdefault("confidence", 0.0)
        data.setdefault("metadata", {})

        if not isinstance(data["entities"], list):
            data["entities"] = []
        if not isinstance(data["intents"], list):
            data["intents"] = []
        if not isinstance(data["query_units"], list):
            data["query_units"] = []
        if not isinstance(data["constraints"], dict):
            data["constraints"] = {}
        if not isinstance(data["semantic_tags"], list):
            data["semantic_tags"] = []
        if not isinstance(data["metadata"], dict):
            data["metadata"] = {}

        try:
            data["confidence"] = float(data.get("confidence", 0.0))
        except Exception:
            data["confidence"] = 0.0

        if data["confidence"] < 0.0:
            data["confidence"] = 0.0
        if data["confidence"] > 1.0:
            data["confidence"] = 1.0

        data["needs_disambiguation"] = bool(data.get("needs_disambiguation", False))

        try:
            return ParsedQuery(**data)
        except TypeError:
            allowed = {f.name for f in fields(ParsedQuery)}
            filtered = {k: v for k, v in data.items() if k in allowed}
            return ParsedQuery(**filtered)

    def _mark_failed_state(self, state: GeneDataState, error: Exception) -> GeneDataState:
        self._safe_state_set(state, "status", "failed")

        errors = self._safe_state_get(state, "errors")
        if errors is None or not isinstance(errors, list):
            errors = []
            self._safe_state_set(state, "errors", errors)

        errors.append(
            {
                "type": error.__class__.__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            }
        )

        self._append_trace(
            state,
            step="runtime",
            status="failed",
            extra={"error": str(error), "error_type": error.__class__.__name__},
        )
        return state

    def _attach_runtime_meta(
        self,
        state: GeneDataState,
        total_latency_ms: float,
        success: bool,
    ) -> None:
        meta = self._safe_state_get(state, "meta")
        if meta is None or not isinstance(meta, dict):
            meta = {}
            self._safe_state_set(state, "meta", meta)

        meta["runtime"] = {
            "runtime_name": self.__class__.__name__,
            "branch_name": self.branch_name,
            "success": success,
            "total_latency_ms": round(total_latency_ms, 3),
            "pipeline_order": list(self.pipeline_order),
            "parse_mode": self.parse_mode,
            "strict_llm_parse": self.strict_llm_parse,
            "llm_client_name": self.llm_client.__class__.__name__ if self.llm_client else None,
            "prompt_runner_name": self.prompt_runner.__class__.__name__ if self.prompt_runner else None,
            "api_client_name": self.api_client.__class__.__name__ if self.api_client else None,
        }

    def _ensure_trace_container(self, state: GeneDataState) -> None:
        trace = self._safe_state_get(state, "trace")
        if not isinstance(trace, list):
            self._safe_state_set(state, "trace", [])

    def _append_trace(
        self,
        state: GeneDataState,
        step: str,
        status: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        trace = self._safe_state_get(state, "trace")
        if not isinstance(trace, list):
            trace = []
            self._safe_state_set(state, "trace", trace)

        item = {
            "step": step,
            "status": status,
        }
        if extra:
            item.update(extra)
        trace.append(item)

    # ------------------------------------------------------------------
    # Output Handling
    # ------------------------------------------------------------------

    def _extract_output(self, state: GeneDataState) -> Union[GeneDataOutput, Dict[str, Any]]:
        output = self._safe_state_get(state, "output")

        if output is None:
            raise RuntimeError("Pipeline completed but no output was assembled.")

        if isinstance(output, GeneDataOutput):
            return output

        if is_dataclass(output):
            return asdict(output)

        if isinstance(output, dict):
            return output

        return {
            "status": self._safe_state_get(state, "status"),
            "branch": self.branch_name,
            "output": str(output),
            "errors": self._safe_state_get(state, "errors", []),
            "trace": self._safe_state_get(state, "trace", []),
        }

    def _wrap_renderable_output(
        self,
        state: GeneDataState,
        output: Union[GeneDataOutput, Dict[str, Any]],
        include_trace: bool,
        success: bool,
    ) -> Dict[str, Any]:
        request_obj = self._safe_state_get(state, "request")
        query = self._extract_attr_or_key(request_obj, "query")
        request_id = self._extract_attr_or_key(request_obj, "request_id")
        parsed_query = self._safe_state_get(state, "parsed_query")
        normalized_results = self._safe_state_get(state, "normalized_results", [])
        meta = self._safe_state_get(state, "meta", {}) or {}
        runtime_meta = meta.get("runtime", {})

        output_dict = self._to_printable(output) if not isinstance(output, dict) else output

        answer = self._extract_answer_text(output)
        citations = self._extract_output_field(output, "citations", default=[])
        evidence_index = self._extract_output_field(output, "evidence_index", default={})
        citation_validation = self._extract_output_field(output, "citation_validation", default=None)
        final_response = self._extract_output_field(output, "final_response", default=None)
        draft_answer = self._extract_output_field(output, "draft_answer", default=None)
        response_text = self._extract_output_field(output, "response_text", default=None)
        render_type = self._infer_render_type(state=state, output=output)
        merged_view = self._infer_merged_view(state=state, output=output)

        wrapped = {
            "success": success,
            "branch": self.branch_name,
            "intent": self._infer_runtime_intent(state),
            "render_type": render_type,
            "request_id": request_id,
            "query": query,
            "answer": answer,
            "data": {
                "parsed_query": self._to_printable(parsed_query),
                "normalized_results": self._to_printable(normalized_results),
                "merged_view": self._to_printable(merged_view),
                "output": self._to_printable(output_dict),
                "response_text": response_text,
                "draft_answer": draft_answer,
                "final_response": final_response,
                "citations": self._to_printable(citations),
                "evidence_index": self._to_printable(evidence_index),
                "citation_validation": self._to_printable(citation_validation),
            },
            "runtime_meta": self._to_printable(runtime_meta),
            "errors": self._safe_state_get(state, "errors", []),
        }

        if include_trace:
            wrapped["trace"] = self._safe_state_get(state, "trace", [])

        return wrapped

    def _extract_output_field(
        self,
        output: Union[GeneDataOutput, Dict[str, Any]],
        field_name: str,
        default: Any = None,
    ) -> Any:
        if output is None:
            return default

        if isinstance(output, dict):
            return output.get(field_name, default)

        return getattr(output, field_name, default)

    def _extract_answer_text(self, output: Union[GeneDataOutput, Dict[str, Any]]) -> Optional[str]:
        """
        Extract best user-facing response text from revised output contract.

        Priority
        --------
        1. final_response
        2. response_text
        3. answer
        4. draft_answer
        5. message
        6. summary / text / response / final_answer (legacy compatibility)
        """
        if output is None:
            return None

        candidate_keys = [
            "final_response",
            "response_text",
            "answer",
            "draft_answer",
            "message",
            "final_answer",
            "summary",
            "text",
            "response",
        ]

        if isinstance(output, dict):
            for key in candidate_keys:
                value = output.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()

                if key == "message" and isinstance(value, dict):
                    for subkey in ["summary", "title"]:
                        subval = value.get(subkey)
                        if isinstance(subval, str) and subval.strip():
                            return subval.strip()

        for attr_name in candidate_keys:
            if hasattr(output, attr_name):
                value = getattr(output, attr_name, None)
                if isinstance(value, str) and value.strip():
                    return value.strip()

        return None

    def _infer_runtime_intent(self, state: GeneDataState) -> str:
        parsed_query = self._safe_state_get(state, "parsed_query")
        if parsed_query is None:
            return "gene_query"

        intents = self._extract_attr_or_key(parsed_query, "intents", [])
        if isinstance(intents, list) and intents:
            if len(intents) == 1:
                return intents[0]
            return "multi_intent_gene_query"

        intent = self._extract_attr_or_key(parsed_query, "intent")
        if isinstance(intent, str) and intent.strip():
            return intent.strip()

        return "gene_query"

    def _infer_render_type(
        self,
        state: GeneDataState,
        output: Union[GeneDataOutput, Dict[str, Any]],
    ) -> str:
        normalized_results = self._safe_state_get(state, "normalized_results", []) or []
        categories = []

        for item in normalized_results:
            if isinstance(item, dict) and item.get("category"):
                categories.append(str(item["category"]).strip())

        if not categories:
            citations = self._extract_output_field(output, "citations", default=[])
            evidence_index = self._extract_output_field(output, "evidence_index", default={})
            if citations:
                return "gene_evidence_panel"
            if evidence_index:
                return "gene_result_panel"
            return "gene_result_panel"

        category_set = set(categories)
        if len(category_set) > 1:
            return "gene_multisection_panel"

        one = next(iter(category_set))
        mapping = {
            "alias_candidate": "gene_alias_panel",
            "search_hit": "gene_alias_panel",
            "disease_association": "gene_disease_panel",
            "literature": "gene_evidence_panel",
            "summary": "gene_summary_panel",
            "genomic_position": "gene_position_panel",
            "phenotype_association": "gene_phenotype_panel",
            "pharmacogenomics": "gene_drug_panel",
            "constraint_score": "gene_lof_panel",
            "generic": "gene_result_panel",
            "gene_alias": "gene_alias_panel",
            "gene_summary": "gene_summary_panel",
            "gene_position": "gene_position_panel",
            "drug_connection": "gene_drug_panel",
            "lof_score": "gene_lof_panel",
            "position": "gene_position_panel",
            "evidence": "gene_evidence_panel",
        }
        return mapping.get(one, "gene_result_panel")

    def _infer_merged_view(
        self,
        state: GeneDataState,
        output: Union[GeneDataOutput, Dict[str, Any]],
    ) -> Any:
        """
        Prefer output.view_model, fallback to legacy meta.normalized_merged_view.
        """
        output_view_model = self._extract_output_field(output, "view_model", default=None)
        if output_view_model:
            return output_view_model

        meta = self._safe_state_get(state, "meta", {}) or {}
        merged_view = meta.get("normalized_merged_view")
        if merged_view:
            return merged_view

        return {}

    def _failure_output(self, state: GeneDataState, error: Exception) -> Dict[str, Any]:
        request_obj = self._safe_state_get(state, "request")
        request_text = self._extract_attr_or_key(request_obj, "query")
        request_id = self._extract_attr_or_key(request_obj, "request_id")

        partial_results = self._safe_state_get(state, "normalized_results", [])
        partial_output = self._safe_state_get(state, "output")
        parsed_query = self._safe_state_get(state, "parsed_query")
        citations = self._safe_state_get(state, "citations", [])
        evidence_index = self._safe_state_get(state, "evidence_index")
        citation_validation = self._safe_state_get(state, "citation_validation")
        runtime_meta = (self._safe_state_get(state, "meta", {}) or {}).get("runtime", {})

        return {
            "status": "failed",
            "branch": self.branch_name,
            "request_id": request_id,
            "query": request_text,
            "message": "gene_data branch execution failed",
            "error": {
                "type": error.__class__.__name__,
                "message": str(error),
            },
            "partial_data": {
                "parsed_query": self._to_printable(parsed_query),
                "normalized_results": self._to_printable(partial_results),
                "output": self._to_printable(partial_output),
                "citations": self._to_printable(citations),
                "evidence_index": self._to_printable(evidence_index),
                "citation_validation": self._to_printable(citation_validation),
            },
            "runtime_meta": self._to_printable(runtime_meta),
            "errors": self._safe_state_get(state, "errors", []),
            "trace": self._safe_state_get(state, "trace", []),
        }

    # ------------------------------------------------------------------
    # Stream Helpers
    # ------------------------------------------------------------------

    def _build_step_snapshot(self, state: GeneDataState, step: Optional[str] = None) -> Dict[str, Any]:
        request_obj = self._safe_state_get(state, "request")
        parsed_query = self._safe_state_get(state, "parsed_query")
        plan = self._safe_state_get(state, "plan")
        output = self._safe_state_get(state, "output")

        snapshot = {
            "step": step,
            "status": self._safe_state_get(state, "status"),
            "request_id": self._extract_attr_or_key(request_obj, "request_id"),
            "query": self._extract_attr_or_key(request_obj, "query"),
            "parsed_query": self._to_printable(parsed_query),
            "plan": self._to_printable(plan),
            "raw_results_count": len(self._safe_state_get(state, "raw_results", []) or []),
            "normalized_results_count": len(self._safe_state_get(state, "normalized_results", []) or []),
            "evidence_count": len(self._safe_state_get(state, "evidence", []) or []),
            "citations_count": len(self._safe_state_get(state, "citations", []) or []),
            "has_output": output is not None,
        }

        if output is not None:
            snapshot["answer_preview"] = self._extract_answer_text(output)

        return snapshot

    @staticmethod
    def _looks_like_state(obj: Any) -> bool:
        if obj is None:
            return False
        if isinstance(obj, GeneDataState):
            return True
        if isinstance(obj, dict):
            required_keys = {"request", "status", "meta"}
            return required_keys.issubset(set(obj.keys()))
        return all(hasattr(obj, name) for name in ("request", "status", "meta"))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(name, default)
        return getattr(obj, name, default)

    @staticmethod
    def _safe_state_get(state: Any, name: str, default: Any = None) -> Any:
        if state is None:
            return default
        if isinstance(state, dict):
            return state.get(name, default)
        return getattr(state, name, default)

    @staticmethod
    def _safe_state_set(state: Any, name: str, value: Any) -> None:
        if isinstance(state, dict):
            state[name] = value
        else:
            setattr(state, name, value)

    @staticmethod
    def _to_printable(obj: Any) -> Any:
        if obj is None:
            return None

        if is_dataclass(obj):
            return asdict(obj)

        if isinstance(obj, dict):
            return {k: GeneDataLLMRuntime._to_printable(v) for k, v in obj.items()}

        if isinstance(obj, list):
            return [GeneDataLLMRuntime._to_printable(x) for x in obj]

        if hasattr(obj, "model_dump") and callable(obj.model_dump):
            try:
                return obj.model_dump()
            except Exception:
                pass

        if hasattr(obj, "to_dict") and callable(obj.to_dict):
            try:
                return obj.to_dict()
            except Exception:
                pass

        if hasattr(obj, "dict") and callable(obj.dict):
            try:
                return obj.dict()
            except Exception:
                pass

        if hasattr(obj, "__dict__"):
            try:
                return {
                    k: GeneDataLLMRuntime._to_printable(v)
                    for k, v in vars(obj).items()
                    if not k.startswith("_")
                }
            except Exception:
                pass

        return obj


# ----------------------------------------------------------------------
# __main__ helpers
# ----------------------------------------------------------------------
def _build_real_prompt_runner(llm_client: Any, loaded_config: Dict[str, Any]) -> Any:
    """
    当前 PromptRunner 定义为:
        PromptRunner(client: LLMClient)

    所以这里优先按 client / llm_client / llm 三种最小构造尝试，
    不再向 PromptRunner 传 config。
    """
    sig = inspect.signature(PromptRunner.__init__)
    param_names = [p for p in sig.parameters.keys() if p != "self"]

    print("[DEBUG] PromptRunner.__init__ params:", param_names)

    candidates = []

    if "client" in param_names:
        candidates.append(lambda: PromptRunner(client=llm_client))

    if "llm_client" in param_names:
        candidates.append(lambda: PromptRunner(llm_client=llm_client))

    if "llm" in param_names:
        candidates.append(lambda: PromptRunner(llm=llm_client))

    if len(param_names) == 1:
        candidates.append(lambda: PromptRunner(llm_client))

    last_exc: Optional[Exception] = None
    for i, fn in enumerate(candidates, start=1):
        try:
            runner = fn()
            print(f"[INFO] PromptRunner constructed by strategy #{i}")
            return runner
        except Exception as exc:
            print(f"[WARN] PromptRunner strategy #{i} failed: {exc}")
            last_exc = exc

    raise RuntimeError(
        f"Unable to construct PromptRunner. "
        f"Detected __init__ params={param_names}. Last error={last_exc}"
    )


# ----------------------------------------------------------------------
# __main__ for local debugging / full smoke test
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 80)
    print("GeneDataLLMRuntime FULL local smoke test (STRICT LLM, REAL LLM + REAL API)")
    print("=" * 80)

    PROJECT_ROOT = "/cluster/home/gw/Backend_project/AGT"

    try:
        config_loader = ConfigLoader(project_root=PROJECT_ROOT)
        print(f"[INFO] project_root = {config_loader.project_root}")
        print(f"[INFO] config_dir    = {config_loader.config_dir}")
    except Exception as exc:
        print("[FATAL] ConfigLoader(project_root=PROJECT_ROOT) failed.")
        print(exc)
        print(traceback.format_exc())
        raise

    try:
        loaded_config: Dict[str, Any] = config_loader.load_all()
        print("[INFO] loaded config keys:", list(loaded_config.keys()))
        print("[INFO] gene_api keys:", list((loaded_config.get("gene_api") or {}).keys()))
        print("[INFO] runtime keys:", list((loaded_config.get("runtime") or {}).keys()))
        print("[INFO] llm keys:", list((loaded_config.get("llm") or {}).keys()))
    except Exception as exc:
        print("[FATAL] Failed to load configs before runtime init.")
        print(exc)
        print(traceback.format_exc())
        raise

    try:
        gene_api_cfg = loaded_config.get("gene_api", {})
        if not gene_api_cfg:
            raise RuntimeError("gene_api config is empty.")

        api_client = GeneAPIClient(gene_api_cfg)

        print("\n" + "=" * 80)
        print("REAL API CLIENT CHECK")
        print("=" * 80)

        if hasattr(api_client, "healthcheck") and callable(api_client.healthcheck):
            print("[INFO] GeneAPIClient healthcheck:")
            print(json.dumps(api_client.healthcheck(), ensure_ascii=False, indent=2))
        else:
            print("[INFO] GeneAPIClient initialized (no healthcheck method).")

    except Exception as exc:
        print("[FATAL] Failed to initialize real GeneAPIClient.")
        print(exc)
        print(traceback.format_exc())
        raise

    try:
        llm_cfg = loaded_config.get("llm", {})
        if not llm_cfg:
            raise RuntimeError("llm config is empty.")

        llm_client = LLMClient.from_config(loaded_config)
        prompt_runner = _build_real_prompt_runner(llm_client, loaded_config)

        print("\n" + "=" * 80)
        print("REAL LLM STACK CHECK")
        print("=" * 80)
        print(f"[INFO] llm_client    = {llm_client.__class__.__name__}")
        print(f"[INFO] prompt_runner = {prompt_runner.__class__.__name__}")

    except Exception as exc:
        print("[FATAL] Failed to initialize real LLM stack.")
        print(exc)
        print(traceback.format_exc())
        raise

    runtime_cfg = loaded_config.setdefault("runtime", {})
    runtime_cfg["parse_mode"] = "llm"
    runtime_cfg["strict_llm_parse"] = True
    runtime_cfg["return_renderable_output_by_default"] = True
    runtime_cfg["debug"] = True

    try:
        runtime = GeneDataLLMRuntime(
            config_loader=config_loader,
            config=loaded_config,
            llm_client=llm_client,
            prompt_runner=prompt_runner,
            api_client=api_client,
        )
        print("\n[INFO] Runtime initialized successfully.")
        print(f"[INFO] parse_mode       = {runtime.parse_mode}")
        print(f"[INFO] strict_llm_parse = {runtime.strict_llm_parse}")
        print(f"[INFO] pipeline_order   = {runtime.pipeline_order}")
    except Exception as exc:
        print("[FATAL] Failed to initialize GeneDataLLMRuntime")
        print(exc)
        print(traceback.format_exc())
        raise

    demo_request: Dict[str, Any] = {
        "request_id": "debug-gene-llm-0001",
        "query": "查一下 TP53 的别名、相关疾病和证据，重点看乳腺癌",
        "user_id": "local-debug-user",
        "source": "runtime_main_debug",
        "metadata": {
            "lang": "zh",
            "input_type": "dict",
            "test_mode": "full_llm_real_strict",
        },
    }

    print("\n" + "=" * 80)
    print("Direct API demo (before runtime.run)")
    print("=" * 80)

    try:
        direct_demo = api_client.request(
            endpoint_name="gene_alias_search",
            params={"genename": "TP53"},
        )
        print("[DIRECT API RESULT]")
        print(json.dumps(runtime._to_printable(direct_demo), ensure_ascii=False, indent=2))
    except Exception as exc:
        print("[FATAL] Direct API demo failed")
        print(str(exc))
        print(traceback.format_exc())
        raise

    print("\n" + "=" * 80)
    print("Direct LLM smoke test")
    print("=" * 80)

    try:
        llm_demo = llm_client.chat_dict(
            system="你是一个基因查询解析助手。",
            user=(
                "请从下面的问题中提取 gene、intents、constraints，返回 JSON。\n"
                "问题：帮我查 TP53 的别名、相关疾病和证据，聚焦乳腺癌。"
            ),
        )

        print("[DIRECT LLM RESULT]")
        print(json.dumps(runtime._to_printable(llm_demo), ensure_ascii=False, indent=2))
    except Exception as exc:
        print("[FATAL] Direct LLM smoke test failed")
        print(str(exc))
        print(traceback.format_exc())
        raise

    print("\n" + "=" * 80)
    print("Parse node only demo (STRICT real LLM via ParseQueryNode)")
    print("=" * 80)

    try:
        initial_state = runtime._init_state(demo_request)
        parse_node = runtime.nodes["parse_query"]
        parsed_state = runtime._execute_node(parse_node, initial_state, "parse_query")
        parsed_state = runtime._normalize_state_contracts(parsed_state)

        print("[PARSED QUERY]")
        print(
            json.dumps(
                runtime._to_printable(runtime._safe_state_get(parsed_state, "parsed_query")),
                ensure_ascii=False,
                indent=2,
            )
        )

    except Exception as exc:
        print("[FATAL] Parse node only demo failed")
        print(str(exc))
        print(traceback.format_exc())
        raise

    print("\n" + "=" * 80)
    print("Runtime pipeline demo (dict request, STRICT REAL LLM)")
    print("=" * 80)

    try:
        result = runtime.run(
            demo_request,
            return_state=False,
            return_trace=True,
            renderable_output=True,
        )

        print("\n[RESULT]")
        print(json.dumps(runtime._to_printable(result), ensure_ascii=False, indent=2))

    except Exception as exc:
        print("[FATAL] Runtime execution failed")
        print(exc)
        print(traceback.format_exc())
        raise

    print("\n" + "=" * 80)
    print("Runtime streaming demo (natural language input)")
    print("=" * 80)

    try:
        for event in runtime.stream_nl(
            "帮我查 TP53 的别名、相关疾病和证据，聚焦乳腺癌",
            user_id="local-debug-user",
            source="runtime_main_debug_stream",
            metadata={
                "lang": "zh",
                "test_mode": "full_llm_real_nl_stream",
            },
            return_trace=True,
            renderable_output=True,
        ):
            print(json.dumps(runtime._to_printable(event), ensure_ascii=False, indent=2))

    except Exception as exc:
        print("[FATAL] Streaming runtime execution failed")
        print(exc)
        print(traceback.format_exc())
        raise

    print("\n" + "=" * 80)
    print("Runtime state demo")
    print("=" * 80)

    try:
        state_result = runtime.run_with_state(
            "请查询 BRCA1 的相关疾病、证据和基础基因信息，聚焦卵巢癌"
        )

        print("[STATE STATUS]")
        print(runtime._safe_state_get(state_result, "status"))

        print("[STATE META.RUNTIME]")
        print(
            json.dumps(
                runtime._to_printable(
                    (runtime._safe_state_get(state_result, "meta", {}) or {}).get("runtime", {})
                ),
                ensure_ascii=False,
                indent=2,
            )
        )

        parsed_query = runtime._safe_state_get(state_result, "parsed_query")
        print("[STATE PARSED QUERY METADATA]")
        print(
            json.dumps(
                runtime._to_printable(getattr(parsed_query, "metadata", {})),
                ensure_ascii=False,
                indent=2,
            )
        )

        print("[STATE OUTPUT]")
        print(
            json.dumps(
                runtime._to_printable(runtime._safe_state_get(state_result, "output")),
                ensure_ascii=False,
                indent=2,
            )
        )

    except Exception as exc:
        print("[FATAL] Runtime state demo failed")
        print(exc)
        print(traceback.format_exc())
        raise

    print("\n" + "=" * 80)
    print("FULL STRICT SMOKE TEST PASSED")
    print("=" * 80)