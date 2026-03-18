#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.runtime.gene_data_runtime

GeneDataRuntime
===============

职责
----
1. 作为 gene_data branch 的总控入口
2. 初始化 branch 级依赖
3. 顺序编排各 node 执行
4. 统一处理 state / trace / error / fallback output
5. 对外暴露 run() / invoke()

当前设计
--------
- 顺序 orchestrator
- 统一使用 class-style nodes
- 兼容 request 为 dataclass/schema 或 dict
- 带 __main__ 调试入口，便于本地 smoke test
- 在 __main__ 中接入真实 GeneAPIClient
- 与新版 registry / endpoint_map / executors 对齐
- __main__ 里的 direct API demo 使用真实 endpoint key，不再使用旧 alias

标准 pipeline
-------------
receive_request
    -> parse_query
    -> build_plan
    -> fill_slots
    -> execute_tools
    -> normalize_results
    -> assemble_output
"""

from __future__ import annotations

import json
import traceback
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, List, Optional


# ----------------------------------------------------------------------
# Shared / Base Runtime Imports
# ----------------------------------------------------------------------
from AGT.shared.config_loader import ConfigLoader
from AGT.shared.errors.exceptions import AGTError
from AGT.shared.logging.logger import get_logger
from AGT.runtimes.base_runtime import BaseRuntime


# ----------------------------------------------------------------------
# Gene Data Schemas
# ----------------------------------------------------------------------
from AGT.branches.gene_data.schemas.request_schema import GeneDataRequest
from AGT.branches.gene_data.schemas.state_schema import GeneDataState
from AGT.branches.gene_data.schemas.output_schema import GeneDataOutput


# ----------------------------------------------------------------------
# Gene Data Nodes (class-style)
# ----------------------------------------------------------------------
from AGT.branches.gene_data.nodes.receive_request_node import ReceiveRequestNode
from AGT.branches.gene_data.nodes.parse_query_node import ParseQueryNode
from AGT.branches.gene_data.nodes.build_plan_node import BuildPlanNode
from AGT.branches.gene_data.nodes.fill_slots_node import FillSlotsNode
from AGT.branches.gene_data.nodes.execute_tools_node import ExecuteToolsNode
from AGT.branches.gene_data.nodes.normalize_results_node import NormalizeResultsNode
from AGT.branches.gene_data.nodes.assemble_output_node import AssembleOutputNode


# ----------------------------------------------------------------------
# Gene Data Tools
# ----------------------------------------------------------------------
from AGT.branches.gene_data.tools import GeneAPIClient


logger = get_logger(__name__)


class GeneDataRuntime(BaseRuntime):
    """
    gene_data branch runtime
    """

    branch_name = "gene_data"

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
        self.llm_client = llm_client
        self.prompt_runner = prompt_runner
        self.api_client = api_client or self._build_api_client()

        self.nodes = self._build_nodes()

        logger.info(
            "GeneDataRuntime initialized. branch=%s, nodes=%s, api_client=%s",
            self.branch_name,
            list(self.nodes.keys()),
            self.api_client.__class__.__name__ if self.api_client else None,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, request: GeneDataRequest | Dict[str, Any]) -> GeneDataOutput | Dict[str, Any]:
        """
        Main runtime entry.

        支持输入：
        - GeneDataRequest
        - dict
        """
        state = self._init_state(request)

        try:
            state = self._run_pipeline(state)
            return self._extract_output(state)

        except AGTError as exc:
            logger.exception("GeneDataRuntime AGTError: %s", exc)
            state = self._mark_failed_state(state, exc)
            return self._fallback_output(state, exc)

        except Exception as exc:
            logger.exception("GeneDataRuntime unexpected error: %s", exc)
            state = self._mark_failed_state(state, exc)
            return self._fallback_output(state, exc)

    def invoke(self, request: GeneDataRequest | Dict[str, Any]) -> GeneDataOutput | Dict[str, Any]:
        """
        Alias of run(), for unified runtime interface.
        """
        return self.run(request)

    # ------------------------------------------------------------------
    # Config / Client / Node Construction
    # ------------------------------------------------------------------

    def _load_branch_config(self, config_loader: Optional[ConfigLoader]) -> Dict[str, Any]:
        """
        Load gene_data relevant configs.

        Compatible with current AGT.shared.config_loader.ConfigLoader:
        - load_all()
        - load_one(filename)

        Expected final shape:
        {
            "defaults": {...},
            "env": {...},
            "runtime": {...},
            "gene_api": {...},
            "llm": {...},
        }
        """
        if config_loader is None:
            logger.warning("No ConfigLoader provided. GeneDataRuntime will use empty config.")
            return {}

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
                    "GeneDataRuntime configs loaded via load_all(): %s",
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
                    "GeneDataRuntime configs loaded via load_one(): %s",
                    {k: type(v).__name__ for k, v in config.items()},
                )
                return config

            raise RuntimeError(
                "Unsupported ConfigLoader interface. Expected load_all() or load_one(filename)."
            )

        except Exception as exc:
            logger.exception("Failed to load gene_data configs: %s", exc)
            raise RuntimeError(f"Failed to load gene_data config: {exc}") from exc

    def _build_api_client(self) -> Optional[Any]:
        """
        Build real GeneAPIClient from loaded config.
        """
        gene_api_cfg = self.config.get("gene_api", {}) if isinstance(self.config, dict) else {}
        if not gene_api_cfg:
            logger.warning("No gene_api config found. api_client will be None.")
            return None

        try:
            client = GeneAPIClient(gene_api_cfg)
            logger.info("GeneAPIClient built successfully: %s", client)
            return client
        except Exception as exc:
            logger.exception("Failed to build GeneAPIClient: %s", exc)
            return None

    def _build_nodes(self) -> Dict[str, Any]:
        """
        Build all runtime nodes using class-style implementations.
        """
        return {
            "receive_request": ReceiveRequestNode(
                config=self.config,
            ),
            "parse_query": ParseQueryNode(
                config=self.config,
                llm_client=self.llm_client,
                prompt_runner=self.prompt_runner,
            ),
            "build_plan": BuildPlanNode(
                config=self.config,
            ),
            "fill_slots": FillSlotsNode(
                config=self.config,
                llm_client=self.llm_client,
                prompt_runner=self.prompt_runner,
            ),
            "execute_tools": ExecuteToolsNode(
                config=self.config,
                api_client=self.api_client,
            ),
            "normalize_results": NormalizeResultsNode(
                config=self.config,
            ),
            "assemble_output": AssembleOutputNode(
                config=self.config,
                llm_client=self.llm_client,
                prompt_runner=self.prompt_runner,
            ),
        }

    # ------------------------------------------------------------------
    # State Lifecycle
    # ------------------------------------------------------------------

    def _init_state(self, request: GeneDataRequest | Dict[str, Any]) -> GeneDataState:
        """
        Create initial branch state.
        """
        req_obj = self._coerce_request(request)

        try:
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
                output=None,
                errors=[],
                trace=[],
                meta={},
            )
            return state

        except TypeError:
            state = GeneDataState(
                request=req_obj,
                branch_name=self.branch_name,
                status="initialized",
                parsed_query=None,
                plan=None,
                raw_results=[],
                normalized_results=[],
                output=None,
                errors=[],
                trace=[],
                meta={},
            )

            self._safe_state_set(state, "semantic", None)
            self._safe_state_set(state, "slots", None)
            self._safe_state_set(state, "slot_status", [])
            self._safe_state_set(state, "raw_result_bundle", None)

            return state

    def _coerce_request(self, request: GeneDataRequest | Dict[str, Any]) -> GeneDataRequest:
        """
        Convert dict to GeneDataRequest if necessary.
        """
        if isinstance(request, GeneDataRequest):
            return request

        if isinstance(request, dict):
            try:
                return GeneDataRequest(**request)
            except TypeError as exc:
                raise RuntimeError(f"Invalid request payload for GeneDataRequest: {exc}") from exc

        raise TypeError(f"Unsupported request type: {type(request).__name__}")

    def _run_pipeline(self, state: GeneDataState) -> GeneDataState:
        """
        Run the sequential pipeline.
        """
        self._safe_state_set(state, "status", "running")

        pipeline_order: List[str] = [
            "receive_request",
            "parse_query",
            "build_plan",
            "fill_slots",
            "execute_tools",
            "normalize_results",
            "assemble_output",
        ]

        for step in pipeline_order:
            logger.info("Running node: %s", step)
            self._append_trace(state, step=step, status="started")

            node = self.nodes[step]
            state = self._execute_node(node=node, state=state, step_name=step)

            self._append_trace(state, step=step, status="finished")

        self._safe_state_set(state, "status", "completed")
        return state

    def _execute_node(self, node: Any, state: GeneDataState, step_name: str) -> GeneDataState:
        """
        Execute class-style node safely.

        Priority:
        1. node.run(state)
        2. node.invoke(state)
        3. callable node(state)
        """
        try:
            if hasattr(node, "run") and callable(node.run):
                return node.run(state)

            if hasattr(node, "invoke") and callable(node.invoke):
                return node.invoke(state)

            if callable(node):
                return node(state)

            raise RuntimeError(f"Node '{step_name}' is not executable.")

        except Exception as exc:
            logger.exception("Node '%s' execution failed: %s", step_name, exc)
            raise RuntimeError(f"Node '{step_name}' execution failed: {exc}") from exc

    def _mark_failed_state(self, state: GeneDataState, error: Exception) -> GeneDataState:
        """
        Mark state as failed and attach structured error info.
        """
        self._safe_state_set(state, "status", "failed")

        errors = self._safe_state_get(state, "errors")
        if errors is None:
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
            extra={"error": str(error)},
        )
        return state

    def _append_trace(
        self,
        state: GeneDataState,
        step: str,
        status: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Append one runtime trace item.
        """
        trace = self._safe_state_get(state, "trace")
        if trace is None:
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

    def _extract_output(self, state: GeneDataState) -> GeneDataOutput | Dict[str, Any]:
        """
        Extract final output from state.
        """
        output = self._safe_state_get(state, "output")

        if output is None:
            logger.warning("State.output is None after pipeline.")
            return self._fallback_output(
                state,
                RuntimeError("Pipeline completed but no output was assembled."),
            )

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

    def _fallback_output(self, state: GeneDataState, error: Exception) -> Dict[str, Any]:
        """
        Fallback output when runtime fails.
        """
        request_obj = self._safe_state_get(state, "request")
        request_text = self._extract_attr_or_key(request_obj, "query")
        request_id = self._extract_attr_or_key(request_obj, "request_id")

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
            "errors": self._safe_state_get(state, "errors", []),
            "trace": self._safe_state_get(state, "trace", []),
        }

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
        """
        Convert dataclass / schema object to json-friendly dict if possible.
        """
        if obj is None:
            return None

        if is_dataclass(obj):
            return asdict(obj)

        if isinstance(obj, dict):
            return obj

        if isinstance(obj, list):
            return [GeneDataRuntime._to_printable(x) for x in obj]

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
                    k: GeneDataRuntime._to_printable(v)
                    for k, v in vars(obj).items()
                    if not k.startswith("_")
                }
            except Exception:
                pass

        return str(obj)


# ----------------------------------------------------------------------
# __main__ for local debugging / smoke test
# ----------------------------------------------------------------------
if __name__ == "__main__":
    """
    Example:
        cd /cluster/home/gw/Backend_project
        python -m AGT.branches.gene_data.runtime.gene_data_runtime

    Or:
        python /cluster/home/gw/Backend_project/AGT/branches/gene_data/runtime/gene_data_runtime.py
    """

    print("=" * 80)
    print("GeneDataRuntime local smoke test")
    print("=" * 80)

    PROJECT_ROOT = "/cluster/home/gw/Backend_project/AGT"

    # ------------------------------------------------------------------
    # Build ConfigLoader
    # ------------------------------------------------------------------
    try:
        config_loader = ConfigLoader(project_root=PROJECT_ROOT)
        print(f"[INFO] project_root = {config_loader.project_root}")
        print(f"[INFO] config_dir    = {config_loader.config_dir}")
    except Exception as exc:
        print("[WARN] ConfigLoader(project_root=PROJECT_ROOT) failed, fallback to None.")
        print(f"[WARN] detail: {exc}")
        config_loader = None

    # ------------------------------------------------------------------
    # Preview config
    # ------------------------------------------------------------------
    loaded_config: Dict[str, Any] = {}
    if config_loader is not None:
        try:
            loaded_config = config_loader.load_all()
            print("[INFO] loaded config keys:", list(loaded_config.keys()))
            print("[INFO] gene_api keys:", list((loaded_config.get("gene_api") or {}).keys()))
        except Exception as exc:
            print("[WARN] Failed to preview configs before runtime init.")
            print(f"[WARN] detail: {exc}")

    # ------------------------------------------------------------------
    # Build real API client
    # ------------------------------------------------------------------
    api_client = None
    try:
        gene_api_cfg = loaded_config.get("gene_api", {}) if isinstance(loaded_config, dict) else {}
        if gene_api_cfg:
            api_client = GeneAPIClient(gene_api_cfg)
            if hasattr(api_client, "healthcheck") and callable(api_client.healthcheck):
                print("[INFO] GeneAPIClient healthcheck:")
                print(json.dumps(api_client.healthcheck(), ensure_ascii=False, indent=2))
            else:
                print("[INFO] GeneAPIClient initialized (no healthcheck method).")
        else:
            print("[WARN] gene_api config is empty, api_client remains None.")
    except Exception as exc:
        print("[WARN] Failed to initialize real GeneAPIClient.")
        print(f"[WARN] detail: {exc}")
        api_client = None

    # ------------------------------------------------------------------
    # Build runtime
    # ------------------------------------------------------------------
    try:
        runtime = GeneDataRuntime(
            config_loader=config_loader,
            config=loaded_config or None,
            llm_client=None,
            prompt_runner=None,
            api_client=api_client,
        )
    except Exception as exc:
        print("[FATAL] Failed to initialize GeneDataRuntime")
        print(exc)
        print(traceback.format_exc())
        raise

    # ------------------------------------------------------------------
    # Demo request
    # ------------------------------------------------------------------
    demo_request: Dict[str, Any] = {
        "request_id": "debug-gene-0001",
        "query": "查一下 TP53 的别名、相关疾病和证据",
        "user_id": "local-debug-user",
        "metadata": {
            "source": "runtime_main_debug",
            "lang": "zh",
        },
    }

    # ------------------------------------------------------------------
    # Optional direct API demo
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("Direct API demo (before runtime.run)")
    print("=" * 80)

    if api_client is not None:
        try:
            direct_demo = api_client.request(
                endpoint_name="gene_alias_search",
                params={"genename": "TP53"},
            )
            print("[DIRECT API RESULT]")
            print(json.dumps(runtime._to_printable(direct_demo), ensure_ascii=False, indent=2))
        except Exception as exc:
            print("[WARN] Direct API demo failed")
            print(str(exc))
            print(traceback.format_exc())
    else:
        print("[WARN] api_client is None, skip direct API demo.")

    # ------------------------------------------------------------------
    # Run runtime demo
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("Runtime pipeline demo")
    print("=" * 80)

    try:
        result = runtime.run(demo_request)

        print("\n[RESULT]")
        print(json.dumps(runtime._to_printable(result), ensure_ascii=False, indent=2))

    except Exception as exc:
        print("[FATAL] Runtime execution failed")
        print(exc)
        print(traceback.format_exc())
        raise