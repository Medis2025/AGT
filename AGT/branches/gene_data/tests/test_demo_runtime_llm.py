#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.tests.test_demo_runtime_llm

Purpose
-------
Minimal real-stack smoke tests for GeneDataLLMRuntime.

Notes
-----
1. This file is designed for pytest.
2. It does NOT use interactive input().
3. It assumes:
   - real configs exist under /cluster/home/gw/Backend_project/AGT/configs
   - GeneAPIClient can be initialized from config
   - LLMClient.from_config(...) is available
4. These tests are intentionally lightweight and defensive:
   - they validate runtime initialization
   - they validate run / run_nl / run_with_state entrypoints
   - they do not over-constrain the exact business payload
"""

from __future__ import annotations

import inspect
from typing import Any, Dict

import pytest

from AGT.shared.config_loader import ConfigLoader
from AGT.shared.llm.client import LLMClient
from AGT.shared.llm.prompt_runner import PromptRunner

from AGT.branches.gene_data.runtime.gene_data_llm_runtime import GeneDataLLMRuntime
from AGT.branches.gene_data.tools import GeneAPIClient


PROJECT_ROOT = "/cluster/home/gw/Backend_project/AGT"


def _build_real_prompt_runner(llm_client: Any) -> Any:
    """
    Build PromptRunner against the currently installed signature.

    Supported constructor styles:
    - PromptRunner(client=...)
    - PromptRunner(llm_client=...)
    - PromptRunner(llm=...)
    - PromptRunner(<single positional>)
    """
    sig = inspect.signature(PromptRunner.__init__)
    param_names = [p for p in sig.parameters.keys() if p != "self"]

    if "client" in param_names:
        return PromptRunner(client=llm_client)

    if "llm_client" in param_names:
        return PromptRunner(llm_client=llm_client)

    if "llm" in param_names:
        return PromptRunner(llm=llm_client)

    if len(param_names) == 1:
        return PromptRunner(llm_client)

    raise RuntimeError(
        f"Unable to construct PromptRunner. Detected __init__ params={param_names}"
    )


@pytest.fixture(scope="module")
def config_loader() -> ConfigLoader:
    loader = ConfigLoader(project_root=PROJECT_ROOT)
    assert loader is not None
    return loader


@pytest.fixture(scope="module")
def loaded_config(config_loader: ConfigLoader) -> Dict[str, Any]:
    cfg = config_loader.load_all()
    assert isinstance(cfg, dict), "ConfigLoader.load_all() must return a dict"
    assert "gene_api" in cfg, "Missing gene_api config"
    assert "llm" in cfg, "Missing llm config"
    assert "runtime" in cfg, "Missing runtime config"
    return cfg


@pytest.fixture(scope="module")
def api_client(loaded_config: Dict[str, Any]) -> GeneAPIClient:
    gene_api_cfg = loaded_config.get("gene_api", {})
    assert isinstance(gene_api_cfg, dict) and gene_api_cfg, "gene_api config is empty"
    client = GeneAPIClient(gene_api_cfg)
    assert client is not None
    return client


@pytest.fixture(scope="module")
def llm_client(loaded_config: Dict[str, Any]) -> Any:
    client = LLMClient.from_config(loaded_config)
    assert client is not None
    return client


@pytest.fixture(scope="module")
def prompt_runner(llm_client: Any) -> Any:
    runner = _build_real_prompt_runner(llm_client)
    assert runner is not None
    return runner


@pytest.fixture(scope="module")
def runtime(
    config_loader: ConfigLoader,
    loaded_config: Dict[str, Any],
    api_client: GeneAPIClient,
    llm_client: Any,
    prompt_runner: Any,
) -> GeneDataLLMRuntime:
    """
    Build a real GeneDataLLMRuntime using strict LLM parsing for smoke test.
    """
    runtime_cfg = loaded_config.setdefault("runtime", {})
    runtime_cfg["parse_mode"] = "llm"
    runtime_cfg["strict_llm_parse"] = True
    runtime_cfg["return_renderable_output_by_default"] = True
    runtime_cfg["debug"] = True

    rt = GeneDataLLMRuntime(
        config_loader=config_loader,
        config=loaded_config,
        llm_client=llm_client,
        prompt_runner=prompt_runner,
        api_client=api_client,
    )
    assert rt is not None
    return rt


def test_runtime_init(runtime: GeneDataLLMRuntime) -> None:
    """
    Runtime should initialize with the expected core settings.
    """
    assert runtime.branch_name == "gene_data"
    assert runtime.parse_mode in {"rule", "llm", "hybrid"}
    assert runtime.parse_mode == "llm"
    assert runtime.strict_llm_parse is True

    assert isinstance(runtime.pipeline_order, list)
    assert len(runtime.pipeline_order) > 0

    expected_steps = {
        "receive_request",
        "parse_query",
        "build_plan",
        "fill_slots",
        "execute_tools",
        "normalize_results",
        "assemble_output",
    }
    assert expected_steps.issubset(set(runtime.pipeline_order))

    assert isinstance(runtime.nodes, dict)
    for step in expected_steps:
        assert step in runtime.nodes, f"Missing node: {step}"


def test_runtime_run_nl_smoke(runtime: GeneDataLLMRuntime) -> None:
    """
    Smoke test for run_nl() with renderable output.
    """
    result = runtime.run_nl(
        "帮我查 TP53 的别名、相关疾病和证据，聚焦乳腺癌",
        user_id="pytest-user",
        source="pytest-run-nl",
        metadata={
            "lang": "zh",
            "test_case": "run_nl_smoke",
        },
        return_state=False,
        return_trace=True,
        renderable_output=True,
    )

    assert isinstance(result, dict)
    assert "success" in result
    assert "branch" in result
    assert result["branch"] == "gene_data"

    assert "query" in result
    assert isinstance(result.get("query"), str)

    assert "data" in result
    assert isinstance(result["data"], dict)

    assert "runtime_meta" in result
    assert isinstance(result["runtime_meta"], dict)

    assert "errors" in result
    assert isinstance(result["errors"], list)

    assert "trace" in result
    assert isinstance(result["trace"], list)


def test_runtime_run_dict_smoke(runtime: GeneDataLLMRuntime) -> None:
    """
    Smoke test for run() with dict request.
    """
    request = {
        "request_id": "pytest-demo-0001",
        "query": "请查询 BRCA1 的相关疾病和证据，重点看卵巢癌",
        "user_id": "pytest-user",
        "source": "pytest-run-dict",
        "metadata": {
            "lang": "zh",
            "input_type": "dict",
            "test_case": "run_dict_smoke",
        },
    }

    result = runtime.run(
        request=request,
        return_state=False,
        return_trace=True,
        renderable_output=True,
    )

    assert isinstance(result, dict)
    assert "success" in result
    assert "branch" in result
    assert result["branch"] == "gene_data"

    assert "data" in result
    assert isinstance(result["data"], dict)

    assert "runtime_meta" in result
    assert isinstance(result["runtime_meta"], dict)

    assert "errors" in result
    assert isinstance(result["errors"], list)


def test_runtime_run_string_smoke(runtime: GeneDataLLMRuntime) -> None:
    """
    Smoke test for run() with plain natural-language string input.
    """
    result = runtime.run(
        request="请查一下 EGFR 的别名、疾病和文献证据，重点看肺癌",
        return_state=False,
        return_trace=False,
        renderable_output=True,
    )

    assert isinstance(result, dict)
    assert "success" in result
    assert "branch" in result
    assert result["branch"] == "gene_data"

    assert "data" in result
    assert isinstance(result["data"], dict)

    assert "errors" in result
    assert isinstance(result["errors"], list)


def test_runtime_run_with_state(runtime: GeneDataLLMRuntime) -> None:
    """
    run_with_state() should return the full GeneDataState object.
    """
    state = runtime.run_with_state(
        "请查询 BRCA1 的基础基因信息、相关疾病和证据，聚焦卵巢癌"
    )

    assert state is not None
    assert getattr(state, "branch_name", None) == "gene_data"
    assert getattr(state, "status", None) in {"completed", "failed", "running", "initialized"}

    request_obj = getattr(state, "request", None)
    assert request_obj is not None

    trace = getattr(state, "trace", None)
    assert isinstance(trace, list)

    meta = getattr(state, "meta", None)
    assert isinstance(meta, dict)

    errors = getattr(state, "errors", None)
    assert isinstance(errors, list)


def test_runtime_meta_present_in_state(runtime: GeneDataLLMRuntime) -> None:
    """
    After execution, state.meta.runtime should exist and contain basic runtime info.
    """
    state = runtime.run_with_state("查询 TP53 的别名和相关疾病")

    meta = getattr(state, "meta", {}) or {}
    assert isinstance(meta, dict)

    runtime_meta = meta.get("runtime", {})
    assert isinstance(runtime_meta, dict)

    assert runtime_meta.get("runtime_name") == "GeneDataLLMRuntime"
    assert runtime_meta.get("branch_name") == "gene_data"
    assert "pipeline_order" in runtime_meta
    assert isinstance(runtime_meta.get("pipeline_order"), list)
    assert "parse_mode" in runtime_meta
    assert runtime_meta.get("parse_mode") in {"rule", "llm", "hybrid"}


if __name__ == "__main__":
    # Allow direct execution for local debugging:
    # python AGT/branches/gene_data/tests/test_demo_runtime_llm.py
    import pytest as _pytest
    raise SystemExit(
        _pytest.main(["-s", __file__])
    )