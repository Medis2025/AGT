#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
bootstrap.py

AGT application bootstrap

职责：
1. 加载 configs/*.yaml
2. 初始化 logging
3. 初始化 LLM client
4. 初始化 gene api client
5. 初始化 runtime context
6. 初始化 gene_data LLM runtime
7. 返回统一 app container

当前版本以 gene_data branch 为主。
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Any, Dict, Optional

# 兼容单文件直接运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from AGT.shared.config_loader import load_config, ConfigLoader
from AGT.shared.llm.client import LLMClient
from AGT.shared.llm.prompt_runner import PromptRunner
from AGT.shared.logging import setup_logging, get_logger
from AGT.branches.gene_data.tools.gene_api_client import GeneAPIClient
from AGT.runtimes.runtime_context import RuntimeContext
from AGT.branches.gene_data.runtime.gene_data_llm_runtime import GeneDataLLMRuntime


class AppBootstrapError(RuntimeError):
    """Bootstrap 阶段异常。"""


def _safe_get(d: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    """
    安全获取嵌套 dict 字段。
    """
    current: Any = d
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key)
        if current is None:
            return default
    return current


def _init_logging(config: Dict[str, Any]) -> None:
    """
    初始化 logging。
    兼容 defaults.yaml / env.yaml 中的常见字段。
    """
    log_level = _safe_get(config, "defaults", "logging", "level", default="INFO")
    logs_dir = _safe_get(config, "env", "paths", "logs_dir", default=None)

    try:
        setup_logging(level=log_level, log_dir=logs_dir)
    except TypeError:
        try:
            setup_logging(level=log_level)
        except Exception as e:
            raise AppBootstrapError(f"Failed to initialize logging: {e}") from e
    except Exception as e:
        raise AppBootstrapError(f"Failed to initialize logging: {e}") from e


def _init_llm_client(config: Dict[str, Any]) -> LLMClient:
    """
    初始化 LLM client。
    优先传完整 config；若不兼容则回退到 config['llm']。
    """
    try:
        return LLMClient.from_config(config)
    except Exception:
        try:
            return LLMClient.from_config(config["llm"])
        except Exception as e:
            raise AppBootstrapError(f"Failed to initialize LLM client: {e}") from e


def _init_gene_api_client(config: Dict[str, Any]) -> GeneAPIClient:
    """
    初始化 gene API client。
    """
    try:
        return GeneAPIClient(config=config["gene_api"])
    except TypeError:
        try:
            return GeneAPIClient(config["gene_api"])
        except Exception as e:
            raise AppBootstrapError(f"Failed to initialize GeneAPIClient: {e}") from e
    except Exception as e:
        raise AppBootstrapError(f"Failed to initialize GeneAPIClient: {e}") from e


def _init_runtime_context(
    config: Dict[str, Any],
    llm_client: LLMClient,
    gene_api_client: GeneAPIClient,
) -> RuntimeContext:
    """
    初始化 runtime context。

    当前 RuntimeContext 是 dataclass，只承接轻量上下文信息，
    不直接存放 llm_client / gene_api_client。
    """
    try:
        return RuntimeContext(
            config=config,
            metadata={
                "has_llm_client": llm_client is not None,
                "has_gene_api_client": gene_api_client is not None,
            },
            runtime_name="gene_data_llm_runtime",
        )
    except Exception as e:
        raise AppBootstrapError(f"Failed to initialize RuntimeContext: {e}") from e


def _build_prompt_runner(llm_client: Any) -> PromptRunner:
    """
    兼容不同 PromptRunner.__init__ 签名。
    """
    try:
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

        raise AppBootstrapError(
            f"Unable to construct PromptRunner. Detected __init__ params={param_names}"
        )
    except Exception as e:
        if isinstance(e, AppBootstrapError):
            raise
        raise AppBootstrapError(f"Failed to initialize PromptRunner: {e}") from e


def _init_runtime(
    config: Dict[str, Any],
    llm_client: LLMClient,
    gene_api_client: GeneAPIClient,
    project_root: Optional[str | Path] = None,
) -> GeneDataLLMRuntime:
    """
    初始化 gene_data LLM runtime。
    """
    try:
        config_loader = ConfigLoader(project_root=project_root)
        prompt_runner = _build_prompt_runner(llm_client)

        runtime_cfg = config.setdefault("runtime", {})
        runtime_cfg["parse_mode"] = "llm"
        runtime_cfg["strict_llm_parse"] = True
        runtime_cfg["return_renderable_output_by_default"] = True
        runtime_cfg["debug"] = True

        return GeneDataLLMRuntime(
            config_loader=config_loader,
            config=config,
            llm_client=llm_client,
            prompt_runner=prompt_runner,
            api_client=gene_api_client,
        )
    except Exception as e:
        raise AppBootstrapError(f"Failed to initialize GeneDataLLMRuntime: {e}") from e


def bootstrap(
    project_root: Optional[str | Path] = None,
    config_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    AGT bootstrap 入口。

    Returns
    -------
    Dict[str, Any]
        {
            "config": ...,
            "llm_client": ...,
            "gene_api_client": ...,
            "runtime_context": ...,
            "runtime": ...
        }
    """
    config = load_config(
        project_root=project_root,
        config_dir=config_dir,
    )

    _init_logging(config)
    logger = get_logger(__name__)
    logger.info("Starting AGT bootstrap")

    llm_client = _init_llm_client(config)
    logger.info("LLM client initialized")

    gene_api_client = _init_gene_api_client(config)
    logger.info("Gene API client initialized")

    runtime_context = _init_runtime_context(
        config=config,
        llm_client=llm_client,
        gene_api_client=gene_api_client,
    )
    logger.info("Runtime context initialized")

    runtime = _init_runtime(
        config=config,
        llm_client=llm_client,
        gene_api_client=gene_api_client,
        project_root=project_root,
    )
    logger.info("GeneDataLLMRuntime initialized")

    logger.info("AGT bootstrap completed")

    return {
        "config": config,
        "llm_client": llm_client,
        "gene_api_client": gene_api_client,
        "runtime_context": runtime_context,
        "runtime": runtime,
    }


if __name__ == "__main__":
    print("=== AGT Bootstrap Demo ===")

    try:
        app = bootstrap()

        print("\nBootstrap succeeded.")
        print("Available keys:")
        for key in app.keys():
            print("-", key)

        print("\nConfig keys:")
        for key in app["config"].keys():
            print("-", key)

        print("\nRuntime object:")
        print(app["runtime"])

    except Exception as e:
        print(f"Bootstrap failed: {e}")
        raise