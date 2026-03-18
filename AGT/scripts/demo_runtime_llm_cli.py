#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
scripts/demo_runtime_llm_cli.py

Interactive CLI demo:
1. use GeneDataLLMRuntime only for structured retrieval / API orchestration
2. use LLMClient / PromptRunner in CLI layer to generate natural-language answer
3. include citations in the final answer
4. only print the final natural-language response

Usage
-----
cd /cluster/home/gw/Backend_project/AGT
python scripts/demo_runtime_llm_cli.py
"""

from __future__ import annotations

import inspect
import json
import traceback
from typing import Any, Dict, List, Optional

from AGT.shared.config_loader import ConfigLoader
from AGT.shared.llm.client import LLMClient
from AGT.shared.llm.prompt_runner import PromptRunner

from AGT.branches.gene_data.runtime.gene_data_llm_runtime import GeneDataLLMRuntime
from AGT.branches.gene_data.tools import GeneAPIClient


PROJECT_ROOT = "/cluster/home/gw/Backend_project/AGT"


def build_real_prompt_runner(llm_client: Any) -> Any:
    """
    Build PromptRunner against the currently available constructor signature.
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


def build_runtime_and_llm() -> tuple[GeneDataLLMRuntime, PromptRunner]:
    """
    Initialize:
    - ConfigLoader
    - GeneAPIClient
    - LLMClient
    - PromptRunner
    - GeneDataLLMRuntime
    """
    config_loader = ConfigLoader(project_root=PROJECT_ROOT)
    loaded_config: Dict[str, Any] = config_loader.load_all()

    gene_api_cfg = loaded_config.get("gene_api", {})
    if not isinstance(gene_api_cfg, dict) or not gene_api_cfg:
        raise RuntimeError("gene_api config is empty or invalid.")

    llm_cfg = loaded_config.get("llm", {})
    if not isinstance(llm_cfg, dict) or not llm_cfg:
        raise RuntimeError("llm config is empty or invalid.")

    api_client = GeneAPIClient(gene_api_cfg)
    llm_client = LLMClient.from_config(loaded_config)
    prompt_runner = build_real_prompt_runner(llm_client)

    runtime_cfg = loaded_config.setdefault("runtime", {})
    runtime_cfg["parse_mode"] = "llm"
    runtime_cfg["strict_llm_parse"] = True
    runtime_cfg["return_renderable_output_by_default"] = True
    runtime_cfg["debug"] = True

    runtime = GeneDataLLMRuntime(
        config_loader=config_loader,
        config=loaded_config,
        llm_client=llm_client,
        prompt_runner=prompt_runner,
        api_client=api_client,
    )
    return runtime, prompt_runner


def collect_final_payload(
    runtime: GeneDataLLMRuntime,
    query: str,
    show_trace: bool = False,
) -> Dict[str, Any]:
    """
    Consume runtime streaming events but only keep the final payload.
    No intermediate event printing.
    """
    final_payload: Optional[Dict[str, Any]] = None
    error_event: Optional[Dict[str, Any]] = None

    for event in runtime.stream_nl(
        query=query,
        user_id="cli-demo-user",
        source="interactive_cli_demo_stream",
        metadata={
            "lang": "zh",
            "mode": "interactive_cli_stream_natural_answer",
        },
        return_trace=show_trace,
        renderable_output=True,
    ):
        event_type = event.get("type")

        if event_type == "final":
            payload = event.get("payload")
            if isinstance(payload, dict):
                final_payload = payload

        elif event_type == "error":
            error_event = event

    if final_payload is not None:
        return final_payload

    if error_event is not None:
        partial = error_event.get("partial_payload")
        if isinstance(partial, dict):
            return partial

        err = error_event.get("error", {})
        raise RuntimeError(
            f"Runtime streaming failed: {err.get('type')} - {err.get('message')}"
        )

    raise RuntimeError("No final payload returned from runtime stream.")


def _safe_get(d: Any, *keys: str, default: Any = None) -> Any:
    cur = d
    for key in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(key)
        if cur is None:
            return default
    return cur


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def normalize_citations(citations: Any) -> List[Dict[str, Any]]:
    """
    Normalize citations into a stable list for prompt injection.
    """
    if not isinstance(citations, list):
        return []

    out: List[Dict[str, Any]] = []
    for i, item in enumerate(citations, start=1):
        if isinstance(item, dict):
            normalized = {
                "id": item.get("id") or item.get("citation_id") or f"C{i}",
                "title": item.get("title"),
                "text": item.get("text") or item.get("snippet") or item.get("summary"),
                "source": item.get("source") or item.get("journal") or item.get("publisher"),
                "year": item.get("year"),
                "url": item.get("url"),
                "raw": item,
            }
            out.append(normalized)
        else:
            out.append(
                {
                    "id": f"C{i}",
                    "title": None,
                    "text": str(item),
                    "source": None,
                    "year": None,
                    "url": None,
                    "raw": item,
                }
            )
    return out


def build_answer_prompts(final_payload: Dict[str, Any]) -> tuple[str, str]:
    """
    Build the system/user prompts for natural-language answer generation
    in the CLI layer, not in runtime.
    """
    query = final_payload.get("query", "")
    branch = final_payload.get("branch", "gene_data")
    intent = final_payload.get("intent", "gene_query")
    render_type = final_payload.get("render_type", "gene_result_panel")

    data = final_payload.get("data", {}) if isinstance(final_payload.get("data"), dict) else {}
    parsed_query = data.get("parsed_query")
    normalized_results = data.get("normalized_results")
    merged_view = data.get("merged_view")
    evidence_index = data.get("evidence_index")
    citation_validation = data.get("citation_validation")
    output_obj = data.get("output")
    citations = normalize_citations(data.get("citations", []))

    system_prompt = """
你是一个严谨的基因信息问答助手。
你的任务是基于给定的结构化检索结果，为用户生成自然语言回答。

硬性要求：
1. 只能依据提供的数据回答，不要编造不存在的基因信息。
2. 回答必须自然、清晰、简洁，优先直接回答用户问题。
3. 如果有证据或文献支持，请在相关句子末尾使用方括号引用，如 [C1]、[C2]。
4. 只能使用提供的 citation id，不要自创引用编号。
5. 若证据不足，必须明确说“当前结果不足以支持更强结论”。
6. 如果结果中包含别名、疾病关联、位置、证据等，请按与用户问题最相关的顺序组织。
7. 不要输出 JSON，不要解释你的推理过程，只输出最终回答文本。
8. 若引用多条证据，可写成 [C1][C2]。
9. 若没有任何 citation，可正常回答，但不要伪造引用。
10. 语言默认跟随用户问题；若用户问题是中文，则用中文回答。
""".strip()

    user_prompt_obj = {
        "task": "根据以下 gene_data runtime 结构化结果，生成最终自然语言回答。",
        "user_query": query,
        "branch": branch,
        "intent": intent,
        "render_type": render_type,
        "parsed_query": parsed_query,
        "normalized_results": normalized_results,
        "merged_view": merged_view,
        "evidence_index": evidence_index,
        "citation_validation": citation_validation,
        "output": output_obj,
        "citations": citations,
        "citation_instruction": (
            "如果使用 citations，请严格使用上面 citations 中已有的 id，"
            "例如 [C1]、[C2]。不要使用未提供的编号。"
        ),
    }

    return system_prompt, _compact_json(user_prompt_obj)


def generate_natural_answer_stream(
    prompt_runner: PromptRunner,
    final_payload: Dict[str, Any],
) -> str:
    """
    Use PromptRunner / LLMClient to generate the final natural-language response.
    Only return the merged final answer text.
    """
    system_prompt, user_prompt = build_answer_prompts(final_payload)

    chunks: List[str] = []
    for chunk in prompt_runner.run_stream(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    ):
        print(chunk, end="", flush=True)
        chunks.append(chunk)

    return "".join(chunks).strip()


def print_help() -> None:
    print("\nCommands:")
    print("  :help        Show this help")
    print("  :trace on    Include trace in runtime final payload")
    print("  :trace off   Exclude trace in runtime final payload")
    print("  exit         Quit")
    print("  quit         Quit")


def main() -> None:
    print("=" * 80)
    print("GeneDataLLMRuntime CLI Demo (Natural Language Answer + Citations)")
    print("=" * 80)
    print("Examples:")
    print("  帮我查 TP53 的别名、相关疾病和证据，聚焦乳腺癌")
    print("  请查询 BRCA1 的基础信息和疾病关联，重点看卵巢癌")
    print("  查一下 EGFR 的文献证据，重点看肺癌")
    print("Type :help for commands.\n")

    try:
        runtime, prompt_runner = build_runtime_and_llm()
        print("[INFO] Runtime initialized successfully.")
        print(f"[INFO] branch_name      = {runtime.branch_name}")
        print(f"[INFO] parse_mode       = {runtime.parse_mode}")
        print(f"[INFO] strict_llm_parse = {runtime.strict_llm_parse}")
        print(f"[INFO] pipeline_order   = {runtime.pipeline_order}")
    except Exception as exc:
        print("[FATAL] Failed to initialize runtime / llm stack.")
        print(str(exc))
        print(traceback.format_exc())
        raise

    show_trace = False

    while True:
        try:
            user_input = input("\nUser> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue

        lowered = user_input.lower()

        if lowered in {"exit", "quit"}:
            print("Bye.")
            break

        if lowered == ":help":
            print_help()
            continue

        if lowered == ":trace on":
            show_trace = True
            print("[INFO] trace enabled.")
            continue

        if lowered == ":trace off":
            show_trace = False
            print("[INFO] trace disabled.")
            continue

        try:
            final_payload = collect_final_payload(
                runtime=runtime,
                query=user_input,
                show_trace=show_trace,
            )

            print("\nAssistant>")
            _ = generate_natural_answer_stream(
                prompt_runner=prompt_runner,
                final_payload=final_payload,
            )
            print()

        except Exception as exc:
            print("\n[ERROR] CLI natural-answer generation failed.")
            print(str(exc))
            print(traceback.format_exc())


if __name__ == "__main__":
    main()