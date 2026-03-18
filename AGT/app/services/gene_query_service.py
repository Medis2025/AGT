#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
app/services/gene_query_service.py

Service layer
=============
1. build runtime + llm dependencies from bootstrap container
2. support sync query
3. support full SSE streaming:
   - runtime events
   - optional service-side final answer token streaming
   - final payload
4. restore service-side final answer processing
5. only regenerate the final answer when runtime output does not complete
   the citation closure
6. keep returned answer and data.output.{answer,response_text,final_response}
   synchronized after service finalization
7. re-run final citation validation at service layer based on the actual
   user-facing final answer
8. compact service-side LLM prompt payload to avoid context explosion

Important
---------
- This module intentionally imports from app.bootstrap / app.settings
  instead of `from app import ...` to avoid circular imports:
    app.api -> app.services -> app
- Revised design:
    * runtime/assemble_output_node remains the primary structured producer
    * service layer is the final API-facing answer finalizer
    * when runtime answer already references citations correctly, service keeps it
    * when runtime answer has citations available but does not actually use
      citation labels, service regenerates a citation-aware final answer
    * service-side regeneration uses a compact payload, not the full runtime payload
"""

from __future__ import annotations

import inspect
import json
import re
import time
import traceback
from functools import lru_cache
from typing import Any, Dict, Generator, Iterable, List, Optional, Tuple

from AGT.shared.config_loader import ConfigLoader
from AGT.shared.llm.prompt_runner import PromptRunner

from AGT.branches.gene_data.runtime.gene_data_llm_runtime import GeneDataLLMRuntime
from AGT.branches.gene_data.nodes.validate_citation_node import ValidateCitationNode

from app.bootstrap import bootstrap
from app.settings import get_settings


DEBUG_PREFIX = "[DEBUG][gene_query_service]"


# ============================================================================
# Debug helpers
# ============================================================================

def _debug_enabled() -> bool:
    settings = get_settings()
    return bool(getattr(settings, "DEBUG", True))


def _debug_print(*args: Any) -> None:
    if _debug_enabled():
        print(*args, flush=True)


def _debug_block(title: str) -> None:
    if _debug_enabled():
        print("\n" + "=" * 80, flush=True)
        print(f"{DEBUG_PREFIX} {title}", flush=True)
        print("=" * 80, flush=True)


# ============================================================================
# Prompt runner bootstrap
# ============================================================================

def _build_real_prompt_runner(llm_client: Any) -> PromptRunner:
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


# ============================================================================
# Bootstrap container / runtime getters
# ============================================================================

@lru_cache(maxsize=1)
def _get_app_container() -> Dict[str, Any]:
    settings = get_settings()
    return bootstrap(project_root=getattr(settings, "PROJECT_ROOT", None))


def _runtime_supports_nl(runtime: Any) -> bool:
    return (
        runtime is not None
        and hasattr(runtime, "run_nl")
        and callable(getattr(runtime, "run_nl"))
        and hasattr(runtime, "stream_nl")
        and callable(getattr(runtime, "stream_nl"))
    )


def _ensure_runtime_cfg(config: Dict[str, Any]) -> Dict[str, Any]:
    runtime_cfg = config.setdefault("runtime", {})
    runtime_cfg["parse_mode"] = "llm"
    runtime_cfg["strict_llm_parse"] = True
    runtime_cfg["return_renderable_output_by_default"] = True
    runtime_cfg["debug"] = _debug_enabled()
    return runtime_cfg


@lru_cache(maxsize=1)
def _get_runtime_and_prompt_runner() -> Tuple[GeneDataLLMRuntime, PromptRunner]:
    """
    Preferred path:
    - load everything from bootstrap container

    Fallback path:
    - if bootstrap still returns old runtime without run_nl/stream_nl,
      build a GeneDataLLMRuntime here using bootstrap dependencies
    """
    app_container = _get_app_container()

    config = app_container.get("config")
    llm_client = app_container.get("llm_client")
    gene_api_client = (
        app_container.get("gene_api_client")
        or app_container.get("api_client")
    )
    runtime = app_container.get("runtime")

    if not isinstance(config, dict) or not config:
        raise RuntimeError("bootstrap returned invalid config.")

    if llm_client is None:
        raise RuntimeError("bootstrap returned no llm_client.")

    if gene_api_client is None:
        raise RuntimeError("bootstrap returned no gene_api_client.")

    prompt_runner = _build_real_prompt_runner(llm_client)

    if _runtime_supports_nl(runtime):
        return runtime, prompt_runner

    _debug_block("BOOTSTRAP runtime lacks run_nl/stream_nl; rebuilding GeneDataLLMRuntime")

    settings = get_settings()
    project_root = getattr(settings, "PROJECT_ROOT", None)

    config_loader = ConfigLoader(project_root=project_root)
    _ensure_runtime_cfg(config)

    llm_runtime = GeneDataLLMRuntime(
        config_loader=config_loader,
        config=config,
        llm_client=llm_client,
        prompt_runner=prompt_runner,
        api_client=gene_api_client,
    )
    return llm_runtime, prompt_runner


# ============================================================================
# JSON / SSE helpers
# ============================================================================

def _compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _sse_event(event: str, data: Any, event_id: Optional[str] = None) -> str:
    payload = data if isinstance(data, str) else _json_dumps(data)
    lines: List[str] = []

    if event_id is not None:
        lines.append(f"id: {event_id}")

    lines.append(f"event: {event}")

    for line in payload.splitlines():
        lines.append(f"data: {line}")

    lines.append("")
    lines.append("")
    return "\n".join(lines)


# ============================================================================
# Final answer control
# ============================================================================

def _service_final_answer_enabled(explicit_flag: Optional[bool] = None) -> bool:
    """
    Restored service-side final answer processing.

    Priority:
    1. explicit flag from function args
    2. settings.GENE_QUERY_SERVICE_FINALIZE_ANSWER
    3. default True
    """
    if explicit_flag is not None:
        return bool(explicit_flag)

    settings = get_settings()
    return bool(getattr(settings, "GENE_QUERY_SERVICE_FINALIZE_ANSWER", True))


# ============================================================================
# Small text / compaction helpers
# ============================================================================

def _truncate_text(text: Any, max_chars: int = 400) -> Optional[str]:
    if not isinstance(text, str):
        return None
    text = text.strip()
    if not text:
        return None
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + " ..."


def _safe_preview_value(value: Any, max_chars: int = 200) -> Any:
    if isinstance(value, str):
        return _truncate_text(value, max_chars)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _truncate_text(str(value), max_chars)


def _compact_item_dict(item: Dict[str, Any], max_fields: int = 8, max_chars: int = 180) -> Dict[str, Any]:
    """
    Keep a small preview of one evidence/result item.
    """
    preferred_keys = [
        "gene",
        "query_gene",
        "matched_symbol",
        "disease_name",
        "title",
        "pmid",
        "pub_year",
        "inheritance",
        "evidence_level",
        "source_name",
        "curie",
        "hpo_id",
        "name",
        "drug_name",
        "drug_cname",
        "assembly",
        "location",
        "chromosome",
        "start",
        "end",
        "pLI",
        "lof_z",
        "haploinsufficiency_score",
        "summary",
        "abstract",
        "snippet",
        "panel_name",
        "phenotypes",
    ]

    out: Dict[str, Any] = {}
    used = 0

    for key in preferred_keys:
        if key not in item:
            continue
        value = item.get(key)

        if isinstance(value, list):
            value = [_safe_preview_value(v, max_chars) for v in value[:3]]
        elif isinstance(value, dict):
            value = {
                str(k): _safe_preview_value(v, max_chars)
                for k, v in list(value.items())[:4]
            }
        else:
            value = _safe_preview_value(value, max_chars)

        if value in (None, "", [], {}):
            continue

        out[key] = value
        used += 1
        if used >= max_fields:
            break

    if not out:
        for key, value in list(item.items())[:max_fields]:
            if isinstance(value, list):
                value = [_safe_preview_value(v, max_chars) for v in value[:3]]
            elif isinstance(value, dict):
                value = {
                    str(k): _safe_preview_value(v, max_chars)
                    for k, v in list(value.items())[:4]
                }
            else:
                value = _safe_preview_value(value, max_chars)

            if value in (None, "", [], {}):
                continue
            out[str(key)] = value

    return out


def _compact_citations(citations: Any, limit: int = 8) -> List[Dict[str, Any]]:
    if not isinstance(citations, list):
        return []

    out: List[Dict[str, Any]] = []

    for i, item in enumerate(citations, start=1):
        if not isinstance(item, dict):
            continue

        label = (
            item.get("label")
            or item.get("citation_label")
            or item.get("id")
            or item.get("citation_id")
            or f"[C{i}]"
        )
        if isinstance(label, str) and not label.startswith("["):
            if re.fullmatch(r"C\d+", label.strip()):
                label = f"[{label.strip()}]"

        out.append(
            {
                "label": label,
                "title": _truncate_text(item.get("title"), 200),
                "snippet": _truncate_text(
                    item.get("snippet") or item.get("summary") or item.get("text"),
                    320,
                ),
                "endpoint_name": item.get("endpoint_name") or item.get("endpoint"),
                "evidence_id": item.get("evidence_id"),
                "source_type": item.get("source_type"),
                "year": item.get("year"),
            }
        )

        if len(out) >= limit:
            break

    return out


def _compact_normalized_results(results: Any, limit: int = 6) -> List[Dict[str, Any]]:
    if not isinstance(results, list):
        return []

    out: List[Dict[str, Any]] = []

    for item in results:
        if not isinstance(item, dict):
            continue

        compact_item: Dict[str, Any] = {
            "endpoint": item.get("endpoint"),
            "category": item.get("category"),
            "count": item.get("count"),
            "summary": _truncate_text(item.get("summary"), 320),
            "highlights": (item.get("highlights") or [])[:4],
        }

        raw_items = item.get("items")
        if isinstance(raw_items, list) and raw_items:
            compact_item["items_preview"] = [
                _compact_item_dict(x, max_fields=6, max_chars=140)
                for x in raw_items[:2]
                if isinstance(x, dict)
            ]

        groups = item.get("groups")
        if isinstance(groups, dict) and groups:
            compact_item["group_keys"] = list(groups.keys())[:6]

        stats = item.get("stats")
        if isinstance(stats, dict) and stats:
            compact_item["stats"] = {
                str(k): _safe_preview_value(v, 120)
                for k, v in list(stats.items())[:6]
            }

        out.append(compact_item)

        if len(out) >= limit:
            break

    return out


def _compact_merged_view(merged_view: Any) -> Dict[str, Any]:
    if not isinstance(merged_view, dict):
        return {}

    return {
        "entity_focus": merged_view.get("entity_focus"),
        "categories": (merged_view.get("categories") or [])[:10],
        "summaries": (merged_view.get("summaries") or [])[:6],
        "highlights": (merged_view.get("highlights") or [])[:10],
        "counts": merged_view.get("counts") or {},
        "groups": {
            str(k): (
                list(v.keys())[:6] if isinstance(v, dict)
                else (v[:4] if isinstance(v, list) else _safe_preview_value(v, 120))
            )
            for k, v in list((merged_view.get("groups") or {}).items())[:6]
        },
    }


def _build_compact_final_payload(final_payload: Dict[str, Any]) -> Dict[str, Any]:
    data = final_payload.get("data", {}) if isinstance(final_payload.get("data"), dict) else {}
    output_obj = data.get("output", {}) if isinstance(data.get("output"), dict) else {}
    merged_view = data.get("merged_view", {}) if isinstance(data.get("merged_view"), dict) else {}
    citation_validation = data.get("citation_validation", {}) if isinstance(data.get("citation_validation"), dict) else {}

    compact = {
        "query": final_payload.get("query"),
        "branch": final_payload.get("branch"),
        "intent": final_payload.get("intent"),
        "render_type": final_payload.get("render_type"),
        "runtime_answer": _truncate_text(final_payload.get("answer"), 1200),
        "runtime_output": {
            "answer": _truncate_text(output_obj.get("answer"), 900),
            "response_text": _truncate_text(output_obj.get("response_text"), 900),
            "final_response": _truncate_text(output_obj.get("final_response"), 900),
            "draft_answer": _truncate_text(output_obj.get("draft_answer"), 900),
        },
        "merged_view": _compact_merged_view(merged_view),
        "normalized_results": _compact_normalized_results(data.get("normalized_results"), limit=6),
        "citations": _compact_citations(data.get("citations"), limit=8),
        "citation_validation_summary": (
            citation_validation.get("summary", {})
            if isinstance(citation_validation.get("summary"), dict)
            else {}
        ),
    }

    return compact


def _normalize_citations_for_prompt(citations: Any) -> List[Dict[str, Any]]:
    """
    Normalize citations only for LLM prompting.
    Do NOT use this normalized list for validation, because it may lose
    original fields such as label / evidence_id.
    """
    if not isinstance(citations, list):
        return []

    out: List[Dict[str, Any]] = []
    for i, item in enumerate(citations, start=1):
        if isinstance(item, dict):
            citation_id = (
                item.get("label")
                or item.get("citation_label")
                or item.get("id")
                or item.get("citation_id")
                or f"[C{i}]"
            )
            if isinstance(citation_id, str) and not citation_id.startswith("["):
                if re.fullmatch(r"C\d+", citation_id.strip()):
                    citation_id = f"[{citation_id.strip()}]"

            out.append(
                {
                    "id": citation_id,
                    "title": item.get("title"),
                    "text": item.get("text") or item.get("snippet") or item.get("summary"),
                    "source": item.get("source") or item.get("journal") or item.get("publisher"),
                    "year": item.get("year"),
                    "url": item.get("url"),
                    "endpoint_name": item.get("endpoint_name") or item.get("endpoint"),
                    "evidence_id": item.get("evidence_id"),
                }
            )
        else:
            out.append(
                {
                    "id": f"[C{i}]",
                    "title": None,
                    "text": str(item),
                    "source": None,
                    "year": None,
                    "url": None,
                    "endpoint_name": None,
                    "evidence_id": None,
                }
            )
    return out


def _build_answer_prompts(final_payload: Dict[str, Any]) -> tuple[str, str]:
    compact_payload = _build_compact_final_payload(final_payload)

    citations = _normalize_citations_for_prompt(compact_payload.get("citations", []))

    system_prompt = """
你是一个严谨的基因信息问答助手。
你的任务是基于给定的压缩结构化检索结果，为用户生成最终自然语言回答。

硬性要求：
1. 只能依据提供的数据回答，不要编造。
2. 回答自然、清晰、简洁，优先直接回答用户问题。
3. 只要回答中使用了有证据支持的事实，就必须在对应句子末尾加入提供的 citation label，例如 [C1]、[C2]。
4. 如果提供了 citations，最终回答至少要实际引用 1 个 citation label。
5. 如果回答包含多个核心事实，尽量给核心事实分别加 citation。
6. 只能使用提供的 citation id / label，不要创造新的引用。
7. 若证据不足，必须明确说明。
8. 不要输出 JSON，不要展示推理过程，只输出最终回答文本。
9. 用户问题是中文时，请用中文回答。
10. 不要把“根据结构化结果”这类系统措辞写进答案。
11. 输入是压缩摘要，不要求穷尽所有事实；请优先回答最核心、最可靠、与用户问题最相关的信息。
""".strip()

    user_prompt_obj = {
        "task": "根据以下 gene_data runtime 压缩结构化结果，生成最终自然语言回答，并完成 citation 闭环。",
        "user_query": compact_payload.get("query", ""),
        "branch": compact_payload.get("branch", "gene_data"),
        "intent": compact_payload.get("intent", "gene_query"),
        "render_type": compact_payload.get("render_type", "gene_result_panel"),
        "runtime_answer": compact_payload.get("runtime_answer"),
        "runtime_output": compact_payload.get("runtime_output"),
        "merged_view": compact_payload.get("merged_view"),
        "normalized_results": compact_payload.get("normalized_results"),
        "citations": citations,
        "citation_validation_summary": compact_payload.get("citation_validation_summary"),
    }

    prompt_text = _compact_json(user_prompt_obj)

    _debug_block("SERVICE COMPACT PROMPT PAYLOAD")
    _debug_print(f"{DEBUG_PREFIX} compact prompt chars = {len(prompt_text)}")
    _debug_print(prompt_text[:4000] + ("\n...<truncated debug preview>..." if len(prompt_text) > 4000 else ""))

    return system_prompt, prompt_text


def _run_prompt_runner_text(
    prompt_runner: PromptRunner,
    *,
    system_prompt: str,
    user_prompt: str,
) -> str:
    if hasattr(prompt_runner, "run_text") and callable(getattr(prompt_runner, "run_text")):
        return prompt_runner.run_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        ).strip()

    if hasattr(prompt_runner, "run") and callable(getattr(prompt_runner, "run")):
        raw = prompt_runner.run(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return str(raw).strip()

    raise RuntimeError("PromptRunner has no compatible text method.")


def _generate_natural_answer(prompt_runner: PromptRunner, final_payload: Dict[str, Any]) -> str:
    system_prompt, user_prompt = _build_answer_prompts(final_payload)
    return _run_prompt_runner_text(
        prompt_runner,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )


def _generate_natural_answer_stream(
    prompt_runner: PromptRunner,
    final_payload: Dict[str, Any],
) -> Iterable[str]:
    system_prompt, user_prompt = _build_answer_prompts(final_payload)

    if hasattr(prompt_runner, "run_stream") and callable(getattr(prompt_runner, "run_stream")):
        yield from prompt_runner.run_stream(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return

    text = _run_prompt_runner_text(
        prompt_runner,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )
    if text:
        yield text


# ============================================================================
# Payload extraction / mutation helpers
# ============================================================================

def _ensure_data_output_dicts(final_payload: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if not isinstance(final_payload, dict):
        raise RuntimeError("final_payload must be a dict.")

    data_obj = final_payload.get("data")
    if not isinstance(data_obj, dict):
        data_obj = {}
        final_payload["data"] = data_obj

    output_obj = data_obj.get("output")
    if not isinstance(output_obj, dict):
        output_obj = {}
        data_obj["output"] = output_obj

    return data_obj, output_obj


def _extract_runtime_answer(final_payload: Dict[str, Any]) -> Optional[str]:
    """
    Prefer the runtime-produced answer hierarchy.
    """
    if not isinstance(final_payload, dict):
        return None

    top_answer = final_payload.get("answer")
    if isinstance(top_answer, str) and top_answer.strip():
        return top_answer.strip()

    data_obj = final_payload.get("data", {})
    if not isinstance(data_obj, dict):
        return None

    output_obj = data_obj.get("output", {})
    if not isinstance(output_obj, dict):
        return None

    for key in ["final_response", "response_text", "answer", "draft_answer", "message"]:
        value = output_obj.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    return None


def _extract_raw_citations_for_validation(final_payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    data_obj = final_payload.get("data", {})
    output_obj = data_obj.get("output", {}) if isinstance(data_obj, dict) else {}

    candidates = [
        data_obj.get("citations") if isinstance(data_obj, dict) else None,
        output_obj.get("citations") if isinstance(output_obj, dict) else None,
    ]

    for value in candidates:
        if isinstance(value, list):
            return [x for x in value if isinstance(x, dict)]

    return []


def _extract_evidence_index_for_validation(final_payload: Dict[str, Any]) -> Any:
    data_obj = final_payload.get("data", {})
    output_obj = data_obj.get("output", {}) if isinstance(data_obj, dict) else {}

    if isinstance(data_obj, dict) and data_obj.get("evidence_index") is not None:
        return data_obj.get("evidence_index")

    if isinstance(output_obj, dict) and output_obj.get("evidence_index") is not None:
        return output_obj.get("evidence_index")

    return None


def _extract_text_sources_for_service_validation(final_payload: Dict[str, Any]) -> Tuple[Optional[str], Dict[str, str]]:
    data_obj = final_payload.get("data", {})
    output_obj = data_obj.get("output", {}) if isinstance(data_obj, dict) else {}

    text_sources: Dict[str, str] = {}

    if isinstance(final_payload.get("answer"), str) and final_payload["answer"].strip():
        text_sources["answer"] = final_payload["answer"].strip()

    if isinstance(output_obj, dict):
        for key in ["answer", "response_text", "final_response", "draft_answer"]:
            value = output_obj.get(key)
            if isinstance(value, str) and value.strip():
                text_sources[key] = value.strip()

    answer = None
    for key in ["final_response", "response_text", "answer", "draft_answer"]:
        value = text_sources.get(key)
        if isinstance(value, str) and value.strip():
            answer = value.strip()
            break

    if answer is None:
        top_answer = final_payload.get("answer")
        if isinstance(top_answer, str) and top_answer.strip():
            answer = top_answer.strip()

    return answer, text_sources


def _revalidate_final_payload_citations(final_payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Final citation validation based on the actual user-facing answer.
    """
    validator = ValidateCitationNode(config={"write_to_output": True})
    citations = _extract_raw_citations_for_validation(final_payload)
    evidence_index = _extract_evidence_index_for_validation(final_payload)
    answer, text_sources = _extract_text_sources_for_service_validation(final_payload)

    report = validator._build_validation_report(
        citations=citations,
        evidence_index=evidence_index,
        answer=answer,
        text_sources=text_sources,
    )

    data_obj, output_obj = _ensure_data_output_dicts(final_payload)
    data_obj["citation_validation"] = report
    output_obj["citation_validation"] = report

    return report


def _sync_answer_into_payload(
    final_payload: Dict[str, Any],
    answer_text: Optional[str],
    *,
    overwrite_final_response: bool = True,
) -> None:
    """
    Service finalizer owns the final answer fields.
    """
    if not isinstance(final_payload, dict):
        return

    final_payload["answer"] = answer_text

    data_obj, output_obj = _ensure_data_output_dicts(final_payload)

    output_obj["answer"] = answer_text
    output_obj["response_text"] = answer_text

    if overwrite_final_response or not output_obj.get("final_response"):
        output_obj["final_response"] = answer_text

    data_obj["output"] = output_obj


def _build_response_payload(
    *,
    final_payload: Dict[str, Any],
    query: str,
    answer_text: Optional[str],
) -> Dict[str, Any]:
    return {
        "success": bool(final_payload.get("success", True)),
        "branch": str(final_payload.get("branch", "gene_data")),
        "query": str(final_payload.get("query", query)),
        "answer": answer_text,
        "data": final_payload.get("data", {}),
        "runtime_meta": final_payload.get("runtime_meta", {}),
        "errors": final_payload.get("errors", []),
        "trace": final_payload.get("trace"),
    }


# ============================================================================
# Citation-aware decision logic
# ============================================================================

def _extract_runtime_validation_summary(final_payload: Dict[str, Any]) -> Dict[str, Any]:
    data_obj = final_payload.get("data", {})
    if not isinstance(data_obj, dict):
        return {}

    validation = data_obj.get("citation_validation")
    if not isinstance(validation, dict):
        return {}

    summary = validation.get("summary")
    if isinstance(summary, dict):
        return summary

    return {}


def _answer_has_citation_labels(answer: Optional[str], citations: List[Dict[str, Any]]) -> bool:
    if not isinstance(answer, str) or not answer.strip():
        return False

    labels: List[str] = []
    for item in citations or []:
        if not isinstance(item, dict):
            continue
        label = item.get("label") or item.get("citation_label") or item.get("id")
        if isinstance(label, str) and label.strip():
            labels.append(label.strip())

    if not labels:
        return False

    return any(label in answer for label in labels)


def _should_service_regenerate_answer(final_payload: Dict[str, Any]) -> bool:
    """
    Only regenerate when runtime citation closure is not finished.

    Regenerate if:
    - citations exist
    - and runtime answer is empty, or
    - runtime validator says referenced_labels_count == 0, or
    - runtime answer text does not actually contain known citation labels
    """
    data_obj = final_payload.get("data", {})
    if not isinstance(data_obj, dict):
        return False

    citations = data_obj.get("citations", [])
    citations = [x for x in citations if isinstance(x, dict)] if isinstance(citations, list) else []

    if not citations:
        return False

    answer = _extract_runtime_answer(final_payload)
    if not isinstance(answer, str) or not answer.strip():
        return True

    summary = _extract_runtime_validation_summary(final_payload)
    citations_count = int(summary.get("citations_count", 0) or 0)
    referenced_labels_count = int(summary.get("referenced_labels_count", 0) or 0)

    if citations_count > 0 and referenced_labels_count == 0:
        return True

    if not _answer_has_citation_labels(answer, citations):
        return True

    return False


# ============================================================================
# Debug printers
# ============================================================================

def _debug_runtime_payload(final_payload: Dict[str, Any], label: str) -> None:
    _debug_block(label)

    _debug_print(f"{DEBUG_PREFIX} final_payload.keys = {list(final_payload.keys())}")

    _debug_print(f"\n{DEBUG_PREFIX} final_payload['answer'] =")
    _debug_print(repr(final_payload.get("answer")))

    data_obj = final_payload.get("data", {})
    if not isinstance(data_obj, dict):
        _debug_print(f"\n{DEBUG_PREFIX} data is not dict: {type(data_obj).__name__}")
        return

    output_obj = data_obj.get("output", {})
    citation_validation = data_obj.get("citation_validation", {})

    if isinstance(output_obj, dict):
        _debug_print(f"\n{DEBUG_PREFIX} data.output.keys = {list(output_obj.keys())}")

        _debug_print(f"\n{DEBUG_PREFIX} runtime output.answer =")
        _debug_print(repr(output_obj.get("answer")))

        _debug_print(f"\n{DEBUG_PREFIX} runtime output.response_text =")
        _debug_print(repr(output_obj.get("response_text")))

        _debug_print(f"\n{DEBUG_PREFIX} runtime output.final_response =")
        _debug_print(repr(output_obj.get("final_response")))

        _debug_print(f"\n{DEBUG_PREFIX} runtime output.draft_answer =")
        _debug_print(repr(output_obj.get("draft_answer")))
    else:
        _debug_print(f"\n{DEBUG_PREFIX} data.output is not dict: {type(output_obj).__name__}")

    _debug_print(f"\n{DEBUG_PREFIX} runtime citation_validation =")
    try:
        _debug_print(json.dumps(citation_validation, ensure_ascii=False, indent=2))
    except Exception:
        _debug_print(repr(citation_validation))


def _debug_service_validation(final_payload: Dict[str, Any], label: str) -> None:
    _debug_block(label)

    data_obj = final_payload.get("data", {})
    output_obj = data_obj.get("output", {}) if isinstance(data_obj, dict) else {}
    citation_validation = data_obj.get("citation_validation", {}) if isinstance(data_obj, dict) else {}

    _debug_print(f"{DEBUG_PREFIX} final answer for user =")
    _debug_print(repr(final_payload.get("answer")))

    if isinstance(output_obj, dict):
        _debug_print(f"\n{DEBUG_PREFIX} service output.answer =")
        _debug_print(repr(output_obj.get("answer")))

        _debug_print(f"\n{DEBUG_PREFIX} service output.response_text =")
        _debug_print(repr(output_obj.get("response_text")))

        _debug_print(f"\n{DEBUG_PREFIX} service output.final_response =")
        _debug_print(repr(output_obj.get("final_response")))

        _debug_print(f"\n{DEBUG_PREFIX} service output.draft_answer =")
        _debug_print(repr(output_obj.get("draft_answer")))

    _debug_print(f"\n{DEBUG_PREFIX} service citation_validation =")
    try:
        _debug_print(json.dumps(citation_validation, ensure_ascii=False, indent=2))
    except Exception:
        _debug_print(repr(citation_validation))


# ============================================================================
# Main sync API
# ============================================================================

def query_gene_once(
    query: str,
    return_trace: bool = False,
    natural_answer: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Sync query entry.

    Restored service final answer behavior:
    - runtime is the structured producer
    - service checks whether runtime answer completed citation closure
    - if not, service generates a citation-aware final answer
    - final answer is synced back into payload
    - final citation validation runs on the actual returned answer
    """
    runtime, prompt_runner = _get_runtime_and_prompt_runner()

    final_payload = runtime.run_nl(
        query=query,
        user_id="api-user",
        source="fastapi-gene-query",
        metadata={"lang": "zh", "mode": "api"},
        return_state=False,
        return_trace=return_trace,
        renderable_output=True,
    )

    if not isinstance(final_payload, dict):
        raise RuntimeError("Runtime result must be a dict for API response.")

    _debug_runtime_payload(final_payload, "AFTER runtime.run_nl()")

    answer = _extract_runtime_answer(final_payload)
    _debug_print(f"\n{DEBUG_PREFIX} answer from runtime =")
    _debug_print(repr(answer))

    do_service_finalize = _service_final_answer_enabled(natural_answer)
    regenerated = False

    if do_service_finalize:
        needs_regeneration = _should_service_regenerate_answer(final_payload)

        _debug_print(f"\n{DEBUG_PREFIX} needs service citation-aware regeneration =")
        _debug_print(repr(needs_regeneration))

        if needs_regeneration:
            try:
                regenerated_answer = _generate_natural_answer(prompt_runner, final_payload)

                _debug_print(f"\n{DEBUG_PREFIX} regenerated_answer from service layer =")
                _debug_print(repr(regenerated_answer))

                if regenerated_answer:
                    answer = regenerated_answer
                    regenerated = True
            except Exception as exc:
                _debug_print(f"\n{DEBUG_PREFIX} service regeneration failed, fallback to runtime answer")
                _debug_print(f"{DEBUG_PREFIX} error = {type(exc).__name__}: {str(exc)}")

    _sync_answer_into_payload(
        final_payload,
        answer,
        overwrite_final_response=True if do_service_finalize else regenerated,
    )

    try:
        _revalidate_final_payload_citations(final_payload)
    except Exception as exc:
        _debug_print(f"\n{DEBUG_PREFIX} service final citation validation failed")
        _debug_print(f"{DEBUG_PREFIX} error = {type(exc).__name__}: {str(exc)}")

    _debug_print(f"\n{DEBUG_PREFIX} final returned answer =")
    _debug_print(repr(answer))

    _debug_service_validation(final_payload, "AFTER service final validation")

    return _build_response_payload(
        final_payload=final_payload,
        query=query,
        answer_text=answer,
    )


# ============================================================================
# SSE API
# ============================================================================

def query_gene_sse(
    query: str,
    return_trace: bool = False,
    natural_answer: Optional[bool] = None,
) -> Generator[str, None, None]:
    """
    SSE query entry.

    Restored service final answer behavior:
    - runtime stream remains the structured/event source
    - if runtime answer already has citation closure, service returns it directly
    - otherwise service performs citation-aware final answer streaming
    """
    runtime, prompt_runner = _get_runtime_and_prompt_runner()

    stream_id = str(int(time.time() * 1000))
    final_payload: Optional[Dict[str, Any]] = None
    do_service_finalize = _service_final_answer_enabled(natural_answer)

    yield _sse_event(
        event="start",
        data={
            "success": True,
            "query": query,
            "branch": "gene_data",
            "mode": "sse",
            "service_finalize_answer": do_service_finalize,
        },
        event_id=f"{stream_id}-0",
    )

    try:
        idx = 1

        for event in runtime.stream_nl(
            query=query,
            user_id="api-user",
            source="fastapi-gene-query-sse",
            metadata={"lang": "zh", "mode": "api_sse"},
            return_trace=return_trace,
            renderable_output=True,
        ):
            event_type = event.get("type", "runtime")

            if event_type == "final":
                payload = event.get("payload")
                if isinstance(payload, dict):
                    final_payload = payload

                    _debug_runtime_payload(final_payload, "SSE runtime final payload")

                    yield _sse_event(
                        event="runtime_final",
                        data={
                            "success": bool(payload.get("success", True)),
                            "branch": payload.get("branch", "gene_data"),
                            "query": payload.get("query", query),
                        },
                        event_id=f"{stream_id}-{idx}",
                    )
                    idx += 1
                continue

            if event_type == "error":
                err = event.get("error", {})
                yield _sse_event(
                    event="error",
                    data={
                        "stage": "runtime",
                        "type": err.get("type"),
                        "message": err.get("message"),
                        "raw": event,
                    },
                    event_id=f"{stream_id}-{idx}",
                )
                idx += 1
                return

            yield _sse_event(
                event="runtime_event",
                data=event,
                event_id=f"{stream_id}-{idx}",
            )
            idx += 1

        if final_payload is None:
            raise RuntimeError("No final payload returned from runtime stream.")

        answer_text = _extract_runtime_answer(final_payload)
        _debug_print(f"\n{DEBUG_PREFIX} SSE answer from runtime =")
        _debug_print(repr(answer_text))

        regenerated = False

        needs_regeneration = (
            do_service_finalize and _should_service_regenerate_answer(final_payload)
        )

        _debug_print(f"\n{DEBUG_PREFIX} SSE needs service citation-aware regeneration =")
        _debug_print(repr(needs_regeneration))

        if needs_regeneration:
            yield _sse_event(
                event="answer_start",
                data={
                    "mode": "llm_stream",
                    "query": query,
                },
                event_id=f"{stream_id}-{idx}",
            )
            idx += 1

            answer_chunks: List[str] = []

            try:
                for chunk in _generate_natural_answer_stream(prompt_runner, final_payload):
                    if not isinstance(chunk, str):
                        chunk = str(chunk)
                    if not chunk:
                        continue
                    answer_chunks.append(chunk)
                    yield _sse_event(
                        event="answer_token",
                        data={"text": chunk},
                        event_id=f"{stream_id}-{idx}",
                    )
                    idx += 1
            except Exception as exc:
                fallback_answer = _extract_runtime_answer(final_payload) or ""
                _debug_print(f"\n{DEBUG_PREFIX} SSE regeneration failed; fallback to runtime answer")
                _debug_print(f"{DEBUG_PREFIX} error = {type(exc).__name__}: {str(exc)}")

                if fallback_answer:
                    answer_text = fallback_answer
                else:
                    yield _sse_event(
                        event="error",
                        data={
                            "stage": "answer_generation",
                            "type": exc.__class__.__name__,
                            "message": str(exc),
                        },
                        event_id=f"{stream_id}-{idx}",
                    )
                    idx += 1
                    return

            merged_answer = "".join(answer_chunks).strip()
            if merged_answer:
                _debug_print(f"\n{DEBUG_PREFIX} SSE regenerated merged_answer =")
                _debug_print(repr(merged_answer))
                answer_text = merged_answer
                regenerated = True

        yield _sse_event(
            event="answer_done",
            data={"answer": answer_text or ""},
            event_id=f"{stream_id}-{idx}",
        )
        idx += 1

        _sync_answer_into_payload(
            final_payload,
            answer_text,
            overwrite_final_response=True if do_service_finalize else regenerated,
        )

        try:
            _revalidate_final_payload_citations(final_payload)
        except Exception as exc:
            _debug_print(f"\n{DEBUG_PREFIX} SSE service final citation validation failed")
            _debug_print(f"{DEBUG_PREFIX} error = {type(exc).__name__}: {str(exc)}")

        _debug_print(f"\n{DEBUG_PREFIX} SSE final returned answer =")
        _debug_print(repr(answer_text))

        _debug_service_validation(final_payload, "SSE AFTER service final validation")

        response_payload = _build_response_payload(
            final_payload=final_payload,
            query=query,
            answer_text=answer_text,
        )

        yield _sse_event(
            event="final",
            data=response_payload,
            event_id=f"{stream_id}-{idx}",
        )
        idx += 1

        yield _sse_event(
            event="done",
            data={"success": True},
            event_id=f"{stream_id}-{idx}",
        )

    except Exception as exc:
        yield _sse_event(
            event="error",
            data={
                "stage": "service",
                "type": exc.__class__.__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
            event_id=f"{stream_id}-fatal",
        )
        yield _sse_event(
            event="done",
            data={"success": False},
            event_id=f"{stream_id}-end",
        )