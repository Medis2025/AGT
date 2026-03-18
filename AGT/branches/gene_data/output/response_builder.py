#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Gene Data Response Builder

response_builder.py
===================

职责
----
1. 为 gene_data branch 提供统一的最终输出构造器
2. 完全适配：
   - GeneDataLLMRuntime 的 renderable output 提取逻辑
   - AssembleOutputNode 的 structured output trail
3. 统一生成：
   - success / message / answer / response_text
   - data / meta / errors
   - draft_answer / final_response
   - citations / evidence_index / view_model（可选，占位兼容）
4. 保持 rule-first 风格，同时兼容后续 LLM compose / citation 扩展

设计原则
--------
- 不依赖具体 node 执行，只处理已给定的结构化输入
- 输入尽量宽容，输出尽量稳定
- 不强制要求 citations / evidence_index 已经存在
- 与当前 assemble_output_node.py 风格保持一致
- 兼容 legacy / revised assemble_output_node 的多种调用方式
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any, Dict, List, Optional


# ----------------------------------------------------------------------
# Generic helpers
# ----------------------------------------------------------------------
def _to_dict(obj: Any) -> Any:
    """
    Convert object into dict / primitive as best effort.
    """
    if obj is None:
        return None

    if isinstance(obj, dict):
        return obj

    if isinstance(obj, (list, tuple)):
        return [_to_dict(x) for x in obj]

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
                k: _to_dict(v)
                for k, v in vars(obj).items()
                if not k.startswith("_")
            }
        except Exception:
            pass

    return obj


def _safe_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _is_empty_value(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _count_data_items(data: Any) -> int:
    """
    Count final data items in a stable way.
    """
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


def _extract_intent(
    parsed_query_dict: Optional[Dict[str, Any]] = None,
    semantic_dict: Optional[Dict[str, Any]] = None,
) -> Any:
    """
    Extract best-effort intent from parsed_query / semantic.
    """
    parsed_query_dict = parsed_query_dict or {}
    semantic_dict = semantic_dict or {}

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
    parsed_query_dict: Optional[Dict[str, Any]] = None,
    final_data: Any = None,
) -> Optional[str]:
    """
    Best-effort gene name extraction for answer generation.
    """
    parsed_query_dict = parsed_query_dict or {}

    for key in ["gene", "gene_symbol", "symbol", "genename", "gene_name"]:
        value = parsed_query_dict.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    source = _to_dict(final_data)

    if isinstance(source, list):
        for item in source:
            item = _to_dict(item) or {}
            for key in ["gene", "gene_symbol", "symbol", "genename", "gene_name"]:
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()

    if isinstance(source, dict):
        for key in ["gene", "gene_symbol", "symbol", "genename", "gene_name"]:
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

        items = source.get("items")
        if isinstance(items, list):
            for item in items:
                item = _to_dict(item) or {}
                for key in ["gene", "gene_symbol", "symbol", "genename", "gene_name"]:
                    value = item.get(key)
                    if isinstance(value, str) and value.strip():
                        return value.strip()

    return None


def _normalize_final_data(
    *,
    final_data: Any = None,
    data: Any = None,
    normalized_results: Any = None,
) -> Any:
    """
    Unify multiple caller-side names into a single final_data payload.
    """
    if final_data is not None:
        return _to_dict(final_data)

    if data is not None:
        return _to_dict(data)

    if normalized_results is not None:
        return _to_dict(normalized_results)

    return None


def _normalize_request_dict(
    request_dict: Optional[Dict[str, Any]] = None,
    user_query: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Normalize request payload and backfill query from user_query if needed.
    """
    request_dict = _to_dict(request_dict) or {}

    if user_query and not request_dict.get("query"):
        request_dict["query"] = user_query

    return request_dict


def _count_evidence_items(evidence_index: Any) -> int:
    """
    Count evidence items from evidence_index-like payload.
    """
    evidence_index = _to_dict(evidence_index)

    if evidence_index is None:
        return 0

    if isinstance(evidence_index, list):
        return len(evidence_index)

    if isinstance(evidence_index, dict):
        items = evidence_index.get("items") or evidence_index.get("evidence_items")
        if isinstance(items, list):
            return len(items)

        count = evidence_index.get("count")
        if isinstance(count, int):
            return count

        return 1 if evidence_index else 0

    return 1


# ----------------------------------------------------------------------
# Summaries / previews
# ----------------------------------------------------------------------
def _extract_alias_preview(data: Any, limit: int = 5) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    for item in _safe_list(_to_dict(data)):
        item = _to_dict(item) or {}
        if item.get("category") != "gene_alias":
            continue

        aliases = _safe_list(item.get("aliases"))
        for alias_item in aliases[:limit]:
            alias_item = _to_dict(alias_item) or {}
            out.append(
                {
                    "alias": alias_item.get("alias"),
                    "score": alias_item.get("score"),
                    "rank": alias_item.get("rank"),
                }
            )
        break

    return out


def _extract_disease_preview(data: Any, limit: int = 5) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    for item in _safe_list(_to_dict(data)):
        item = _to_dict(item) or {}
        if item.get("category") != "disease_association":
            continue

        associations = _safe_list(item.get("associations"))
        for assoc in associations[:limit]:
            assoc = _to_dict(assoc) or {}
            out.append(
                {
                    "disease_name": assoc.get("disease_name"),
                    "association_score": assoc.get("association_score"),
                    "rank": assoc.get("rank"),
                }
            )
        break

    return out


def _extract_evidence_preview(data: Any, limit: int = 5) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    for item in _safe_list(_to_dict(data)):
        item = _to_dict(item) or {}
        if item.get("category") != "evidence":
            continue

        evidence_items = _safe_list(
            item.get("evidence_items")
            or item.get("items")
            or item.get("evidence")
        )
        for ev in evidence_items[:limit]:
            ev = _to_dict(ev) or {}
            out.append(
                {
                    "title": ev.get("title"),
                    "snippet": ev.get("snippet"),
                    "year": ev.get("year"),
                    "score": ev.get("score"),
                    "rank": ev.get("rank"),
                }
            )
        break

    return out


def _extract_phenotype_preview(data: Any, limit: int = 5) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    for item in _safe_list(_to_dict(data)):
        item = _to_dict(item) or {}
        if item.get("category") != "phenotype_association":
            continue

        phenotypes = _safe_list(item.get("phenotypes") or item.get("items"))
        for ph in phenotypes[:limit]:
            ph = _to_dict(ph) or {}
            out.append(
                {
                    "phenotype_name": (
                        ph.get("phenotype_name")
                        or ph.get("name")
                        or ph.get("term")
                    ),
                    "score": ph.get("score"),
                    "rank": ph.get("rank"),
                }
            )
        break

    return out


def _extract_drug_preview(data: Any, limit: int = 5) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    for item in _safe_list(_to_dict(data)):
        item = _to_dict(item) or {}
        if item.get("category") != "drug_connection":
            continue

        drugs = _safe_list(item.get("drugs") or item.get("items"))
        for drug in drugs[:limit]:
            drug = _to_dict(drug) or {}
            out.append(
                {
                    "drug_name": drug.get("drug_name") or drug.get("name"),
                    "score": drug.get("score"),
                    "rank": drug.get("rank"),
                }
            )
        break

    return out


# ----------------------------------------------------------------------
# Answer builders
# ----------------------------------------------------------------------
def build_rule_based_answer(
    *,
    request_dict: Optional[Dict[str, Any]] = None,
    parsed_query_dict: Optional[Dict[str, Any]] = None,
    semantic_dict: Optional[Dict[str, Any]] = None,
    final_data: Any = None,
    normalized_results: Any = None,
    user_query: Optional[str] = None,
    success: bool = False,
    message: str = "",
    citations: Optional[List[Dict[str, Any]]] = None,
    evidence_index: Optional[Any] = None,
) -> Optional[str]:
    """
    Build a deterministic answer when LLM draft/final answer is unavailable.

    Compatible with both legacy and revised callers.
    """
    request_dict = _normalize_request_dict(request_dict=request_dict, user_query=user_query)
    parsed_query_dict = _to_dict(parsed_query_dict) or {}
    semantic_dict = _to_dict(semantic_dict) or {}
    citations = _safe_list(_to_dict(citations))
    evidence_index = _to_dict(evidence_index)
    final_data = _normalize_final_data(
        final_data=final_data,
        normalized_results=normalized_results,
    )

    data_count = _count_data_items(final_data)
    evidence_count = _count_evidence_items(evidence_index)

    if data_count <= 0 and evidence_count <= 0:
        if message:
            return message
        return "No structured results were available."

    gene_name = _extract_gene_name(parsed_query_dict=parsed_query_dict, final_data=final_data)
    intents = _extract_intent(parsed_query_dict=parsed_query_dict, semantic_dict=semantic_dict)
    alias_preview = _extract_alias_preview(final_data, limit=3)
    disease_preview = _extract_disease_preview(final_data, limit=3)
    evidence_preview = _extract_evidence_preview(final_data, limit=2)

    parts: List[str] = []

    if gene_name:
        parts.append(f"Retrieved structured results for {gene_name}.")
    else:
        query = request_dict.get("query")
        if isinstance(query, str) and query.strip():
            parts.append(f"Retrieved structured results for query: {query.strip()}.")
        else:
            parts.append("Retrieved structured results.")

    if intents:
        if isinstance(intents, list):
            parts.append(f"Detected intent(s): {', '.join(str(x) for x in intents)}.")
        else:
            parts.append(f"Detected intent: {intents}.")

    if data_count > 0:
        parts.append(f"Total result item(s): {data_count}.")

    if alias_preview:
        alias_text = ", ".join(
            str(x.get("alias")) for x in alias_preview if x.get("alias")
        )
        if alias_text:
            parts.append(f"Alias preview: {alias_text}.")

    if disease_preview:
        disease_text = ", ".join(
            str(x.get("disease_name")) for x in disease_preview if x.get("disease_name")
        )
        if disease_text:
            parts.append(f"Disease association preview: {disease_text}.")
        else:
            parts.append("Disease association results were returned, but key disease-name fields were incomplete.")

    if evidence_preview:
        titled = [x.get("title") for x in evidence_preview if x.get("title")]
        if titled:
            parts.append(f"Evidence preview includes: {', '.join(str(x) for x in titled)}.")
        else:
            parts.append("Evidence results were returned, but title/snippet fields were incomplete.")
    elif evidence_count > 0:
        parts.append(f"Evidence index contains {evidence_count} item(s).")

    if citations:
        parts.append(f"Attached citation item(s): {len(citations)}.")

    if not success and message:
        parts.append(f"Runtime note: {message}")

    answer = " ".join(p.strip() for p in parts if isinstance(p, str) and p.strip())
    return answer or message or None


def select_response_text(
    *,
    final_response: Optional[str] = None,
    draft_answer: Optional[str] = None,
    fallback_answer: Optional[str] = None,
) -> Optional[str]:
    """
    Choose best available user-facing response text.
    """
    for candidate in [final_response, draft_answer, fallback_answer]:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


# ----------------------------------------------------------------------
# Meta / view model builders
# ----------------------------------------------------------------------
def build_preview_bundle(final_data: Any) -> Dict[str, Any]:
    """
    Build lightweight preview bundle for demo / renderer use.
    """
    return {
        "alias_preview": _extract_alias_preview(final_data, limit=5),
        "disease_preview": _extract_disease_preview(final_data, limit=5),
        "evidence_preview": _extract_evidence_preview(final_data, limit=5),
        "phenotype_preview": _extract_phenotype_preview(final_data, limit=5),
        "drug_preview": _extract_drug_preview(final_data, limit=5),
    }


def build_view_model(
    *,
    request_dict: Optional[Dict[str, Any]] = None,
    parsed_query_dict: Optional[Dict[str, Any]] = None,
    semantic_dict: Optional[Dict[str, Any]] = None,
    final_data: Any = None,
    response_text: Optional[str] = None,
    citations: Optional[List[Dict[str, Any]]] = None,
    evidence_index: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Build lightweight render-oriented view model.
    """
    request_dict = request_dict or {}
    parsed_query_dict = parsed_query_dict or {}
    semantic_dict = semantic_dict or {}
    citations = _safe_list(citations)

    top_citation_labels = [
        x.get("label") for x in citations[:5]
        if isinstance(x, dict) and x.get("label")
    ]

    return {
        "query": request_dict.get("query"),
        "request_id": request_dict.get("request_id"),
        "gene_name": _extract_gene_name(parsed_query_dict=parsed_query_dict, final_data=final_data),
        "intent": _extract_intent(parsed_query_dict=parsed_query_dict, semantic_dict=semantic_dict),
        "response_text": response_text,
        "data_count": _count_data_items(final_data),
        "preview": build_preview_bundle(final_data),
        "citations_count": len(citations),
        "top_citation_labels": top_citation_labels,
        "evidence_count": _count_evidence_items(evidence_index),
        "has_evidence_index": not _is_empty_value(evidence_index),
    }


def build_meta_bundle(
    *,
    request_dict: Optional[Dict[str, Any]] = None,
    parsed_query_dict: Optional[Dict[str, Any]] = None,
    semantic_dict: Optional[Dict[str, Any]] = None,
    final_data: Any = None,
    plan_summary: Optional[Dict[str, Any]] = None,
    slot_summary: Optional[Dict[str, Any]] = None,
    failed_tasks: Optional[List[Dict[str, Any]]] = None,
    node_meta: Optional[Dict[str, Any]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build meta payload aligned with current assemble_output style.
    """
    request_dict = _to_dict(request_dict) or {}
    parsed_query_dict = _to_dict(parsed_query_dict) or {}
    semantic_dict = _to_dict(semantic_dict) or {}
    plan_summary = _to_dict(plan_summary) or {}
    slot_summary = _to_dict(slot_summary) or {}
    failed_tasks = _safe_list(_to_dict(failed_tasks))
    node_meta = _to_dict(node_meta) or {}
    extra_meta = _to_dict(extra_meta) or {}

    final_data = _to_dict(final_data)
    data_count = _count_data_items(final_data)

    meta = {
        "branch": "gene_data",
        "request_id": request_dict.get("request_id"),
        "request_query": request_dict.get("query"),
        "intent": _extract_intent(parsed_query_dict=parsed_query_dict, semantic_dict=semantic_dict),
        "data_count": data_count,
        "plan_summary": plan_summary,
        "slot_summary": slot_summary,
        "failed_tasks": failed_tasks,
        "node_meta": node_meta,
        "preview": build_preview_bundle(final_data),
    }

    if isinstance(extra_meta, dict) and extra_meta:
        meta.update(extra_meta)

    return meta


# ----------------------------------------------------------------------
# Final output builder
# ----------------------------------------------------------------------
def build_gene_data_output(
    *,
    success: bool,
    message: str,
    request_dict: Optional[Dict[str, Any]] = None,
    parsed_query_dict: Optional[Dict[str, Any]] = None,
    semantic_dict: Optional[Dict[str, Any]] = None,
    final_data: Any = None,
    data: Any = None,
    normalized_results: Any = None,
    plan_summary: Optional[Dict[str, Any]] = None,
    slot_summary: Optional[Dict[str, Any]] = None,
    failed_tasks: Optional[List[Dict[str, Any]]] = None,
    node_meta: Optional[Dict[str, Any]] = None,
    errors: Optional[List[Any]] = None,
    draft_answer: Optional[str] = None,
    final_response: Optional[str] = None,
    answer: Optional[str] = None,
    response_text: Optional[str] = None,
    citations: Optional[List[Dict[str, Any]]] = None,
    evidence_index: Optional[Any] = None,
    view_model: Optional[Dict[str, Any]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
    include_preview: bool = True,
) -> Dict[str, Any]:
    """
    Build final gene_data output payload.

    This function is designed to be used directly by AssembleOutputNode and
    stay fully compatible with GeneDataLLMRuntime._extract_answer_text().

    Compatible inputs
    -----------------
    - legacy:
      final_data
    - revised:
      data / normalized_results
      answer / response_text
    """
    request_dict = _to_dict(request_dict) or {}
    parsed_query_dict = _to_dict(parsed_query_dict) or {}
    semantic_dict = _to_dict(semantic_dict) or {}

    final_data = _normalize_final_data(
        final_data=final_data,
        data=data,
        normalized_results=normalized_results,
    )

    plan_summary = _to_dict(plan_summary) or {}
    slot_summary = _to_dict(slot_summary) or {}
    failed_tasks = _safe_list(_to_dict(failed_tasks))
    node_meta = _to_dict(node_meta) or {}
    errors = _safe_list(_to_dict(errors))
    citations = _safe_list(_to_dict(citations))
    evidence_index = _to_dict(evidence_index)
    extra_meta = _to_dict(extra_meta) or {}
    view_model = _to_dict(view_model) if view_model is not None else None

    fallback_answer = build_rule_based_answer(
        request_dict=request_dict,
        parsed_query_dict=parsed_query_dict,
        semantic_dict=semantic_dict,
        final_data=final_data,
        success=success,
        message=message,
        citations=citations,
        evidence_index=evidence_index,
    )

    resolved_base_answer = None
    for candidate in [response_text, answer]:
        if isinstance(candidate, str) and candidate.strip():
            resolved_base_answer = candidate.strip()
            break

    response_text_final = select_response_text(
        final_response=final_response,
        draft_answer=draft_answer,
        fallback_answer=resolved_base_answer or fallback_answer,
    )

    meta = build_meta_bundle(
        request_dict=request_dict,
        parsed_query_dict=parsed_query_dict,
        semantic_dict=semantic_dict,
        final_data=final_data,
        plan_summary=plan_summary,
        slot_summary=slot_summary,
        failed_tasks=failed_tasks,
        node_meta=node_meta,
        extra_meta=extra_meta,
    )

    if view_model is None:
        view_model = build_view_model(
            request_dict=request_dict,
            parsed_query_dict=parsed_query_dict,
            semantic_dict=semantic_dict,
            final_data=final_data,
            response_text=response_text_final,
            citations=citations,
            evidence_index=evidence_index,
        )

    output: Dict[str, Any] = {
        "success": bool(success),
        "message": message,
        "answer": response_text_final,
        "response_text": response_text_final,
        "data": final_data if final_data is not None else [],
        "meta": meta,
        "errors": errors,
    }

    if isinstance(draft_answer, str) and draft_answer.strip():
        output["draft_answer"] = draft_answer.strip()

    if isinstance(final_response, str) and final_response.strip():
        output["final_response"] = final_response.strip()

    output["citations"] = citations if citations else []

    if not _is_empty_value(evidence_index):
        output["evidence_index"] = evidence_index
    else:
        output["evidence_index"] = {}

    if view_model is not None:
        output["view_model"] = view_model

    if include_preview:
        output["preview"] = build_preview_bundle(final_data)

    return output


# ----------------------------------------------------------------------
# Local test
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 80)
    print("RESPONSE BUILDER TEST")
    print("=" * 80)

    request = {
        "request_id": "demo-request-001",
        "query": "帮我查 TP53 的别名、相关疾病和证据，聚焦乳腺癌",
    }

    parsed_query = {
        "entities": ["TP53"],
        "intents": ["alias_search", "disease_association", "evidence_search"],
        "constraints": {"focus": "breast cancer"},
    }

    final_data = [
        {
            "category": "gene_alias",
            "gene_symbol": "TP53",
            "aliases": [
                {"alias": "P53", "score": 0.98, "rank": 1},
                {"alias": "BCC7", "score": 0.95, "rank": 2},
            ],
            "count": 2,
            "success": True,
        },
        {
            "category": "disease_association",
            "gene_symbol": "TP53",
            "associations": [
                {"disease_name": "Breast cancer", "association_score": 0.91, "rank": 1},
            ],
            "count": 1,
            "success": True,
        },
        {
            "category": "evidence",
            "evidence_items": [
                {
                    "title": "TP53 and breast cancer",
                    "snippet": "TP53 mutations are common in breast cancer.",
                    "year": 2024,
                    "score": 0.88,
                    "rank": 1,
                }
            ],
            "count": 1,
            "success": True,
        },
    ]

    result = build_gene_data_output(
        success=True,
        message="Output assembled successfully. 3/3 task(s) ready, 3 item(s) in final data.",
        request_dict=request,
        parsed_query_dict=parsed_query,
        semantic_dict={},
        data=final_data,
        plan_summary={
            "total_tasks": 3,
            "ready_tasks": 3,
            "unready_tasks": 0,
        },
        slot_summary={
            "total_slot_status": 3,
            "ready_slot_tasks": 3,
            "unready_slot_tasks": 0,
            "missing_slot_details": [],
        },
        failed_tasks=[],
        node_meta={
            "fill_slots_node": {"ok": True},
            "execute_tools_node": {"ok": True},
            "normalize_results_node": {"ok": True},
            "assemble_output_node": {"ok": True},
        },
        errors=[],
        answer="Rule answer: TP53 has alias, disease, and evidence results.",
        draft_answer="Draft: TP53 is associated with breast cancer-related findings.",
        final_response="TP53 shows alias, disease-association, and evidence results with a breast-cancer focus.",
        citations=[
            {
                "citation_id": "cit_001",
                "label": "[C1]",
                "title": "TP53 and breast cancer",
            }
        ],
        evidence_index={
            "items": [
                {
                    "evidence_id": "ev_001",
                    "title": "TP53 and breast cancer",
                    "rank": 1,
                }
            ],
            "count": 1,
        },
    )

    import json
    print(json.dumps(result, ensure_ascii=False, indent=2))