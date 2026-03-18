#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Gene Data Output Schema

output_schema.py
================

定义 gene_data branch 的最终输出结构。

用途：
1. 作为 assemble_output_node / response_builder 的标准输出对象
2. 为 runtime 对外返回统一格式
3. 承接 normalized results / errors / metadata / preview / citations / evidence
4. 兼容当前 revised response_builder.py 与 assemble_output_node.py 的输出 contract

设计原则
--------
- dataclass-first
- 尽量兼容当前 dict-style output
- 允许 legacy 字段与 revised 字段并存
- 输出结构稳定、宽容、可序列化
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict, is_dataclass
from typing import Any, Dict, List, Optional


# ----------------------------------------------------------------------
# Generic helpers
# ----------------------------------------------------------------------
def _to_dict(obj: Any) -> Any:
    """
    Best-effort convert object to dict / primitive.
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


def _safe_dict(value: Any) -> Dict[str, Any]:
    value = _to_dict(value)
    if isinstance(value, dict):
        return value
    return {}


def _safe_str(value: Any) -> Optional[str]:
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return None


# ----------------------------------------------------------------------
# Message / error / trace
# ----------------------------------------------------------------------
@dataclass
class OutputMessage:
    """
    Human-readable output message block.
    """

    title: Optional[str] = None
    summary: Optional[str] = None
    details: List[str] = field(default_factory=list)

    language: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert OutputMessage to dict.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OutputMessage":
        """
        Build OutputMessage from dict.
        """
        data = _safe_dict(data)
        return cls(
            title=data.get("title"),
            summary=data.get("summary"),
            details=data.get("details", []) or [],
            language=data.get("language"),
            metadata=data.get("metadata", {}) or {},
        )


@dataclass
class OutputError:
    """
    Output-level error item exposed to caller.
    """

    error_type: str
    message: str

    code: Optional[str] = None
    step: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert OutputError to dict.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OutputError":
        """
        Build OutputError from dict.
        Compatible with both:
        - {"error_type": "...", "message": "..."}
        - {"type": "...", "message": "...", "node": "..."}
        """
        data = _safe_dict(data)
        return cls(
            error_type=data.get("error_type") or data.get("type") or "",
            message=data.get("message", ""),
            code=data.get("code"),
            step=data.get("step") or data.get("node"),
            metadata=data.get("metadata", {}) or {},
        )


@dataclass
class OutputTrace:
    """
    Output-level trace item.
    """

    step: str
    status: str

    message: Optional[str] = None
    timestamp: Optional[float] = None
    detail: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert OutputTrace to dict.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OutputTrace":
        """
        Build OutputTrace from dict.
        """
        data = _safe_dict(data)
        return cls(
            step=data.get("step", ""),
            status=data.get("status", ""),
            message=data.get("message"),
            timestamp=data.get("timestamp"),
            detail=data.get("detail", {}) or {},
        )


# ----------------------------------------------------------------------
# Data / citation / validation
# ----------------------------------------------------------------------
@dataclass
class OutputDataItem:
    """
    One normalized data item in final response.

    例如：
    - 一个 gene alias 结果块
    - 一个 disease association 结果块
    - 一个 evidence 结果块
    - 一个原始 normalized result dict
    """

    category: str
    content: Dict[str, Any] = field(default_factory=dict)

    confidence: Optional[float] = None
    rank: Optional[int] = None

    source_result_id: Optional[str] = None
    source_task_id: Optional[str] = None

    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert OutputDataItem to dict.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OutputDataItem":
        """
        Build OutputDataItem from dict.
        Compatible with both structured and loose normalized result items.
        """
        data = _safe_dict(data)

        category = data.get("category")
        if not category:
            category = data.get("type") or "data_item"

        # If content not explicitly provided, preserve remaining fields into content
        if "content" in data and isinstance(data.get("content"), dict):
            content = data.get("content", {}) or {}
        else:
            content = {
                k: v for k, v in data.items()
                if k not in {
                    "category",
                    "type",
                    "content",
                    "confidence",
                    "rank",
                    "source_result_id",
                    "source_task_id",
                    "metadata",
                }
            }

        return cls(
            category=category,
            content=content,
            confidence=data.get("confidence"),
            rank=data.get("rank"),
            source_result_id=data.get("source_result_id"),
            source_task_id=data.get("source_task_id") or data.get("task_id"),
            metadata=data.get("metadata", {}) or {},
        )


@dataclass
class CitationRecord:
    """
    Citation item exposed in final output.
    """

    citation_id: Optional[str] = None
    label: Optional[str] = None
    evidence_id: Optional[str] = None

    title: Optional[str] = None
    snippet: Optional[str] = None

    evidence_type: Optional[str] = None
    source_type: Optional[str] = None
    endpoint_name: Optional[str] = None
    tool_name: Optional[str] = None
    service_name: Optional[str] = None
    url: Optional[str] = None

    rank: Optional[int] = None
    provenance: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert CitationRecord to dict.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CitationRecord":
        """
        Build CitationRecord from dict.
        """
        data = _safe_dict(data)
        return cls(
            citation_id=data.get("citation_id"),
            label=data.get("label"),
            evidence_id=data.get("evidence_id"),
            title=data.get("title"),
            snippet=data.get("snippet"),
            evidence_type=data.get("evidence_type"),
            source_type=data.get("source_type"),
            endpoint_name=data.get("endpoint_name"),
            tool_name=data.get("tool_name"),
            service_name=data.get("service_name"),
            url=data.get("url"),
            rank=data.get("rank"),
            provenance=data.get("provenance", {}) or {},
            meta=data.get("meta", {}) or {},
        )


@dataclass
class CitationValidationReport:
    """
    Citation validation report.
    """

    ok: bool = True
    summary: Dict[str, Any] = field(default_factory=dict)
    issues: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[Dict[str, Any]] = field(default_factory=list)
    references: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert CitationValidationReport to dict.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CitationValidationReport":
        """
        Build CitationValidationReport from dict.
        """
        data = _safe_dict(data)
        return cls(
            ok=bool(data.get("ok", True)),
            summary=data.get("summary", {}) or {},
            issues=data.get("issues", []) or [],
            warnings=data.get("warnings", []) or [],
            references=data.get("references", {}) or {},
        )


# ----------------------------------------------------------------------
# Main output schema
# ----------------------------------------------------------------------
@dataclass
class GeneDataOutput:
    """
    Final output object for gene_data branch.

    Revised fields
    --------------
    - success / message / answer / response_text
    - data / meta / errors
    - draft_answer / final_response
    - citations / evidence_index / citation_validation
    - view_model / preview

    Legacy compatibility
    --------------------
    - status
    - branch_name
    - request_id
    - query
    - metadata
    - trace
    """

    # Core revised output contract
    success: bool = True
    message: Optional[str] = None

    answer: Optional[str] = None
    response_text: Optional[str] = None

    data: List[Any] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)
    errors: List[Any] = field(default_factory=list)

    # Optional enhanced answer fields
    draft_answer: Optional[str] = None
    final_response: Optional[str] = None

    # Citation / evidence related
    citations: List[CitationRecord] = field(default_factory=list)
    evidence_index: Dict[str, Any] = field(default_factory=dict)
    citation_validation: Optional[CitationValidationReport] = None

    # Render-oriented helpers
    view_model: Dict[str, Any] = field(default_factory=dict)
    preview: Dict[str, Any] = field(default_factory=dict)

    # Legacy compatibility
    status: str = "completed"
    branch_name: str = "gene_data"
    request_id: Optional[str] = None
    query: Optional[str] = None
    confidence: Optional[float] = None
    trace: List[OutputTrace] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Mutators
    # ------------------------------------------------------------------
    def add_data_item(self, item: OutputDataItem) -> None:
        """
        Add one data item into final output.
        """
        self.data.append(item)

    def add_error(self, error: OutputError) -> None:
        """
        Add one error into final output.
        """
        self.errors.append(error)
        self.success = False

    def add_trace(self, trace_item: OutputTrace) -> None:
        """
        Add one trace item into final output.
        """
        self.trace.append(trace_item)

    def add_citation(self, citation: CitationRecord) -> None:
        """
        Add one citation into final output.
        """
        self.citations.append(citation)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert GeneDataOutput to dict.

        Notes
        -----
        - Keep both revised and legacy fields
        - Preserve current response_builder / assemble_output_node contract
        """
        return {
            # Revised core
            "success": self.success,
            "message": self.message,
            "answer": self.answer,
            "response_text": self.response_text,
            "data": [
                item.to_dict() if hasattr(item, "to_dict") else _to_dict(item)
                for item in self.data
            ],
            "meta": self.meta,
            "errors": [
                item.to_dict() if hasattr(item, "to_dict") else _to_dict(item)
                for item in self.errors
            ],
            "draft_answer": self.draft_answer,
            "final_response": self.final_response,
            "citations": [
                item.to_dict() if hasattr(item, "to_dict") else _to_dict(item)
                for item in self.citations
            ],
            "evidence_index": self.evidence_index,
            "citation_validation": (
                self.citation_validation.to_dict()
                if self.citation_validation else None
            ),
            "view_model": self.view_model,
            "preview": self.preview,

            # Legacy compatibility
            "status": self.status,
            "branch_name": self.branch_name,
            "request_id": self.request_id,
            "query": self.query,
            "confidence": self.confidence,
            "trace": [item.to_dict() for item in self.trace],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GeneDataOutput":
        """
        Build GeneDataOutput from dict.
        """
        data = _safe_dict(data)

        raw_data_items = data.get("data", []) or []
        raw_errors = data.get("errors", []) or []
        raw_trace = data.get("trace", []) or []
        raw_citations = data.get("citations", []) or []

        meta = data.get("meta")
        if not isinstance(meta, dict):
            meta = {}

        metadata = data.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}

        request_id = data.get("request_id")
        if request_id is None and isinstance(meta, dict):
            request_id = meta.get("request_id")

        query = data.get("query")
        if query is None and isinstance(meta, dict):
            query = meta.get("request_query")

        raw_citation_validation = data.get("citation_validation")
        citation_validation = (
            CitationValidationReport.from_dict(raw_citation_validation)
            if isinstance(raw_citation_validation, dict)
            else None
        )

        return cls(
            # Revised core
            success=bool(data.get("success", True)),
            message=_safe_str(data.get("message")),
            answer=_safe_str(data.get("answer")),
            response_text=_safe_str(data.get("response_text")),
            data=[
                OutputDataItem.from_dict(item) if isinstance(item, dict) else item
                for item in raw_data_items
            ],
            meta=meta,
            errors=[
                OutputError.from_dict(item) if isinstance(item, dict) else item
                for item in raw_errors
            ],
            draft_answer=_safe_str(data.get("draft_answer")),
            final_response=_safe_str(data.get("final_response")),
            citations=[
                CitationRecord.from_dict(item) if isinstance(item, dict) else item
                for item in raw_citations
            ],
            evidence_index=_safe_dict(data.get("evidence_index")),
            citation_validation=citation_validation,
            view_model=_safe_dict(data.get("view_model")),
            preview=_safe_dict(data.get("preview")),

            # Legacy compatibility
            status=data.get("status", "completed"),
            branch_name=data.get("branch_name", "gene_data"),
            request_id=request_id,
            query=query,
            confidence=data.get("confidence"),
            trace=[
                OutputTrace.from_dict(item)
                for item in raw_trace
                if isinstance(item, dict)
            ],
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # Convenience constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_response_builder_dict(cls, data: Dict[str, Any]) -> "GeneDataOutput":
        """
        Explicit constructor for response_builder output payloads.
        """
        return cls.from_dict(data)

    def get_best_response_text(self) -> Optional[str]:
        """
        Return best available user-facing text.
        """
        for candidate in [
            self.final_response,
            self.response_text,
            self.answer,
            self.draft_answer,
        ]:
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
        return None


# ----------------------------------------------------------------------
# Local test
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 80)
    print("GeneDataOutput Schema Test")
    print("=" * 80)

    sample_output_dict = {
        "success": True,
        "message": "Output assembled successfully. 2/2 task(s) ready, 2 item(s) in final data.",
        "answer": "TP53 shows alias and disease-association findings [C1].",
        "response_text": "TP53 shows alias and disease-association findings [C1].",
        "draft_answer": "Draft: TP53 has structured results.",
        "final_response": "TP53 shows alias and disease-association findings [C1].",
        "data": [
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
                    {
                        "disease_name": "Breast cancer",
                        "association_score": 0.91,
                        "rank": 1,
                    }
                ],
                "count": 1,
                "success": True,
            },
        ],
        "meta": {
            "branch": "gene_data",
            "request_id": "req_001",
            "request_query": "查 TP53 的别名和疾病关联",
            "intent": ["alias_search", "disease_association"],
            "data_count": 2,
            "preview": {
                "alias_preview": [{"alias": "P53", "score": 0.98, "rank": 1}],
                "disease_preview": [{"disease_name": "Breast cancer", "association_score": 0.91, "rank": 1}],
            },
        },
        "errors": [],
        "citations": [
            {
                "citation_id": "cit_001",
                "label": "[C1]",
                "evidence_id": "ev_001",
                "title": "TP53 and breast cancer",
                "snippet": "TP53 mutations are common in breast cancer.",
            }
        ],
        "evidence_index": {
            "items": [
                {
                    "evidence_id": "ev_001",
                    "title": "TP53 and breast cancer",
                    "rank": 1,
                }
            ],
            "count": 1,
        },
        "citation_validation": {
            "ok": True,
            "summary": {
                "citations_count": 1,
                "referenced_labels_count": 1,
            },
            "issues": [],
            "warnings": [],
            "references": {
                "available_labels": ["[C1]"],
                "referenced_labels": ["[C1]"],
            },
        },
        "view_model": {
            "gene_name": "TP53",
            "citations_count": 1,
            "evidence_count": 1,
        },
        "preview": {
            "alias_preview": [{"alias": "P53", "score": 0.98, "rank": 1}],
            "disease_preview": [{"disease_name": "Breast cancer", "association_score": 0.91, "rank": 1}],
        },
        "status": "completed",
        "branch_name": "gene_data",
        "request_id": "req_001",
        "query": "查 TP53 的别名和疾病关联",
        "confidence": 0.96,
        "trace": [
            {
                "step": "assemble_output",
                "status": "finished",
                "message": "Final output assembled successfully",
            }
        ],
        "metadata": {
            "env": "local_test",
        },
    }

    output = GeneDataOutput.from_dict(sample_output_dict)

    print("\nGeneDataOutput Object:")
    print(output)

    print("\nBest Response Text:")
    print(output.get_best_response_text())

    restored_dict = output.to_dict()
    print("\nGeneDataOutput Dict:")
    print(restored_dict)