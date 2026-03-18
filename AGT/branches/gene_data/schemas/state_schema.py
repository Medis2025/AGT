#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Gene Data State Schema

state_schema.py
===============

定义 gene_data branch 在 runtime 执行过程中的全局状态对象。

用途：
1. 作为 GeneDataRuntime 在各 node 之间传递的唯一状态载体
2. 统一承接 request / parsed_query / slots / plan / raw_results / output
3. 为 trace / debug / error handling 提供集中管理结构
4. 在保留原有 state trail 的基础上，兼容：
   - LLM-enhanced nodes
   - evidence / citation / validation layers
   - revised response_builder / output_schema contract
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict, is_dataclass
from typing import Any, Dict, List, Optional

from AGT.branches.gene_data.schemas.request_schema import GeneDataRequest
from AGT.branches.gene_data.schemas.parsed_query_schema import ParsedQuery
from AGT.branches.gene_data.schemas.slot_schema import SlotBundle
from AGT.branches.gene_data.schemas.plan_schema import ExecutionPlan
from AGT.branches.gene_data.schemas.raw_result_schema import RawResult, RawResultBundle


@dataclass
class StateError:
    """
    Structured runtime error item stored in state.
    """

    error_type: str
    message: str

    step: Optional[str] = None
    code: Optional[str] = None
    traceback_text: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_type": self.error_type,
            "message": self.message,
            "step": self.step,
            "code": self.code,
            "traceback_text": self.traceback_text,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StateError":
        return cls(
            error_type=data.get("error_type") or data.get("type") or "",
            message=data.get("message", ""),
            step=data.get("step") or data.get("node"),
            code=data.get("code"),
            traceback_text=data.get("traceback_text"),
            metadata=data.get("metadata", {}) or {},
        )


@dataclass
class StateTrace:
    """
    Structured trace item for runtime / node execution.
    """

    step: str
    status: str

    timestamp: Optional[float] = None
    message: Optional[str] = None
    detail: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "status": self.status,
            "timestamp": self.timestamp,
            "message": self.message,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StateTrace":
        return cls(
            step=data.get("step", ""),
            status=data.get("status", ""),
            timestamp=data.get("timestamp"),
            message=data.get("message"),
            detail=data.get("detail", {}) or {},
        )


@dataclass
class GeneDataState:
    """
    Global runtime state for gene_data branch.

    整个 gene_data pipeline 都围绕这个对象流动。

    设计说明
    --------
    1. 保留原有主干字段：
       - request / parsed_query / slots / plan
       - raw_results / raw_result_bundle / normalized_results
       - output / errors / trace / meta

    2. 新增 richer-runtime / output-contract 兼容字段：
       - semantic
       - slot_status
       - evidence / supporting_evidence / evidence_index / retrieved_evidence
       - citations / citation_map / citation_lookup / citation_validation
       - draft_answer / final_response / response_text
       - llm_artifacts

    3. 尽量对字段弱绑定，避免 node 演化时频繁破坏 schema。
    """

    # ------------------------------------------------------------------
    # Core request / runtime identity
    # ------------------------------------------------------------------
    request: GeneDataRequest
    branch_name: str = "gene_data"
    status: str = "initialized"

    # ------------------------------------------------------------------
    # Semantic / planning stage outputs
    # ------------------------------------------------------------------
    parsed_query: Optional[ParsedQuery] = None
    slots: Optional[SlotBundle] = None
    plan: Optional[ExecutionPlan] = None

    # ------------------------------------------------------------------
    # Optional semantic / intermediate branch state
    # ------------------------------------------------------------------
    semantic: Optional[Any] = None
    slot_status: List[Dict[str, Any]] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Tool execution stage outputs
    # ------------------------------------------------------------------
    raw_results: List[Any] = field(default_factory=list)
    raw_result_bundle: Optional[RawResultBundle] = None

    # normalized_results 先不强绑定 schema，避免过早设计
    normalized_results: List[Dict[str, Any]] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Optional evidence / retrieval side outputs
    # ------------------------------------------------------------------
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    supporting_evidence: List[Dict[str, Any]] = field(default_factory=list)
    evidence_index: Optional[Any] = None
    retrieved_evidence: List[Dict[str, Any]] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Citation / validation side outputs
    # ------------------------------------------------------------------
    citations: List[Dict[str, Any]] = field(default_factory=list)
    citation_map: Dict[str, Any] = field(default_factory=dict)
    citation_lookup: Dict[str, Any] = field(default_factory=dict)
    citation_validation: Optional[Any] = None

    # ------------------------------------------------------------------
    # Final assembled output
    # ------------------------------------------------------------------
    output: Optional[Any] = None

    # LLM-enhanced answer artifacts
    draft_answer: Optional[str] = None
    final_response: Optional[str] = None
    response_text: Optional[str] = None

    # Generic place to store future LLM intermediate artifacts
    llm_artifacts: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Runtime observability
    # ------------------------------------------------------------------
    errors: List[Any] = field(default_factory=list)
    trace: List[Any] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Extra stateful metadata
    # ------------------------------------------------------------------
    meta: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def add_error(
        self,
        error_type: str,
        message: str,
        step: Optional[str] = None,
        code: Optional[str] = None,
        traceback_text: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Add one structured error into state.

        兼容旧代码：
        - state.errors 可以存 StateError
        - 也兼容 node 直接 append dict 的情况
        """
        self.errors.append(
            StateError(
                error_type=error_type,
                message=message,
                step=step,
                code=code,
                traceback_text=traceback_text,
                metadata=metadata or {},
            )
        )

    def add_trace(
        self,
        step: str,
        status: str,
        timestamp: Optional[float] = None,
        message: Optional[str] = None,
        detail: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Add one structured trace item into state.

        兼容旧代码：
        - state.trace 可以存 StateTrace
        - 也兼容 node 直接 append dict 的情况
        """
        self.trace.append(
            StateTrace(
                step=step,
                status=status,
                timestamp=timestamp,
                message=message,
                detail=detail or {},
            )
        )

    def add_raw_result(self, raw_result: Any) -> None:
        """
        Append one raw result.
        """
        self.raw_results.append(raw_result)

        if self.raw_result_bundle is None:
            self.raw_result_bundle = RawResultBundle(
                results=[],
                request_id=getattr(self.request, "request_id", None),
                status="completed",
                success=True,
            )

        try:
            self.raw_result_bundle.add_result(raw_result)
        except Exception:
            # Keep state append behavior even if bundle.add_result is stricter
            pass

    def add_slot_status(self, item: Dict[str, Any]) -> None:
        """
        Append one slot-status item.
        """
        self.slot_status.append(item)

    def add_evidence(self, item: Dict[str, Any]) -> None:
        """
        Append one evidence item.
        """
        self.evidence.append(item)

    def add_supporting_evidence(self, item: Dict[str, Any]) -> None:
        """
        Append one supporting-evidence item.
        """
        self.supporting_evidence.append(item)

    def add_retrieved_evidence(self, item: Dict[str, Any]) -> None:
        """
        Append one retrieved-evidence item.
        """
        self.retrieved_evidence.append(item)

    def add_citation(self, item: Dict[str, Any]) -> None:
        """
        Append one citation item.
        """
        self.citations.append(item)

    def set_citation_artifacts(
        self,
        citations: Optional[List[Dict[str, Any]]] = None,
        citation_map: Optional[Dict[str, Any]] = None,
        citation_lookup: Optional[Dict[str, Any]] = None,
        citation_validation: Optional[Any] = None,
    ) -> None:
        """
        Helper for citation/output nodes.
        """
        if citations is not None:
            self.citations = citations
        if citation_map is not None:
            self.citation_map = citation_map
        if citation_lookup is not None:
            self.citation_lookup = citation_lookup
        if citation_validation is not None:
            self.citation_validation = citation_validation

    def set_output_response(
        self,
        draft_answer: Optional[str] = None,
        final_response: Optional[str] = None,
        response_text: Optional[str] = None,
    ) -> None:
        """
        Helper for LLM-enhanced output nodes.
        """
        if draft_answer is not None:
            self.draft_answer = draft_answer
        if final_response is not None:
            self.final_response = final_response
        if response_text is not None:
            self.response_text = response_text

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def _serialize_obj(self, obj: Any) -> Any:
        """
        Best-effort serializer for nested runtime objects.
        """
        if obj is None:
            return None

        if isinstance(obj, dict):
            return {k: self._serialize_obj(v) for k, v in obj.items()}

        if isinstance(obj, list):
            return [self._serialize_obj(x) for x in obj]

        if isinstance(obj, tuple):
            return [self._serialize_obj(x) for x in obj]

        if hasattr(obj, "to_dict") and callable(getattr(obj, "to_dict")):
            try:
                return obj.to_dict()
            except Exception:
                pass

        if is_dataclass(obj):
            try:
                return asdict(obj)
            except Exception:
                pass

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
                    k: self._serialize_obj(v)
                    for k, v in vars(obj).items()
                    if not k.startswith("_")
                }
            except Exception:
                pass

        return obj

    def _serialize_errors(self) -> List[Any]:
        out: List[Any] = []
        for item in self.errors:
            if isinstance(item, StateError):
                out.append(item.to_dict())
            elif isinstance(item, dict):
                out.append(item)
            else:
                out.append(self._serialize_obj(item))
        return out

    def _serialize_trace(self) -> List[Any]:
        out: List[Any] = []
        for item in self.trace:
            if isinstance(item, StateTrace):
                out.append(item.to_dict())
            elif isinstance(item, dict):
                out.append(item)
            else:
                out.append(self._serialize_obj(item))
        return out

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert whole runtime state to dict.
        """
        return {
            "request": self.request.to_dict() if self.request else None,
            "branch_name": self.branch_name,
            "status": self.status,

            "parsed_query": (
                self.parsed_query.to_dict()
                if self.parsed_query and hasattr(self.parsed_query, "to_dict")
                else self._serialize_obj(self.parsed_query)
            ),
            "slots": (
                self.slots.to_dict()
                if self.slots and hasattr(self.slots, "to_dict")
                else self._serialize_obj(self.slots)
            ),
            "plan": (
                self.plan.to_dict()
                if self.plan and hasattr(self.plan, "to_dict")
                else self._serialize_obj(self.plan)
            ),

            "semantic": self._serialize_obj(self.semantic),
            "slot_status": self._serialize_obj(self.slot_status),

            "raw_results": [self._serialize_obj(item) for item in self.raw_results],
            "raw_result_bundle": (
                self.raw_result_bundle.to_dict()
                if self.raw_result_bundle and hasattr(self.raw_result_bundle, "to_dict")
                else self._serialize_obj(self.raw_result_bundle)
            ),
            "normalized_results": self._serialize_obj(self.normalized_results),

            "evidence": self._serialize_obj(self.evidence),
            "supporting_evidence": self._serialize_obj(self.supporting_evidence),
            "evidence_index": self._serialize_obj(self.evidence_index),
            "retrieved_evidence": self._serialize_obj(self.retrieved_evidence),

            "citations": self._serialize_obj(self.citations),
            "citation_map": self._serialize_obj(self.citation_map),
            "citation_lookup": self._serialize_obj(self.citation_lookup),
            "citation_validation": self._serialize_obj(self.citation_validation),

            "output": self._serialize_obj(self.output),
            "draft_answer": self.draft_answer,
            "final_response": self.final_response,
            "response_text": self.response_text,
            "llm_artifacts": self._serialize_obj(self.llm_artifacts),

            "errors": self._serialize_errors(),
            "trace": self._serialize_trace(),
            "meta": self._serialize_obj(self.meta),
        }

    @classmethod
    def _restore_error_item(cls, item: Any) -> Any:
        """
        Restore one error item.
        """
        if isinstance(item, dict):
            if ("error_type" in item or "type" in item) and "message" in item:
                try:
                    return StateError.from_dict(item)
                except Exception:
                    return item
            return item
        return item

    @classmethod
    def _restore_trace_item(cls, item: Any) -> Any:
        """
        Restore one trace item.
        """
        if isinstance(item, dict):
            if "step" in item and "status" in item:
                try:
                    return StateTrace.from_dict(item)
                except Exception:
                    return item
            return item
        return item

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GeneDataState":
        """
        Build GeneDataState from dict.
        """
        raw_request = data.get("request") or {}
        raw_parsed_query = data.get("parsed_query")
        raw_slots = data.get("slots")
        raw_plan = data.get("plan")
        raw_raw_results = data.get("raw_results", []) or []
        raw_bundle = data.get("raw_result_bundle")
        raw_errors = data.get("errors", []) or []
        raw_trace = data.get("trace", []) or []

        # parsed_query
        restored_parsed_query = None
        if isinstance(raw_parsed_query, dict):
            try:
                restored_parsed_query = ParsedQuery.from_dict(raw_parsed_query)
            except Exception:
                restored_parsed_query = raw_parsed_query
        else:
            restored_parsed_query = raw_parsed_query

        # slots
        restored_slots = None
        if isinstance(raw_slots, dict):
            try:
                restored_slots = SlotBundle.from_dict(raw_slots)
            except Exception:
                restored_slots = raw_slots
        else:
            restored_slots = raw_slots

        # plan
        restored_plan = None
        if isinstance(raw_plan, dict):
            try:
                restored_plan = ExecutionPlan.from_dict(raw_plan)
            except Exception:
                restored_plan = raw_plan
        else:
            restored_plan = raw_plan

        # raw results
        restored_raw_results: List[Any] = []
        for item in raw_raw_results:
            if isinstance(item, dict):
                try:
                    restored_raw_results.append(RawResult.from_dict(item))
                except Exception:
                    restored_raw_results.append(item)
            else:
                restored_raw_results.append(item)

        # raw result bundle
        restored_bundle = None
        if isinstance(raw_bundle, dict):
            try:
                restored_bundle = RawResultBundle.from_dict(raw_bundle)
            except Exception:
                restored_bundle = raw_bundle
        else:
            restored_bundle = raw_bundle

        # request
        restored_request = None
        if isinstance(raw_request, dict):
            restored_request = GeneDataRequest.from_dict(raw_request)
        elif isinstance(raw_request, GeneDataRequest):
            restored_request = raw_request
        else:
            raise TypeError("GeneDataState.from_dict requires request to be dict or GeneDataRequest.")

        return cls(
            request=restored_request,
            branch_name=data.get("branch_name", "gene_data"),
            status=data.get("status", "initialized"),

            parsed_query=restored_parsed_query,
            slots=restored_slots,
            plan=restored_plan,

            semantic=data.get("semantic"),
            slot_status=data.get("slot_status", []) or [],

            raw_results=restored_raw_results,
            raw_result_bundle=restored_bundle,
            normalized_results=data.get("normalized_results", []) or [],

            evidence=data.get("evidence", []) or [],
            supporting_evidence=data.get("supporting_evidence", []) or [],
            evidence_index=data.get("evidence_index"),
            retrieved_evidence=data.get("retrieved_evidence", []) or [],

            citations=data.get("citations", []) or [],
            citation_map=data.get("citation_map", {}) or {},
            citation_lookup=data.get("citation_lookup", {}) or {},
            citation_validation=data.get("citation_validation"),

            output=data.get("output"),
            draft_answer=data.get("draft_answer"),
            final_response=data.get("final_response"),
            response_text=data.get("response_text"),
            llm_artifacts=data.get("llm_artifacts", {}) or {},

            errors=[cls._restore_error_item(item) for item in raw_errors],
            trace=[cls._restore_trace_item(item) for item in raw_trace],
            meta=data.get("meta", {}) or {},
        )


# ----------------------------------------------------------------------
# Local test
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("GeneDataState Schema Test")
    print("=" * 60)

    request = GeneDataRequest(
        query="查 TP53 的别名和疾病关联",
        user_id="demo_user",
        source="local_test",
    )

    state = GeneDataState(
        request=request,
        branch_name="gene_data",
        status="initialized",
        meta={"env": "local_test"},
    )

    state.add_trace(
        step="receive_request",
        status="started",
        message="Receiving request",
    )
    state.add_trace(
        step="receive_request",
        status="finished",
        message="Request received",
    )

    state.add_error(
        error_type="DemoWarning",
        message="This is a demo error item",
        step="parse_query",
        code="DEMO_001",
    )

    # keep original trail
    state.normalized_results.append(
        {
            "category": "gene_alias",
            "gene_symbol": "TP53",
            "aliases": ["P53", "BCC7", "LFS1"],
        }
    )

    # new richer-runtime fields
    state.slot_status.append(
        {
            "task_id": "task_001",
            "task_name": "gene_alias_search",
            "tool_name": "gene_alias_search_tool",
            "missing_slots": [],
            "is_ready": True,
        }
    )

    state.semantic = {
        "intent": "gene_alias_search",
        "entities": {"gene_symbol": "TP53"},
    }

    state.evidence.append(
        {
            "source": "demo_pubmed",
            "title": "TP53 review article",
            "score": 0.91,
        }
    )

    state.supporting_evidence.append(
        {
            "source": "demo_support",
            "snippet": "TP53 is a tumor suppressor gene.",
        }
    )

    state.evidence_index = {
        "items": [
            {
                "evidence_id": "ev_001",
                "title": "TP53 review article",
                "rank": 1,
            }
        ],
        "count": 1,
    }

    state.citations = [
        {
            "citation_id": "cit_001",
            "label": "[C1]",
            "evidence_id": "ev_001",
            "title": "TP53 review article",
        }
    ]
    state.citation_map = {
        "by_label": {
            "[C1]": {
                "citation_id": "cit_001",
                "evidence_id": "ev_001",
            }
        }
    }
    state.citation_lookup = {"ev_001": "[C1]"}
    state.citation_validation = {
        "ok": True,
        "summary": {
            "citations_count": 1,
            "referenced_labels_count": 1,
        },
        "issues": [],
        "warnings": [],
    }

    state.draft_answer = "TP53 has several aliases including P53, BCC7, and LFS1."
    state.final_response = (
        "TP53 is reported with aliases such as P53, BCC7, and LFS1 in the current demo results [C1]."
    )
    state.response_text = state.final_response
    state.llm_artifacts = {
        "compose_answer": {"ok": True},
        "final_response": {"ok": True},
    }

    state.output = {
        "status": "completed",
        "message": "demo output",
        "final_response": state.final_response,
        "citations": state.citations,
        "citation_validation": state.citation_validation,
    }

    print("\nGeneDataState Object:")
    print(state)

    state_dict = state.to_dict()
    print("\nGeneDataState Dict:")
    print(state_dict)

    restored = GeneDataState.from_dict(state_dict)
    print("\nRestored GeneDataState:")
    print(restored)

    print("\nRestored Dict Preview:")
    print(restored.to_dict())