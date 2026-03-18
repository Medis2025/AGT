#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Gene Data Validate Citation Node

validate_citation_node.py
=========================

职责
----
1. 校验 state.output / state.citations / state.evidence_index 中的 citation 结构
2. 检查：
   - citations 是否为合法列表
   - citation_id / label 是否唯一
   - label 是否连续（如 [C1], [C2], [C3]）
   - citation 对应的 evidence_id 是否存在于 evidence_index
   - answer / response_text / final_response / draft_answer 中引用的 citation label 是否存在
   - 是否存在 dangling citations / dangling references
3. 将校验结果写回：
   - state.meta["validate_citation_node"]
   - state.citation_validation
4. 不破坏原有 output trail，仅作为校验增强层

设计原则
--------
- 本节点不负责生成 citation
- 本节点不负责修复 citation
- 本节点只负责校验并输出稳定的 validation report
- 即使 citation 校验失败，也不阻断 runtime 主流程
- 尽量兼容 dict-style / dataclass-style state

当前版本
--------
- 兼容 state.output 中读取 citations / evidence_index / answer
- 兼容 state 顶层字段 citations / evidence_index / citation_lookup
- 兼容 legacy / revised output contract
- 新增：
  1. 从 state 顶层 fallback 读取 response_text / final_response / draft_answer
  2. 支持范围引用解析，如 [C1-C10] / [C1-C3]
"""

from __future__ import annotations

import re
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, List, Optional, Set

from AGT.branches.gene_data.schemas.state_schema import GeneDataState


class ValidateCitationNode:
    """
    Validate citation consistency for gene_data output.
    """

    # 单个引用，如 [C12]
    CITATION_LABEL_PATTERN = re.compile(r"\[C(\d+)\]")

    # 范围引用，如 [C1-C10] / [C1-C3] / [C1-C 10] / [C1-C10]
    CITATION_RANGE_PATTERN = re.compile(r"\[C(\d+)\s*-\s*C?(\d+)\]")

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, state: GeneDataState) -> GeneDataState:
        """
        Execute citation validation.
        """
        self._validate_state(state)

        if state.errors is None:
            state.errors = []
        if state.meta is None:
            state.meta = {}

        node_meta: Dict[str, Any] = {
            "node": "validate_citation_node",
            "ok": True,
            "validation_performed": True,
        }

        try:
            output = self._to_dict(getattr(state, "output", None)) or {}
            citations = self._extract_citations(state=state, output=output)
            evidence_index = self._extract_evidence_index(state=state, output=output)

            answer = self._extract_primary_text(state=state, output=output)
            text_sources = self._extract_text_sources(state=state, output=output)

            validation_report = self._build_validation_report(
                citations=citations,
                evidence_index=evidence_index,
                answer=answer,
                text_sources=text_sources,
            )

            node_meta.update(
                {
                    "ok": validation_report.get("ok", True),
                    "summary": validation_report.get("summary", {}),
                    "issues_count": len(validation_report.get("issues", [])),
                    "warnings_count": len(validation_report.get("warnings", [])),
                    "citations_count": validation_report.get("summary", {}).get("citations_count", 0),
                    "referenced_labels_count": validation_report.get("summary", {}).get("referenced_labels_count", 0),
                }
            )

            try:
                state.citation_validation = validation_report
            except Exception:
                pass

            state.meta["validate_citation_node"] = node_meta

            if self._mark_output_with_validation() and isinstance(output, dict):
                output["citation_validation"] = validation_report
                state.output = output

            return state

        except Exception as e:
            node_meta["ok"] = False
            node_meta["error"] = f"{type(e).__name__}: {str(e)}"

            state.errors.append(
                {
                    "node": "validate_citation_node",
                    "type": type(e).__name__,
                    "message": str(e),
                }
            )

            fallback_report = {
                "ok": False,
                "summary": {},
                "issues": [
                    {
                        "type": "validation_runtime_error",
                        "message": f"{type(e).__name__}: {str(e)}",
                    }
                ],
                "warnings": [],
            }

            try:
                state.citation_validation = fallback_report
            except Exception:
                pass

            state.meta["validate_citation_node"] = node_meta

            if self._mark_output_with_validation():
                output = self._to_dict(getattr(state, "output", None)) or {}
                if isinstance(output, dict):
                    output["citation_validation"] = fallback_report
                    state.output = output

            return state

    def invoke(self, state: GeneDataState) -> GeneDataState:
        """
        Alias of run().
        """
        return self.run(state)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_state(self, state: Any) -> None:
        """
        Validate state input.
        """
        if state is None:
            raise ValueError("ValidateCitationNode received empty state.")

        if not isinstance(state, GeneDataState):
            raise TypeError(
                f"ValidateCitationNode expects GeneDataState, got {type(state).__name__}."
            )

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------

    def _mark_output_with_validation(self) -> bool:
        """
        Whether to write citation_validation back into state.output.
        """
        if "write_to_output" in self.config:
            return bool(self.config.get("write_to_output"))
        return True

    # ------------------------------------------------------------------
    # Generic helpers
    # ------------------------------------------------------------------

    def _to_dict(self, obj: Any) -> Any:
        """
        Convert object to dict / primitive if possible.
        """
        if obj is None:
            return None

        if isinstance(obj, dict):
            return obj

        if isinstance(obj, (list, tuple)):
            return [self._to_dict(x) for x in obj]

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
                    k: self._to_dict(v)
                    for k, v in vars(obj).items()
                    if not k.startswith("_")
                }
            except Exception:
                pass

        return obj

    def _safe_list(self, value: Any) -> List[Any]:
        if value is None:
            return []
        if isinstance(value, list):
            return value
        return [value]

    def _is_nonempty_str(self, value: Any) -> bool:
        return isinstance(value, str) and bool(value.strip())

    def _normalize_citation_label(self, label: Any) -> Optional[str]:
        """
        Normalize citation label to form [Ck].
        """
        if not self._is_nonempty_str(label):
            return None

        label = label.strip()
        match = self.CITATION_LABEL_PATTERN.fullmatch(label)
        if match:
            return f"[C{int(match.group(1))}]"

        return None

    def _extract_label_num(self, label: Any) -> Optional[int]:
        """
        Extract numeric part from [Ck].
        """
        normalized = self._normalize_citation_label(label)
        if not normalized:
            return None

        match = self.CITATION_LABEL_PATTERN.fullmatch(normalized)
        if not match:
            return None

        try:
            return int(match.group(1))
        except Exception:
            return None

    def _extract_referenced_labels(self, text: Optional[str]) -> List[str]:
        """
        Extract [Ck] labels and citation ranges from a text field.

        Supported
        ---------
        - [C1]
        - [C12]
        - [C1-C10]
        - [C1-C3]
        """
        if not self._is_nonempty_str(text):
            return []

        labels: List[str] = []

        # 先解析范围引用
        for match in self.CITATION_RANGE_PATTERN.finditer(text):
            try:
                start_num = int(match.group(1))
                end_num = int(match.group(2))
                if start_num <= end_num:
                    labels.extend([f"[C{i}]" for i in range(start_num, end_num + 1)])
                else:
                    # 若出现反向范围，仍保守记录
                    labels.extend([f"[C{i}]" for i in range(end_num, start_num + 1)])
            except Exception:
                continue

        # 再解析单个引用
        for match in self.CITATION_LABEL_PATTERN.finditer(text):
            labels.append(f"[C{int(match.group(1))}]")

        # 去重但保序
        deduped: List[str] = []
        seen: Set[str] = set()
        for label in labels:
            if label not in seen:
                seen.add(label)
                deduped.append(label)

        return deduped

    # ------------------------------------------------------------------
    # Extraction
    # ------------------------------------------------------------------

    def _extract_citations(self, state: GeneDataState, output: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Extract citations from output first, then fallback to state.
        """
        citations = output.get("citations")
        citations = self._to_dict(citations)

        if isinstance(citations, list):
            return [x for x in citations if isinstance(x, dict)]

        state_citations = self._to_dict(getattr(state, "citations", None))
        if isinstance(state_citations, list):
            return [x for x in state_citations if isinstance(x, dict)]

        return []

    def _extract_evidence_index(self, state: GeneDataState, output: Dict[str, Any]) -> Any:
        """
        Extract evidence_index from output first, then fallback to state.
        """
        evidence_index = output.get("evidence_index")
        evidence_index = self._to_dict(evidence_index)

        if evidence_index is not None and evidence_index != {}:
            return evidence_index

        state_evidence_index = self._to_dict(getattr(state, "evidence_index", None))
        if state_evidence_index is not None:
            return state_evidence_index

        return None

    def _extract_primary_text(self, state: GeneDataState, output: Dict[str, Any]) -> Optional[str]:
        """
        Best available final user-facing text.

        Priority
        --------
        1. output.final_response
        2. output.response_text
        3. output.answer
        4. output.draft_answer
        5. state.final_response
        6. state.response_text
        7. state.draft_answer
        """
        for key in ["final_response", "response_text", "answer", "draft_answer"]:
            value = output.get(key)
            if self._is_nonempty_str(value):
                return value.strip()

        for key in ["final_response", "response_text", "draft_answer"]:
            value = getattr(state, key, None)
            if self._is_nonempty_str(value):
                return value.strip()

        return None

    def _extract_text_sources(self, state: GeneDataState, output: Dict[str, Any]) -> Dict[str, str]:
        """
        Collect all text fields that may contain citation labels.

        Source priority
        ---------------
        - output.answer / response_text / final_response / draft_answer
        - fallback to state.response_text / final_response / draft_answer
        """
        text_sources: Dict[str, str] = {}

        # 先读 output
        for key in ["answer", "response_text", "final_response", "draft_answer"]:
            value = output.get(key)
            if self._is_nonempty_str(value):
                text_sources[key] = value.strip()

        # 再 fallback 到 state 顶层
        for key in ["response_text", "final_response", "draft_answer"]:
            if key not in text_sources:
                value = getattr(state, key, None)
                if self._is_nonempty_str(value):
                    text_sources[key] = value.strip()

        return text_sources

    # ------------------------------------------------------------------
    # Evidence lookup
    # ------------------------------------------------------------------

    def _extract_evidence_items(self, evidence_index: Any) -> List[Dict[str, Any]]:
        """
        Extract evidence items from evidence_index-like payload.
        """
        evidence_index = self._to_dict(evidence_index)

        if evidence_index is None:
            return []

        if isinstance(evidence_index, list):
            return [x for x in evidence_index if isinstance(x, dict)]

        if isinstance(evidence_index, dict):
            items = evidence_index.get("items")
            if isinstance(items, list):
                return [x for x in items if isinstance(x, dict)]

            evidence_items = evidence_index.get("evidence_items")
            if isinstance(evidence_items, list):
                return [x for x in evidence_items if isinstance(x, dict)]

        return []

    def _build_evidence_id_set(self, evidence_index: Any) -> Set[str]:
        """
        Build evidence_id set from evidence_index items.
        """
        evidence_ids: Set[str] = set()

        for item in self._extract_evidence_items(evidence_index):
            evidence_id = item.get("evidence_id") or item.get("id") or item.get("item_id")
            if self._is_nonempty_str(evidence_id):
                evidence_ids.add(str(evidence_id).strip())

        return evidence_ids

    # ------------------------------------------------------------------
    # Report builder
    # ------------------------------------------------------------------

    def _build_validation_report(
        self,
        *,
        citations: List[Dict[str, Any]],
        evidence_index: Any,
        answer: Optional[str],
        text_sources: Dict[str, str],
    ) -> Dict[str, Any]:
        """
        Build full validation report.
        """
        issues: List[Dict[str, Any]] = []
        warnings: List[Dict[str, Any]] = []

        evidence_ids = self._build_evidence_id_set(evidence_index)

        citation_id_seen: Set[str] = set()
        label_seen: Set[str] = set()
        evidence_to_labels: Dict[str, List[str]] = {}
        normalized_citations: List[Dict[str, Any]] = []

        # --------------------------------------------------------------
        # Validate citation record structure
        # --------------------------------------------------------------
        for idx, citation in enumerate(citations, start=1):
            citation = self._to_dict(citation) or {}

            citation_id = citation.get("citation_id")
            label = citation.get("label")
            evidence_id = citation.get("evidence_id")

            normalized_label = self._normalize_citation_label(label)
            label_num = self._extract_label_num(label)

            normalized_record = {
                "index": idx,
                "citation_id": citation_id,
                "label": normalized_label,
                "label_num": label_num,
                "evidence_id": evidence_id,
                "title": citation.get("title"),
            }
            normalized_citations.append(normalized_record)

            if not self._is_nonempty_str(citation_id):
                issues.append(
                    {
                        "type": "missing_citation_id",
                        "message": f"Citation at index {idx} is missing citation_id.",
                        "citation_index": idx,
                    }
                )
            else:
                citation_id = str(citation_id).strip()
                if citation_id in citation_id_seen:
                    issues.append(
                        {
                            "type": "duplicate_citation_id",
                            "message": f"Duplicate citation_id detected: {citation_id}",
                            "citation_index": idx,
                            "citation_id": citation_id,
                        }
                    )
                citation_id_seen.add(citation_id)

            if normalized_label is None:
                issues.append(
                    {
                        "type": "invalid_label_format",
                        "message": f"Citation at index {idx} has invalid label: {label}",
                        "citation_index": idx,
                        "label": label,
                    }
                )
            else:
                if normalized_label in label_seen:
                    issues.append(
                        {
                            "type": "duplicate_label",
                            "message": f"Duplicate citation label detected: {normalized_label}",
                            "citation_index": idx,
                            "label": normalized_label,
                        }
                    )
                label_seen.add(normalized_label)

            if self._is_nonempty_str(evidence_id):
                evidence_id = str(evidence_id).strip()
                evidence_to_labels.setdefault(evidence_id, []).append(normalized_label or f"index_{idx}")

                if evidence_ids and evidence_id not in evidence_ids:
                    issues.append(
                        {
                            "type": "dangling_citation_evidence",
                            "message": f"Citation {normalized_label or idx} points to missing evidence_id: {evidence_id}",
                            "citation_index": idx,
                            "label": normalized_label,
                            "evidence_id": evidence_id,
                        }
                    )
            else:
                warnings.append(
                    {
                        "type": "missing_evidence_id",
                        "message": f"Citation at index {idx} has no evidence_id.",
                        "citation_index": idx,
                        "label": normalized_label,
                    }
                )

        # --------------------------------------------------------------
        # Validate label continuity
        # --------------------------------------------------------------
        valid_label_nums = sorted(
            num for num in [x.get("label_num") for x in normalized_citations]
            if isinstance(num, int)
        )

        if valid_label_nums:
            expected = list(range(1, len(valid_label_nums) + 1))
            if valid_label_nums != expected:
                issues.append(
                    {
                        "type": "non_contiguous_labels",
                        "message": f"Citation labels are not contiguous. Expected {expected}, got {valid_label_nums}.",
                        "expected": expected,
                        "actual": valid_label_nums,
                    }
                )

        # --------------------------------------------------------------
        # Validate answer / response references
        # --------------------------------------------------------------
        referenced_labels_all: List[str] = []
        references_by_field: Dict[str, List[str]] = {}

        for field_name, text in text_sources.items():
            refs = self._extract_referenced_labels(text)
            references_by_field[field_name] = refs
            referenced_labels_all.extend(refs)

        referenced_labels_unique = sorted(set(referenced_labels_all), key=lambda x: self._extract_label_num(x) or 0)
        available_labels = sorted(label_seen, key=lambda x: self._extract_label_num(x) or 0)

        for ref_label in referenced_labels_unique:
            if ref_label not in label_seen:
                issues.append(
                    {
                        "type": "dangling_label_reference",
                        "message": f"Text references citation label {ref_label}, but no such citation exists.",
                        "label": ref_label,
                    }
                )

        for label in available_labels:
            if label not in referenced_labels_unique:
                warnings.append(
                    {
                        "type": "unused_citation",
                        "message": f"Citation {label} exists but is not referenced in answer text.",
                        "label": label,
                    }
                )

        # --------------------------------------------------------------
        # Detect same evidence referenced by multiple labels
        # --------------------------------------------------------------
        for evidence_id, labels in evidence_to_labels.items():
            labels_clean = [x for x in labels if isinstance(x, str)]
            labels_unique = sorted(set(labels_clean), key=lambda x: self._extract_label_num(x) or 0)
            if len(labels_unique) > 1:
                warnings.append(
                    {
                        "type": "multiple_labels_same_evidence",
                        "message": f"Evidence {evidence_id} is referenced by multiple citation labels: {labels_unique}",
                        "evidence_id": evidence_id,
                        "labels": labels_unique,
                    }
                )

        summary = {
            "citations_count": len(citations),
            "valid_citation_ids_count": len(citation_id_seen),
            "valid_labels_count": len(label_seen),
            "referenced_labels_count": len(referenced_labels_unique),
            "evidence_items_count": len(self._extract_evidence_items(evidence_index)),
            "dangling_reference_count": len(
                [x for x in issues if x.get("type") == "dangling_label_reference"]
            ),
            "dangling_evidence_count": len(
                [x for x in issues if x.get("type") == "dangling_citation_evidence"]
            ),
            "has_answer_text": bool(answer and answer.strip()) if isinstance(answer, str) else False,
        }

        ok = len(issues) == 0

        return {
            "ok": ok,
            "summary": summary,
            "issues": issues,
            "warnings": warnings,
            "references": {
                "available_labels": available_labels,
                "referenced_labels": referenced_labels_unique,
                "references_by_field": references_by_field,
            },
        }


if __name__ == "__main__":
    print("=" * 80)
    print("VALIDATE CITATION NODE TEST")
    print("=" * 80)

    import json
    from AGT.branches.gene_data.schemas.request_schema import GeneDataRequest
    from AGT.branches.gene_data.schemas.state_schema import GeneDataState

    request = GeneDataRequest(
        request_id="demo-request-001",
        query="查 TP53 的相关证据",
        user_id="demo_user",
        source="local_test",
    )

    state = GeneDataState(
        request=request,
        branch_name="gene_data",
        status="output_assembled",
        plan=None,
        errors=[],
        meta={},
    )

    # 模拟 output 中已有 answer / response_text
    state.output = {
        "success": True,
        "message": "Output assembled successfully.",
        "answer": "TP53 has evidence support in the retrieved results [C1] [C2].",
        "response_text": "TP53 has evidence support in the retrieved results [C1] [C2]. Also see [C1-C2].",
        "citations": [
            {
                "citation_id": "cit_001",
                "label": "[C1]",
                "evidence_id": "ev_001",
                "title": "TP53 and cancer",
            },
            {
                "citation_id": "cit_002",
                "label": "[C2]",
                "evidence_id": "ev_002",
                "title": "TP53 review",
            },
        ],
        "evidence_index": {
            "items": [
                {
                    "evidence_id": "ev_001",
                    "title": "TP53 and cancer",
                },
                {
                    "evidence_id": "ev_002",
                    "title": "TP53 review",
                },
            ],
            "count": 2,
        },
    }

    # 模拟 state 顶层也有 response / final text
    state.final_response = "Final answer cites [C1] and [C2]."
    state.response_text = "Response text cites [C1-C2]."

    node = ValidateCitationNode(config={"write_to_output": True})
    new_state = node.run(state)

    print("\nValidation Report:")
    print(json.dumps(getattr(new_state, "citation_validation", {}), ensure_ascii=False, indent=2))

    print("\nNode Meta:")
    print(json.dumps(new_state.meta.get("validate_citation_node"), ensure_ascii=False, indent=2))

    print("\nOutput:")
    print(json.dumps(new_state.output, ensure_ascii=False, indent=2))