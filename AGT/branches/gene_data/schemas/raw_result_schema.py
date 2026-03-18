#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Gene Data Raw Result Schema

raw_result_schema.py

定义 gene_data branch 在工具执行后、标准化前使用的原始结果结构。

用途：
1. 表示 API / tool 返回的原始结果
2. 为 normalize_results_node 提供统一输入
3. 为 provenance / trace / debug 保留原始上下文
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class ResultSource:
    """
    Metadata about the source of one raw result.

    例如：
    - 某个 API endpoint
    - 某个 executor
    - 某个 registry tool
    """

    tool_name: Optional[str] = None
    endpoint_name: Optional[str] = None
    executor_name: Optional[str] = None

    service_name: Optional[str] = None
    source_type: Optional[str] = None   # api / cache / mock / local / merged

    request_url: Optional[str] = None
    http_method: Optional[str] = None

    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert ResultSource to dict.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ResultSource":
        """
        Build ResultSource from dict.
        """
        return cls(
            tool_name=data.get("tool_name"),
            endpoint_name=data.get("endpoint_name"),
            executor_name=data.get("executor_name"),
            service_name=data.get("service_name"),
            source_type=data.get("source_type"),
            request_url=data.get("request_url"),
            http_method=data.get("http_method"),
            metadata=data.get("metadata", {}) or {},
        )


@dataclass
class RawRecord:
    """
    One atomic raw record inside a raw result.

    例如：
    - 一个 alias 结果
    - 一个 disease association item
    - 一个 evidence item
    """

    record_id: Optional[str] = None
    category: Optional[str] = None

    payload: Dict[str, Any] = field(default_factory=dict)

    score: Optional[float] = None
    rank: Optional[int] = None

    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert RawRecord to dict.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RawRecord":
        """
        Build RawRecord from dict.
        """
        return cls(
            record_id=data.get("record_id"),
            category=data.get("category"),
            payload=data.get("payload", {}) or {},
            score=data.get("score"),
            rank=data.get("rank"),
            metadata=data.get("metadata", {}) or {},
        )


@dataclass
class RawResult:
    """
    Unified raw result object before normalization.

    这是 execute_tools_node 的典型输出对象之一。
    """

    result_id: str

    call_id: Optional[str] = None
    task_id: Optional[str] = None
    request_id: Optional[str] = None

    result_type: str = "generic"
    status: str = "completed"
    success: bool = True

    source: Optional[ResultSource] = None

    raw_payload: Any = None
    records: List[RawRecord] = field(default_factory=list)

    total_count: Optional[int] = None

    latency_ms: Optional[float] = None
    http_status: Optional[int] = None

    error_type: Optional[str] = None
    error_message: Optional[str] = None

    debug_info: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_record(self, record: RawRecord) -> None:
        """
        Add one atomic record into result.
        """
        self.records.append(record)
        if self.total_count is None:
            self.total_count = len(self.records)
        else:
            self.total_count = max(self.total_count, len(self.records))

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert RawResult to dict.
        """
        return {
            "result_id": self.result_id,
            "call_id": self.call_id,
            "task_id": self.task_id,
            "request_id": self.request_id,
            "result_type": self.result_type,
            "status": self.status,
            "success": self.success,
            "source": self.source.to_dict() if self.source else None,
            "raw_payload": self.raw_payload,
            "records": [item.to_dict() for item in self.records],
            "total_count": self.total_count,
            "latency_ms": self.latency_ms,
            "http_status": self.http_status,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "debug_info": self.debug_info,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RawResult":
        """
        Build RawResult from dict.
        """
        raw_source = data.get("source")
        source = ResultSource.from_dict(raw_source) if isinstance(raw_source, dict) else None

        records = [
            RawRecord.from_dict(item)
            for item in (data.get("records", []) or [])
        ]

        result = cls(
            result_id=data.get("result_id", ""),
            call_id=data.get("call_id"),
            task_id=data.get("task_id"),
            request_id=data.get("request_id"),
            result_type=data.get("result_type", "generic"),
            status=data.get("status", "completed"),
            success=bool(data.get("success", True)),
            source=source,
            raw_payload=data.get("raw_payload"),
            records=records,
            total_count=data.get("total_count"),
            latency_ms=data.get("latency_ms"),
            http_status=data.get("http_status"),
            error_type=data.get("error_type"),
            error_message=data.get("error_message"),
            debug_info=data.get("debug_info", {}) or {},
            metadata=data.get("metadata", {}) or {},
        )

        if result.total_count is None:
            result.total_count = len(result.records)

        return result


@dataclass
class RawResultBundle:
    """
    A bundle of raw results produced in one execution round.
    """

    results: List[RawResult] = field(default_factory=list)

    request_id: Optional[str] = None
    batch_id: Optional[str] = None

    status: str = "completed"
    success: bool = True

    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_result(self, result: RawResult) -> None:
        """
        Add one raw result into bundle.
        """
        self.results.append(result)

    def get_results_by_type(self, result_type: str) -> List[RawResult]:
        """
        Get results filtered by result_type.
        """
        return [item for item in self.results if item.result_type == result_type]

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert RawResultBundle to dict.
        """
        return {
            "results": [item.to_dict() for item in self.results],
            "request_id": self.request_id,
            "batch_id": self.batch_id,
            "status": self.status,
            "success": self.success,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RawResultBundle":
        """
        Build RawResultBundle from dict.
        """
        return cls(
            results=[
                RawResult.from_dict(item)
                for item in (data.get("results", []) or [])
            ],
            request_id=data.get("request_id"),
            batch_id=data.get("batch_id"),
            status=data.get("status", "completed"),
            success=bool(data.get("success", True)),
            metadata=data.get("metadata", {}) or {},
        )


# ----------------------------------------------------------------------
# Local test
# ----------------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("Raw Result Schema Test")
    print("=" * 60)

    source = ResultSource(
        tool_name="gene_alias_search_tool",
        endpoint_name="gene_alias_search",
        executor_name="DefaultGeneExecutor",
        service_name="gene_api_service",
        source_type="api",
        request_url="http://example.org/api/gene/alias",
        http_method="POST",
        metadata={"env": "local_test"},
    )

    record_1 = RawRecord(
        record_id="rec_001",
        category="alias",
        payload={"alias": "P53"},
        score=0.98,
        rank=1,
    )

    record_2 = RawRecord(
        record_id="rec_002",
        category="alias",
        payload={"alias": "BCC7"},
        score=0.95,
        rank=2,
    )

    raw_result = RawResult(
        result_id="result_001",
        call_id="call_001",
        task_id="task_001",
        request_id="req_001",
        result_type="gene_alias",
        status="completed",
        success=True,
        source=source,
        raw_payload={"aliases": ["P53", "BCC7"]},
        latency_ms=132.4,
        http_status=200,
        metadata={"source": "local_test"},
    )
    raw_result.add_record(record_1)
    raw_result.add_record(record_2)

    bundle = RawResultBundle(
        request_id="req_001",
        batch_id="batch_001",
        status="completed",
        success=True,
        metadata={"source": "local_test"},
    )
    bundle.add_result(raw_result)

    print("\nRawResult Object:")
    print(raw_result)

    raw_result_dict = raw_result.to_dict()
    print("\nRawResult Dict:")
    print(raw_result_dict)

    restored_result = RawResult.from_dict(raw_result_dict)
    print("\nRestored RawResult:")
    print(restored_result)

    print("\nRawResultBundle Object:")
    print(bundle)

    bundle_dict = bundle.to_dict()
    print("\nRawResultBundle Dict:")
    print(bundle_dict)

    restored_bundle = RawResultBundle.from_dict(bundle_dict)
    print("\nRestored RawResultBundle:")
    print(restored_bundle)

    print("\nFiltered Results By Type = 'gene_alias':")
    for item in restored_bundle.get_results_by_type("gene_alias"):
        print("-", item.result_id, item.result_type, item.total_count)