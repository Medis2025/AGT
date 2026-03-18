#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Gene Data Tool Schema

tool_schema.py

定义 gene_data branch 在 tool 调用层使用的结构化对象。

用途：
1. 表示 planner 生成后的 tool call
2. 表示 tool registry / executor 统一消费的输入
3. 表示 tool execution 的统一返回结构
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class ToolSpec:
    """
    Static specification of one tool.

    例如：
    - gene_alias_search_tool
    - gene_obscure_search_tool
    """

    tool_name: str
    description: Optional[str] = None

    version: Optional[str] = None
    endpoint_name: Optional[str] = None

    supported_actions: List[str] = field(default_factory=list)
    required_parameters: List[str] = field(default_factory=list)
    optional_parameters: List[str] = field(default_factory=list)

    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert ToolSpec to dict.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ToolSpec":
        """
        Build ToolSpec from dict.
        """
        return cls(
            tool_name=data.get("tool_name", ""),
            description=data.get("description"),
            version=data.get("version"),
            endpoint_name=data.get("endpoint_name"),
            supported_actions=data.get("supported_actions", []) or [],
            required_parameters=data.get("required_parameters", []) or [],
            optional_parameters=data.get("optional_parameters", []) or [],
            metadata=data.get("metadata", {}) or {},
        )


@dataclass
class ToolCall:
    """
    One executable tool call.

    通常由 planner / build_plan_node 生成，
    再由 execute_tools_node / registry / executor 消费。
    """

    call_id: str
    tool_name: str

    action: Optional[str] = None
    parameters: Dict[str, Any] = field(default_factory=dict)

    related_task_id: Optional[str] = None
    request_id: Optional[str] = None

    priority: int = 100
    status: str = "pending"

    retry_count: int = 0
    max_retries: int = 0

    timeout_seconds: Optional[float] = None
    confidence: float = 1.0

    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert ToolCall to dict.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ToolCall":
        """
        Build ToolCall from dict.
        """
        return cls(
            call_id=data.get("call_id", ""),
            tool_name=data.get("tool_name", ""),
            action=data.get("action"),
            parameters=data.get("parameters", {}) or {},
            related_task_id=data.get("related_task_id"),
            request_id=data.get("request_id"),
            priority=int(data.get("priority", 100)),
            status=data.get("status", "pending"),
            retry_count=int(data.get("retry_count", 0)),
            max_retries=int(data.get("max_retries", 0)),
            timeout_seconds=data.get("timeout_seconds"),
            confidence=float(data.get("confidence", 1.0)),
            metadata=data.get("metadata", {}) or {},
        )


@dataclass
class ToolResult:
    """
    Unified result of one tool execution.
    """

    call_id: str
    tool_name: str

    success: bool = True
    status: str = "completed"

    raw_payload: Any = None
    parsed_payload: Optional[Dict[str, Any]] = None

    error_type: Optional[str] = None
    error_message: Optional[str] = None

    latency_ms: Optional[float] = None
    http_status: Optional[int] = None

    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert ToolResult to dict.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ToolResult":
        """
        Build ToolResult from dict.
        """
        return cls(
            call_id=data.get("call_id", ""),
            tool_name=data.get("tool_name", ""),
            success=bool(data.get("success", True)),
            status=data.get("status", "completed"),
            raw_payload=data.get("raw_payload"),
            parsed_payload=data.get("parsed_payload"),
            error_type=data.get("error_type"),
            error_message=data.get("error_message"),
            latency_ms=data.get("latency_ms"),
            http_status=data.get("http_status"),
            metadata=data.get("metadata", {}) or {},
        )


@dataclass
class ToolBatch:
    """
    A batch of tool calls for one execution round.
    """

    tool_calls: List[ToolCall] = field(default_factory=list)

    batch_id: Optional[str] = None
    request_id: Optional[str] = None

    execution_mode: str = "sequential"   # sequential / parallel / hybrid
    status: str = "ready"

    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_call(self, tool_call: ToolCall) -> None:
        """
        Add one tool call into batch.
        """
        self.tool_calls.append(tool_call)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert ToolBatch to dict.
        """
        return {
            "tool_calls": [item.to_dict() for item in self.tool_calls],
            "batch_id": self.batch_id,
            "request_id": self.request_id,
            "execution_mode": self.execution_mode,
            "status": self.status,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ToolBatch":
        """
        Build ToolBatch from dict.
        """
        return cls(
            tool_calls=[
                ToolCall.from_dict(item)
                for item in (data.get("tool_calls", []) or [])
            ],
            batch_id=data.get("batch_id"),
            request_id=data.get("request_id"),
            execution_mode=data.get("execution_mode", "sequential"),
            status=data.get("status", "ready"),
            metadata=data.get("metadata", {}) or {},
        )


# ----------------------------------------------------------------------
# Local test
# ----------------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("Tool Schema Test")
    print("=" * 60)

    spec = ToolSpec(
        tool_name="gene_alias_search_tool",
        description="Search aliases for a gene symbol",
        version="v1",
        endpoint_name="gene_alias_search",
        supported_actions=["search_alias"],
        required_parameters=["gene_symbol"],
        optional_parameters=["species"],
        metadata={"owner": "gene_data_branch"},
    )

    call_1 = ToolCall(
        call_id="call_001",
        tool_name="gene_alias_search_tool",
        action="search_alias",
        parameters={"gene_symbol": "TP53"},
        related_task_id="task_001",
        request_id="req_001",
        priority=10,
        status="pending",
        max_retries=2,
        timeout_seconds=10.0,
        confidence=0.98,
    )

    call_2 = ToolCall(
        call_id="call_002",
        tool_name="gene_disease_association_tool",
        action="search_association",
        parameters={
            "gene_symbol": "TP53",
            "disease_name": "breast cancer",
        },
        related_task_id="task_002",
        request_id="req_001",
        priority=20,
        status="pending",
        max_retries=1,
        timeout_seconds=15.0,
        confidence=0.94,
    )

    batch = ToolBatch(
        batch_id="batch_001",
        request_id="req_001",
        execution_mode="sequential",
        status="ready",
        metadata={"source": "local_test"},
    )
    batch.add_call(call_1)
    batch.add_call(call_2)

    result = ToolResult(
        call_id="call_001",
        tool_name="gene_alias_search_tool",
        success=True,
        status="completed",
        raw_payload={"aliases": ["P53", "BCC7", "LFS1"]},
        parsed_payload={"alias_count": 3},
        latency_ms=124.5,
        http_status=200,
        metadata={"executor": "default_executor"},
    )

    print("\nToolSpec Object:")
    print(spec)

    print("\nToolBatch Object:")
    print(batch)

    batch_dict = batch.to_dict()
    print("\nToolBatch Dict:")
    print(batch_dict)

    restored_batch = ToolBatch.from_dict(batch_dict)
    print("\nRestored ToolBatch:")
    print(restored_batch)

    print("\nToolResult Object:")
    print(result)

    result_dict = result.to_dict()
    print("\nToolResult Dict:")
    print(result_dict)

    restored_result = ToolResult.from_dict(result_dict)
    print("\nRestored ToolResult:")
    print(restored_result)