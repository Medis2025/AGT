#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Gene Data Receive Request Node

receive_request_node.py

职责：
1. 接收 runtime 传入的 GeneDataState
2. 对 request 做基础校验
3. 对 query 做轻量清洗
4. 初始化 state 中的一些基础字段
5. 为后续 parse_query_node 做准备

说明：
- 本节点不负责复杂语义解析
- 本节点不负责 planner / tool 调用
- 只做“接收请求 + 基础标准化”
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, Optional

from AGT.branches.gene_data.schemas.request_schema import GeneDataRequest
from AGT.branches.gene_data.schemas.state_schema import GeneDataState


class ReceiveRequestNode:
    """
    First node of gene_data pipeline.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, state: GeneDataState) -> GeneDataState:
        """
        Execute receive_request node.
        """
        self._validate_state(state)
        self._validate_request(state.request)

        cleaned_query = self._clean_query(state.request.query)
        state.request.query = cleaned_query

        # 基础 meta 初始化
        state.meta.setdefault("request_received", True)
        state.meta.setdefault("request_received_at", time.time())
        state.meta.setdefault("original_query", cleaned_query)

        # 标记当前阶段完成
        state.status = "request_received"

        return state

    def invoke(self, state: GeneDataState) -> GeneDataState:
        """
        Alias of run().
        """
        return self.run(state)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate_state(self, state: Any) -> None:
        """
        Validate state object.
        """
        if state is None:
            raise ValueError("ReceiveRequestNode received empty state.")

        if not isinstance(state, GeneDataState):
            raise TypeError(
                f"ReceiveRequestNode expects GeneDataState, got {type(state).__name__}."
            )

    def _validate_request(self, request: Any) -> None:
        """
        Validate request object inside state.
        """
        if request is None:
            raise ValueError("GeneDataState.request cannot be None.")

        if not isinstance(request, GeneDataRequest):
            raise TypeError(
                f"ReceiveRequestNode expects GeneDataRequest, got {type(request).__name__}."
            )

        if not isinstance(request.query, str):
            raise TypeError("GeneDataRequest.query must be a string.")

        if not request.query.strip():
            raise ValueError("GeneDataRequest.query cannot be empty.")

    def _clean_query(self, query: str) -> str:
        """
        Light query normalization.

        当前只做轻量处理：
        - 去前后空白
        - 合并多余空格
        - 保留中文/英文混合查询原貌
        """
        query = query.strip()
        query = re.sub(r"\s+", " ", query)
        return query


# ----------------------------------------------------------------------
# Local test
# ----------------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("ReceiveRequestNode Test")
    print("=" * 60)

    from AGT.branches.gene_data.schemas.request_schema import GeneDataRequest
    from AGT.branches.gene_data.schemas.state_schema import GeneDataState

    request = GeneDataRequest(
        query="   查   TP53   的别名 和 相关疾病   ",
        user_id="demo_user",
        source="local_test",
    )

    state = GeneDataState(
        request=request,
        branch_name="gene_data",
        status="initialized",
    )

    node = ReceiveRequestNode(config={"debug": True})
    new_state = node.run(state)

    print("\nCleaned Query:")
    print(new_state.request.query)

    print("\nState Status:")
    print(new_state.status)

    print("\nState Meta:")
    print(new_state.meta)

    print("\nState Dict:")
    print(new_state.to_dict())