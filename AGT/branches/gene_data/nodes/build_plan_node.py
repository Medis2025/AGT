#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Gene Data Build Plan Node

build_plan_node.py

职责：
1. 读取 state.parsed_query
2. 将 query_units 转换为 ExecutionPlan
3. 为每个 query unit 生成对应 PlanTask
4. 写回 state.plan

当前版本：
- 采用规则式 task mapping
- 生成最小可执行顺序计划
- 不处理复杂依赖图
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from AGT.branches.gene_data.schemas.state_schema import GeneDataState
from AGT.branches.gene_data.schemas.parsed_query_schema import ParsedQuery, QueryUnit
from AGT.branches.gene_data.schemas.plan_schema import (
    ExecutionPlan,
    PlanTask,
    PlanDependency,
)


class BuildPlanNode:
    """
    Build execution plan from parsed query.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, state: GeneDataState) -> GeneDataState:
        """
        Execute build_plan node.
        """
        self._validate_state(state)

        parsed_query = state.parsed_query
        tasks = self._build_tasks(parsed_query)
        dependencies = self._build_dependencies(tasks)

        plan = ExecutionPlan(
            tasks=tasks,
            dependencies=dependencies,
            execution_mode="sequential",
            status="ready",
            is_valid=len(tasks) > 0,
            confidence=self._estimate_plan_confidence(parsed_query, tasks),
            metadata={
                "planner": "rule_based_v1",
                "task_count": len(tasks),
                "dependency_count": len(dependencies),
            },
        )

        state.plan = plan
        state.status = "plan_built"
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
        Validate state object.
        """
        if state is None:
            raise ValueError("BuildPlanNode received empty state.")

        if not isinstance(state, GeneDataState):
            raise TypeError(
                f"BuildPlanNode expects GeneDataState, got {type(state).__name__}."
            )

        if state.parsed_query is None:
            raise ValueError("GeneDataState.parsed_query cannot be None for build_plan.")

        if not isinstance(state.parsed_query, ParsedQuery):
            raise TypeError(
                f"BuildPlanNode expects ParsedQuery, got {type(state.parsed_query).__name__}."
            )

    # ------------------------------------------------------------------
    # Core planning logic
    # ------------------------------------------------------------------

    def _build_tasks(self, parsed_query: ParsedQuery) -> List[PlanTask]:
        """
        Build plan tasks from parsed query units.
        """
        tasks: List[PlanTask] = []
        seen_keys = set()

        query_units = parsed_query.query_units or []

        if not query_units:
            # fallback: make one weak generic task
            task = PlanTask(
                task_id="task_001",
                task_name="generic_gene_search",
                tool_name="gene_search_tool",
                action="search_gene",
                parameters={
                    "query": parsed_query.raw_query,
                    "constraints": parsed_query.constraints,
                },
                priority=100,
                description="Fallback generic gene search task",
                confidence=0.60,
                metadata={"generated_from": "fallback"},
            )
            return [task]

        for idx, unit in enumerate(query_units, start=1):
            task_name, tool_name, action, priority = self._map_query_unit_to_task(unit)

            parameters = self._build_task_parameters(unit, parsed_query)

            dedup_key = (
                task_name,
                tool_name,
                action,
                tuple(sorted(parameters.items(), key=lambda x: x[0])),
            )

            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            task = PlanTask(
                task_id=f"task_{idx:03d}",
                task_name=task_name,
                tool_name=tool_name,
                action=action,
                parameters=parameters,
                priority=priority,
                status="pending",
                depends_on=[],
                optional=False,
                retryable=True,
                description=f"Generated from query unit: entity={unit.entity_text}, intent={unit.intent}",
                confidence=0.90,
                metadata={
                    "generated_from": "query_unit",
                    "entity_text": unit.entity_text,
                    "intent": unit.intent,
                    "entity_type": unit.entity_type,
                },
            )
            tasks.append(task)

        # 按 priority 排序后，重新稳定 task_id（可选）
        tasks = sorted(tasks, key=lambda item: item.priority)
        for idx, task in enumerate(tasks, start=1):
            task.task_id = f"task_{idx:03d}"

        return tasks

    def _map_query_unit_to_task(
        self,
        unit: QueryUnit,
    ) -> Tuple[str, str, str, int]:
        """
        Map one QueryUnit to (task_name, tool_name, action, priority).
        """
        intent = unit.intent

        mapping = {
            "alias_search": (
                "gene_alias_search",
                "gene_alias_search_tool",
                "search_alias",
                10,
            ),
            "disease_association": (
                "gene_disease_association_search",
                "gene_disease_association_tool",
                "search_association",
                20,
            ),
            "evidence_search": (
                "gene_evidence_search",
                "gene_evidence_search_tool",
                "search_evidence",
                30,
            ),
            "gene_search": (
                "generic_gene_search",
                "gene_search_tool",
                "search_gene",
                40,
            ),
        }

        return mapping.get(
            intent,
            (
                "generic_gene_search",
                "gene_search_tool",
                "search_gene",
                100,
            ),
        )

    def _build_task_parameters(
        self,
        unit: QueryUnit,
        parsed_query: ParsedQuery,
    ) -> Dict[str, Any]:
        """
        Build parameters for one task.
        """
        params: Dict[str, Any] = {}

        if unit.entity_text:
            # 当前默认 entity 是 gene symbol
            params["gene_symbol"] = unit.normalized_entity or unit.entity_text

        if unit.constraints:
            params.update(unit.constraints)

        # 某些 planner 也会保留原 query 供 executor 或 debug 使用
        params["raw_query"] = parsed_query.raw_query

        return params

    def _build_dependencies(self, tasks: List[PlanTask]) -> List[PlanDependency]:
        """
        Build simple dependencies between tasks.

        当前版本策略：
        - alias_search 可作为上游
        - disease_association / evidence_search 可软依赖 alias_search
        """
        dependencies: List[PlanDependency] = []

        alias_task_ids = [
            task.task_id
            for task in tasks
            if task.task_name == "gene_alias_search"
        ]

        for task in tasks:
            if task.task_name in {
                "gene_disease_association_search",
                "gene_evidence_search",
            } and alias_task_ids:
                # 简单挂第一个 alias task
                upstream = alias_task_ids[0]
                if upstream != task.task_id:
                    task.depends_on.append(upstream)
                    dependencies.append(
                        PlanDependency(
                            upstream_task_id=upstream,
                            downstream_task_id=task.task_id,
                            dependency_type="soft",
                            description="Alias search may improve downstream normalization",
                            metadata={"planner": "rule_based_v1"},
                        )
                    )

        return dependencies

    def _estimate_plan_confidence(
        self,
        parsed_query: ParsedQuery,
        tasks: List[PlanTask],
    ) -> float:
        """
        Estimate simple plan confidence.
        """
        if parsed_query.query_units and tasks:
            return 0.93
        if tasks:
            return 0.75
        return 0.40


# ----------------------------------------------------------------------
# Local test
# ----------------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("BuildPlanNode Test")
    print("=" * 60)

    from AGT.branches.gene_data.schemas.request_schema import GeneDataRequest
    from AGT.branches.gene_data.schemas.state_schema import GeneDataState
    from AGT.branches.gene_data.schemas.parsed_query_schema import ParsedQuery, QueryUnit

    request = GeneDataRequest(
        query="查 TP53 和 BRCA1 的别名及相关疾病，重点看乳腺癌",
        user_id="demo_user",
        source="local_test",
    )

    parsed_query = ParsedQuery(
        raw_query=request.query,
        entities=["TP53", "BRCA1"],
        intents=["alias_search", "disease_association"],
        query_units=[
            QueryUnit(
                entity_text="TP53",
                intent="alias_search",
                entity_type="gene",
                normalized_entity="TP53",
            ),
            QueryUnit(
                entity_text="TP53",
                intent="disease_association",
                entity_type="gene",
                normalized_entity="TP53",
                constraints={"focus": "乳腺癌"},
            ),
            QueryUnit(
                entity_text="BRCA1",
                intent="alias_search",
                entity_type="gene",
                normalized_entity="BRCA1",
            ),
            QueryUnit(
                entity_text="BRCA1",
                intent="disease_association",
                entity_type="gene",
                normalized_entity="BRCA1",
                constraints={"focus": "乳腺癌"},
            ),
        ],
        constraints={"focus": "乳腺癌"},
        semantic_tags=["multi_entity", "multi_intent", "gene_query"],
        needs_disambiguation=False,
        confidence=0.92,
        metadata={"source": "local_test"},
    )

    state = GeneDataState(
        request=request,
        branch_name="gene_data",
        status="query_parsed",
        parsed_query=parsed_query,
    )

    node = BuildPlanNode(config={"debug": True})
    new_state = node.run(state)

    print("\nExecution Plan Object:")
    print(new_state.plan)

    print("\nExecution Plan Dict:")
    print(new_state.plan.to_dict() if new_state.plan else None)

    print("\nTasks In Priority Order:")
    if new_state.plan:
        for task in new_state.plan.get_tasks_in_priority_order():
            print(
                f"- {task.task_id} | {task.task_name} | {task.tool_name} | "
                f"priority={task.priority} | depends_on={task.depends_on}"
            )

    print("\nState Status:")
    print(new_state.status)