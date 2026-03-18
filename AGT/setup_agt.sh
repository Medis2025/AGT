#!/usr/bin/env bash
set -euo pipefail

# =========================
# AGT project scaffold setup
# =========================

ROOT="${1:-/cluster/home/gw/Backend_project/AGT}"

echo "Creating AGT scaffold at: $ROOT"

# -------------------------
# Directories
# -------------------------
mkdir -p \
  "$ROOT/app" \
  "$ROOT/branches/gene_data/runtime" \
  "$ROOT/branches/gene_data/nodes" \
  "$ROOT/branches/gene_data/schemas" \
  "$ROOT/branches/gene_data/router" \
  "$ROOT/branches/gene_data/planner" \
  "$ROOT/branches/gene_data/tools" \
  "$ROOT/branches/gene_data/normalize" \
  "$ROOT/branches/gene_data/output" \
  "$ROOT/branches/gene_data/prompts" \
  "$ROOT/branches/gene_data/memory" \
  "$ROOT/branches/gene_data/tests" \
  "$ROOT/branches/disease_data" \
  "$ROOT/branches/phenotype_data" \
  "$ROOT/branches/variant_data" \
  "$ROOT/branches/literature_data" \
  "$ROOT/branches/graph_data" \
  "$ROOT/runtimes" \
  "$ROOT/shared/llm" \
  "$ROOT/shared/http" \
  "$ROOT/shared/logging" \
  "$ROOT/shared/errors" \
  "$ROOT/shared/utils" \
  "$ROOT/shared/schemas" \
  "$ROOT/shared/constants" \
  "$ROOT/prompts" \
  "$ROOT/configs" \
  "$ROOT/scripts" \
  "$ROOT/tests" \
  "$ROOT/docs"

# -------------------------
# Files
# -------------------------
touch \
  "$ROOT/README.md" \
  \
  "$ROOT/app/__init__.py" \
  "$ROOT/app/main.py" \
  "$ROOT/app/settings.py" \
  "$ROOT/app/bootstrap.py" \
  \
  "$ROOT/branches/__init__.py" \
  \
  "$ROOT/branches/gene_data/__init__.py" \
  "$ROOT/branches/gene_data/README.md" \
  \
  "$ROOT/branches/gene_data/runtime/__init__.py" \
  "$ROOT/branches/gene_data/runtime/gene_data_runtime.py" \
  \
  "$ROOT/branches/gene_data/nodes/__init__.py" \
  "$ROOT/branches/gene_data/nodes/receive_request_node.py" \
  "$ROOT/branches/gene_data/nodes/parse_query_node.py" \
  "$ROOT/branches/gene_data/nodes/fill_slots_node.py" \
  "$ROOT/branches/gene_data/nodes/build_plan_node.py" \
  "$ROOT/branches/gene_data/nodes/execute_tools_node.py" \
  "$ROOT/branches/gene_data/nodes/normalize_results_node.py" \
  "$ROOT/branches/gene_data/nodes/assemble_output_node.py" \
  \
  "$ROOT/branches/gene_data/schemas/__init__.py" \
  "$ROOT/branches/gene_data/schemas/request_schema.py" \
  "$ROOT/branches/gene_data/schemas/parsed_query_schema.py" \
  "$ROOT/branches/gene_data/schemas/slot_schema.py" \
  "$ROOT/branches/gene_data/schemas/plan_schema.py" \
  "$ROOT/branches/gene_data/schemas/tool_schema.py" \
  "$ROOT/branches/gene_data/schemas/raw_result_schema.py" \
  "$ROOT/branches/gene_data/schemas/semantic_schema.py" \
  "$ROOT/branches/gene_data/schemas/output_schema.py" \
  "$ROOT/branches/gene_data/schemas/state_schema.py" \
  \
  "$ROOT/branches/gene_data/router/__init__.py" \
  "$ROOT/branches/gene_data/router/intent_router.py" \
  "$ROOT/branches/gene_data/router/rule_router.py" \
  "$ROOT/branches/gene_data/router/disambiguation_router.py" \
  \
  "$ROOT/branches/gene_data/planner/__init__.py" \
  "$ROOT/branches/gene_data/planner/plan_builder.py" \
  "$ROOT/branches/gene_data/planner/task_rules.py" \
  "$ROOT/branches/gene_data/planner/dependency_rules.py" \
  \
  "$ROOT/branches/gene_data/tools/__init__.py" \
  "$ROOT/branches/gene_data/tools/gene_api_client.py" \
  "$ROOT/branches/gene_data/tools/payload_builders.py" \
  "$ROOT/branches/gene_data/tools/executors.py" \
  "$ROOT/branches/gene_data/tools/registry.py" \
  "$ROOT/branches/gene_data/tools/endpoint_map.py" \
  \
  "$ROOT/branches/gene_data/normalize/__init__.py" \
  "$ROOT/branches/gene_data/normalize/entity_normalizer.py" \
  "$ROOT/branches/gene_data/normalize/association_normalizer.py" \
  "$ROOT/branches/gene_data/normalize/evidence_normalizer.py" \
  "$ROOT/branches/gene_data/normalize/score_normalizer.py" \
  "$ROOT/branches/gene_data/normalize/merge_normalizer.py" \
  \
  "$ROOT/branches/gene_data/output/__init__.py" \
  "$ROOT/branches/gene_data/output/gene_package_builder.py" \
  "$ROOT/branches/gene_data/output/response_builder.py" \
  "$ROOT/branches/gene_data/output/view_builder.py" \
  \
  "$ROOT/branches/gene_data/prompts/__init__.py" \
  "$ROOT/branches/gene_data/prompts/parse_query_prompt.py" \
  "$ROOT/branches/gene_data/prompts/slot_filling_prompt.py" \
  "$ROOT/branches/gene_data/prompts/final_response_prompt.py" \
  \
  "$ROOT/branches/gene_data/memory/__init__.py" \
  "$ROOT/branches/gene_data/memory/cache.py" \
  "$ROOT/branches/gene_data/memory/provenance.py" \
  "$ROOT/branches/gene_data/memory/state_store.py" \
  \
  "$ROOT/branches/gene_data/tests/__init__.py" \
  "$ROOT/branches/gene_data/tests/test_router.py" \
  "$ROOT/branches/gene_data/tests/test_planner.py" \
  "$ROOT/branches/gene_data/tests/test_registry.py" \
  "$ROOT/branches/gene_data/tests/test_executor.py" \
  "$ROOT/branches/gene_data/tests/test_normalize.py" \
  "$ROOT/branches/gene_data/tests/test_runtime.py" \
  \
  "$ROOT/branches/disease_data/.gitkeep" \
  "$ROOT/branches/phenotype_data/.gitkeep" \
  "$ROOT/branches/variant_data/.gitkeep" \
  "$ROOT/branches/literature_data/.gitkeep" \
  "$ROOT/branches/graph_data/.gitkeep" \
  \
  "$ROOT/runtimes/__init__.py" \
  "$ROOT/runtimes/base_runtime.py" \
  "$ROOT/runtimes/stateful_runtime.py" \
  "$ROOT/runtimes/runtime_context.py" \
  "$ROOT/runtimes/runtime_hooks.py" \
  \
  "$ROOT/shared/__init__.py" \
  \
  "$ROOT/shared/llm/__init__.py" \
  "$ROOT/shared/llm/client.py" \
  "$ROOT/shared/llm/prompt_runner.py" \
  "$ROOT/shared/llm/parser.py" \
  "$ROOT/shared/llm/response_formatter.py" \
  \
  "$ROOT/shared/http/__init__.py" \
  "$ROOT/shared/http/base_client.py" \
  "$ROOT/shared/http/session_manager.py" \
  "$ROOT/shared/http/retry.py" \
  "$ROOT/shared/http/timeout.py" \
  \
  "$ROOT/shared/logging/__init__.py" \
  "$ROOT/shared/logging/logger.py" \
  "$ROOT/shared/logging/trace.py" \
  \
  "$ROOT/shared/errors/__init__.py" \
  "$ROOT/shared/errors/exceptions.py" \
  "$ROOT/shared/errors/error_codes.py" \
  \
  "$ROOT/shared/utils/__init__.py" \
  "$ROOT/shared/utils/json_utils.py" \
  "$ROOT/shared/utils/text_utils.py" \
  "$ROOT/shared/utils/time_utils.py" \
  "$ROOT/shared/utils/validation_utils.py" \
  "$ROOT/shared/utils/id_utils.py" \
  \
  "$ROOT/shared/schemas/__init__.py" \
  "$ROOT/shared/schemas/base_schema.py" \
  "$ROOT/shared/schemas/entity_schema.py" \
  "$ROOT/shared/schemas/edge_schema.py" \
  "$ROOT/shared/schemas/evidence_schema.py" \
  "$ROOT/shared/schemas/score_schema.py" \
  "$ROOT/shared/schemas/provenance_schema.py" \
  \
  "$ROOT/shared/constants/__init__.py" \
  "$ROOT/shared/constants/task_names.py" \
  "$ROOT/shared/constants/tool_names.py" \
  "$ROOT/shared/constants/result_categories.py" \
  \
  "$ROOT/prompts/__init__.py" \
  "$ROOT/prompts/system_prompts.py" \
  "$ROOT/prompts/parsing_prompts.py" \
  "$ROOT/prompts/response_prompts.py" \
  \
  "$ROOT/configs/__init__.py" \
  "$ROOT/configs/env.yaml" \
  "$ROOT/configs/gene_api.yaml" \
  "$ROOT/configs/runtime.yaml" \
  "$ROOT/configs/llm.yaml" \
  "$ROOT/configs/defaults.yaml" \
  \
  "$ROOT/scripts/run_gene_data_branch.py" \
  "$ROOT/scripts/debug_gene_api.py" \
  "$ROOT/scripts/debug_runtime.py" \
  "$ROOT/scripts/smoke_test.py" \
  \
  "$ROOT/tests/__init__.py" \
  "$ROOT/tests/test_app_bootstrap.py" \
  "$ROOT/tests/test_shared_http.py" \
  "$ROOT/tests/test_shared_llm.py" \
  \
  "$ROOT/docs/architecture.md" \
  "$ROOT/docs/agt_overview.md" \
  "$ROOT/docs/gene_data_branch.md" \
  "$ROOT/docs/schemas.md" \
  "$ROOT/docs/prompts.md"

# -------------------------
# Optional minimal content
# -------------------------
cat > "$ROOT/README.md" << 'EOF'
# AGT

Agentic Gene Toolkit / Agentic Graph Toolkit scaffold.

Current first branch:
- gene_data
EOF

cat > "$ROOT/branches/gene_data/README.md" << 'EOF'
# Gene Data Branch

This branch is the first structured data branch in AGT.

Main flow:
request -> parse -> fill slots -> build plan -> execute tools -> normalize -> assemble output
EOF

echo "Done."
echo "Project scaffold created at: $ROOT"
echo
echo "Usage:"
echo "  bash setup_agt.sh"
echo "  bash setup_agt.sh /your/custom/path/AGT"