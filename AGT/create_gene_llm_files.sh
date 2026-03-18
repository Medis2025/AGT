#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# AGT / gene_data LLM-enhanced parallel path skeleton creator
# 只新增文件，不修改已有文件
# 建议放在: /cluster/home/gw/Backend_project/AGT/create_gene_data_llm_files.sh
# ============================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "[INFO] ROOT_DIR = $ROOT_DIR"

# ------------------------------------------------------------
# Directories to create
# ------------------------------------------------------------
DIRS=(
  "branches/gene_data/llm"
  "branches/gene_data/nodes"
  "branches/gene_data/output"
  "branches/gene_data/prompts"
  "branches/gene_data/runtime"
  "branches/gene_data/schemas"
  "branches/gene_data/tests"
)

for d in "${DIRS[@]}"; do
  mkdir -p "$d"
done

# ------------------------------------------------------------
# Files to create
# 只创建不存在的文件；已存在则跳过
# ------------------------------------------------------------
FILES=(
  "branches/gene_data/llm/__init__.py"
  "branches/gene_data/llm/gene_llm_adapter.py"

  "branches/gene_data/nodes/llm_parse_query_node.py"
  "branches/gene_data/nodes/build_evidence_index_node.py"
  "branches/gene_data/nodes/llm_compose_answer_node.py"
  "branches/gene_data/nodes/build_view_model_node.py"
  "branches/gene_data/nodes/validate_citation_node.py"

  "branches/gene_data/output/evidence_index_builder.py"
  "branches/gene_data/output/foldable_view_builder.py"
  "branches/gene_data/output/citation_mapper.py"

  "branches/gene_data/prompts/compose_answer_prompt.py"

  "branches/gene_data/runtime/gene_data_llm_runtime.py"

  "branches/gene_data/schemas/llm_parse_schema.py"
  "branches/gene_data/schemas/evidence_index_schema.py"
  "branches/gene_data/schemas/answer_schema.py"
  "branches/gene_data/schemas/view_schema.py"

  "branches/gene_data/tests/test_llm_parse_node.py"
  "branches/gene_data/tests/test_evidence_index_builder.py"
  "branches/gene_data/tests/test_compose_answer_node.py"
  "branches/gene_data/tests/test_llm_runtime.py"
)

create_file_if_missing() {
  local filepath="$1"

  if [[ -e "$filepath" ]]; then
    echo "[SKIP] already exists: $filepath"
    return 0
  fi

  cat > "$filepath" <<EOF
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Auto-created placeholder file.

Path:
$filepath

Status:
- created by create_gene_data_llm_files.sh
- placeholder only
- to be implemented later
"""

from __future__ import annotations


if __name__ == "__main__":
    print("placeholder: $(basename "$filepath")")
EOF

  echo "[CREATE] $filepath"
}

for f in "${FILES[@]}"; do
  create_file_if_missing "$f"
done

# ------------------------------------------------------------
# Summary
# ------------------------------------------------------------
echo
echo "============================================================"
echo "[DONE] gene_data LLM-enhanced skeleton files created"
echo "============================================================"
printf '%s\n' "${FILES[@]}"