#!/usr/bin/env bash
set -e

echo "=== Creating API structure under app/ ==="

BASE_DIR="$(cd "$(dirname "$0")" && pwd)"

# Directories
API_DIR="$BASE_DIR/api"
SERVICES_DIR="$BASE_DIR/services"
SCHEMAS_DIR="$BASE_DIR/schemas"

mkdir -p "$API_DIR"
mkdir -p "$SERVICES_DIR"
mkdir -p "$SCHEMAS_DIR"

# Files to create
FILES=(
  "$API_DIR/__init__.py"
  "$API_DIR/gene_routes.py"
  "$SERVICES_DIR/__init__.py"
  "$SERVICES_DIR/gene_query_service.py"
  "$SCHEMAS_DIR/__init__.py"
  "$SCHEMAS_DIR/gene_api_schema.py"
)

echo "Creating files..."

for file in "${FILES[@]}"; do
  if [ -f "$file" ]; then
    echo "[SKIP] Already exists: $file"
  else
    touch "$file"
    echo "[OK] Created: $file"
  fi
done

echo "=== Done ==="