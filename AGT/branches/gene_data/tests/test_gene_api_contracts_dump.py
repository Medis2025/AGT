#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Contract test with response dumping.

功能：
1. 打印 response（可选）
2. 自动保存每个 endpoint 的返回结果
3. 用于检查数据结构（schema design 前必做）
"""

from __future__ import annotations

import os
import json
from datetime import datetime
from typing import Any, Dict, List

import pytest
import requests


BASE_URL = os.getenv("GENE_API_BASE_URL", "http://202.96.188.130:7575/api/v1").rstrip("/")
TIMEOUT = int(os.getenv("GENE_API_TIMEOUT", "20"))

# 👉 dump目录
DUMP_DIR = os.getenv("GENE_API_DUMP_DIR", "tests/_api_dumps")
os.makedirs(DUMP_DIR, exist_ok=True)

PRINT_RESPONSE = True  # 🔥 可开关


TEST_CASES: List[Dict[str, Any]] = [
    {
        "name": "gene_obscure_search",
        "path": "/test/gene/obscure/search",
        "payload": {"genename": "TP53"},
    },
    {
        "name": "gene_alias_search",
        "path": "/gene/ncbisymbols/test",
        "payload": {"genename": "TP53"},
    },
    {
        "name": "gene_position",
        "path": "/test/getgene/pos",
        "payload": {"genename": "TP53"},
    },
    {
        "name": "gene_summary",
        "path": "/test/getgene/summary",
        "payload": {"genename": "TP53"},
    },
    {
        "name": "gene_literature",
        "path": "/gene/pubmed/message",
        "payload": {
            "pubmedtype": "gene",
            "gene": "TP53",
            "disease": "",
            "year__gte": 0,
            "year__lte": 0,
            "dataorder": "-PubDate",
            "scoreorder": "",
            "limit": 10,
            "offset": 0,
        },
    },
    {
        "name": "gene_associated_diseases",
        "path": "/demo/associated_conditions/panel",
        "payload": {"genename": "TP53"},
    },
    {
        "name": "gene_related_phenotypes",
        "path": "/gene2hpo_new",
        "payload": {"genename": "TP53"},
    },
    {
        "name": "gene_lof_score",
        "path": "/lofgene_search",
        "payload": {"genename": "TP53"},
    },
    {
        "name": "gene_drug_connection",
        "path": "/gene2connection",
        "payload": {"genename": "TP53", "type": 1, "label": "snp"},
    },
]


def _post(path: str, payload: Dict[str, Any]) -> requests.Response:
    url = f"{BASE_URL}{path}"
    return requests.post(url, json=payload, timeout=TIMEOUT)


def _safe_json(resp: requests.Response) -> Any:
    try:
        return resp.json()
    except Exception:
        return {"_raw_text": resp.text}


def _dump(case_name: str, data: Any) -> None:
    """
    保存为 json + txt（方便人眼看）
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = os.path.join(DUMP_DIR, f"{case_name}_{ts}.json")
    txt_path = os.path.join(DUMP_DIR, f"{case_name}_{ts}.txt")

    # JSON
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    # TXT（更适合快速看结构）
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(data, indent=2, ensure_ascii=False))


@pytest.mark.parametrize("case", TEST_CASES, ids=[c["name"] for c in TEST_CASES])
def test_and_dump(case: Dict[str, Any]) -> None:
    resp = _post(case["path"], case["payload"])

    assert resp.status_code == 200, f"{case['name']} failed: {resp.text[:500]}"

    data = _safe_json(resp)

    # ✅ print（配合 pytest -s）
    if PRINT_RESPONSE:
        print("\n" + "=" * 80)
        print(f"[{case['name']}]")
        print(json.dumps(data, indent=2, ensure_ascii=False)[:2000])

    # ✅ dump
    _dump(case["name"], data)

    # ✅ 基础 contract
    assert data is not None