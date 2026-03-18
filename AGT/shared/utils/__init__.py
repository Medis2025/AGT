#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
shared.utils package exports

统一导出 AGT 通用工具函数
"""

from .id_utils import (
    generate_uuid,
    generate_short_id,
    generate_prefixed_id,
    generate_entity_id,
    generate_edge_id,
    generate_evidence_id,
)

from .json_utils import (
    load_json,
    save_json,
    dumps_json,
    loads_json,
    pretty_print_json,
)

from .text_utils import (
    normalize_text,
    lowercase_text,
    truncate_text,
    remove_special_characters,
    contains_keyword,
    split_sentences,
)

from .time_utils import (
    now,
    now_iso,
    now_timestamp,
    now_millis,
    format_time,
    parse_iso_time,
    elapsed_seconds,
)

from .validation_utils import (
    is_not_empty,
    require_fields,
    validate_type,
    validate_optional_type,
    validate_string_length,
    validate_in_choices,
)

__all__ = [

    # id utils
    "generate_uuid",
    "generate_short_id",
    "generate_prefixed_id",
    "generate_entity_id",
    "generate_edge_id",
    "generate_evidence_id",

    # json utils
    "load_json",
    "save_json",
    "dumps_json",
    "loads_json",
    "pretty_print_json",

    # text utils
    "normalize_text",
    "lowercase_text",
    "truncate_text",
    "remove_special_characters",
    "contains_keyword",
    "split_sentences",

    # time utils
    "now",
    "now_iso",
    "now_timestamp",
    "now_millis",
    "format_time",
    "parse_iso_time",
    "elapsed_seconds",

    # validation utils
    "is_not_empty",
    "require_fields",
    "validate_type",
    "validate_optional_type",
    "validate_string_length",
    "validate_in_choices",
]


if __name__ == "__main__":
    print("=== shared.utils package ===")

    print("\nExported utilities:")
    for name in __all__:
        print("-", name)

    print("\nExample usage:")
    print("from AGT.shared.utils import generate_entity_id")
    print("from AGT.shared.utils import load_json")
    print("from AGT.shared.utils import normalize_text")