#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.output package exports

统一导出 gene_data branch 的 output builder 组件。

包含：

EvidenceIndex
-------------
- EvidenceIndexBuilder
- EvidenceIndexBuilderError

Citation
--------
- CitationMapper
- CitationMapperError
- build_citation_map
- build_citations_from_evidence_index
- build_citation_lookup

Response
--------
- build_gene_data_output
- build_rule_based_answer
"""

# ---------------------------------------------------------------------
# Evidence index builders
# ---------------------------------------------------------------------

from .evidence_index_builder import (
    EvidenceIndexBuilder,
    EvidenceIndexBuilderError,
)


# ---------------------------------------------------------------------
# Citation mapper
# ---------------------------------------------------------------------

from .citation_mapper import (
    CitationMapper,
    CitationMapperError,
    build_citation_map,
    build_citations_from_evidence_index,
    build_citation_lookup,
)


# ---------------------------------------------------------------------
# Response builder
# ---------------------------------------------------------------------

from .response_builder import (
    build_gene_data_output,
    build_rule_based_answer,
)


# ---------------------------------------------------------------------
# Public exports
# ---------------------------------------------------------------------

__all__ = [

    # Evidence index
    "EvidenceIndexBuilder",
    "EvidenceIndexBuilderError",

    # Citation
    "CitationMapper",
    "CitationMapperError",
    "build_citation_map",
    "build_citations_from_evidence_index",
    "build_citation_lookup",

    # Response
    "build_gene_data_output",
    "build_rule_based_answer",
]