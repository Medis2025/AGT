#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.runtime package
"""

from .gene_data_runtime import GeneDataRuntime
from .gene_data_llm_runtime import GeneDataLLMRuntime

__all__ = [
    "GeneDataRuntime",
    "GeneDataLLMRuntime",
]