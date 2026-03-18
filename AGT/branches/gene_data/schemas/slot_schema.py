#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Gene Data Slot Schema

slot_schema.py

定义 gene_data branch 在 slot filling 阶段使用的结构化对象。

用途：
1. 表示 planner / tool execution 所需的参数槽位
2. 表示槽位是否已填充、来源、置信度
3. 为 build_plan_node 提供统一输入
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class SlotValue:
    """
    One candidate value for a slot.

    例如：
    slot_name = "gene_symbol"
    value = "TP53"
    source = "parsed_query"
    """

    value: Any

    normalized_value: Optional[Any] = None
    source: Optional[str] = None
    confidence: float = 1.0

    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert SlotValue to dict.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SlotValue":
        """
        Build SlotValue from dict.
        """
        return cls(
            value=data.get("value"),
            normalized_value=data.get("normalized_value"),
            source=data.get("source"),
            confidence=float(data.get("confidence", 1.0)),
            metadata=data.get("metadata", {}) or {},
        )


@dataclass
class Slot:
    """
    One slot definition.

    例如：
    - gene_symbol
    - disease_name
    - variant_id
    - association_type
    """

    name: str

    required: bool = False
    filled: bool = False

    values: List[SlotValue] = field(default_factory=list)
    selected_value: Optional[SlotValue] = None

    description: Optional[str] = None
    expected_type: Optional[str] = None

    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_value(self, value: SlotValue) -> None:
        """
        Add one candidate value into slot.
        """
        self.values.append(value)
        self.filled = len(self.values) > 0

        if self.selected_value is None:
            self.selected_value = value

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert Slot to dict.
        """
        return {
            "name": self.name,
            "required": self.required,
            "filled": self.filled,
            "values": [item.to_dict() for item in self.values],
            "selected_value": self.selected_value.to_dict() if self.selected_value else None,
            "description": self.description,
            "expected_type": self.expected_type,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Slot":
        """
        Build Slot from dict.
        """
        values = [
            SlotValue.from_dict(item)
            for item in (data.get("values", []) or [])
        ]

        selected_raw = data.get("selected_value")
        selected_value = (
            SlotValue.from_dict(selected_raw)
            if isinstance(selected_raw, dict)
            else None
        )

        slot = cls(
            name=data.get("name", ""),
            required=bool(data.get("required", False)),
            filled=bool(data.get("filled", False)),
            values=values,
            selected_value=selected_value,
            description=data.get("description"),
            expected_type=data.get("expected_type"),
            metadata=data.get("metadata", {}) or {},
        )

        if not slot.filled:
            slot.filled = len(slot.values) > 0

        if slot.selected_value is None and slot.values:
            slot.selected_value = slot.values[0]

        return slot


@dataclass
class SlotBundle:
    """
    A collection of slots for one parsed request.

    这是 slot filling 阶段的主要输出对象。
    """

    slots: Dict[str, Slot] = field(default_factory=dict)

    is_complete: bool = False
    missing_required_slots: List[str] = field(default_factory=list)

    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_slot(self, slot: Slot) -> None:
        """
        Register one slot into bundle.
        """
        self.slots[slot.name] = slot
        self.refresh_status()

    def get_slot(self, name: str) -> Optional[Slot]:
        """
        Get slot by name.
        """
        return self.slots.get(name)

    def refresh_status(self) -> None:
        """
        Refresh bundle completion status.
        """
        missing: List[str] = []

        for slot_name, slot in self.slots.items():
            if slot.required and not slot.filled:
                missing.append(slot_name)

        self.missing_required_slots = missing
        self.is_complete = len(missing) == 0

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert SlotBundle to dict.
        """
        return {
            "slots": {name: slot.to_dict() for name, slot in self.slots.items()},
            "is_complete": self.is_complete,
            "missing_required_slots": self.missing_required_slots,
            "confidence": self.confidence,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SlotBundle":
        """
        Build SlotBundle from dict.
        """
        raw_slots = data.get("slots", {}) or {}
        slots = {
            name: Slot.from_dict(slot_data)
            for name, slot_data in raw_slots.items()
        }

        bundle = cls(
            slots=slots,
            is_complete=bool(data.get("is_complete", False)),
            missing_required_slots=data.get("missing_required_slots", []) or [],
            confidence=float(data.get("confidence", 1.0)),
            metadata=data.get("metadata", {}) or {},
        )

        bundle.refresh_status()
        return bundle


# ----------------------------------------------------------------------
# Local test
# ----------------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("Slot Schema Test")
    print("=" * 60)

    gene_slot = Slot(
        name="gene_symbol",
        required=True,
        description="Primary gene symbol for query",
        expected_type="gene",
    )
    gene_slot.add_value(
        SlotValue(
            value="TP53",
            normalized_value="TP53",
            source="parsed_query",
            confidence=0.99,
        )
    )

    disease_slot = Slot(
        name="disease_name",
        required=False,
        description="Optional disease constraint",
        expected_type="disease",
    )
    disease_slot.add_value(
        SlotValue(
            value="乳腺癌",
            normalized_value="breast cancer",
            source="semantic_frame",
            confidence=0.94,
        )
    )

    bundle = SlotBundle(confidence=0.96, metadata={"source": "local_test"})
    bundle.add_slot(gene_slot)
    bundle.add_slot(disease_slot)

    print("\nSlotBundle Object:")
    print(bundle)

    bundle_dict = bundle.to_dict()
    print("\nSlotBundle Dict:")
    print(bundle_dict)

    restored = SlotBundle.from_dict(bundle_dict)
    print("\nRestored SlotBundle:")
    print(restored)