"""USB orders and physical output-hole assignments for the live workcell."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from typing import Any

from sim2real import live_scene

SLOTS = tuple(range(12))


def numbers(values: object) -> tuple[int, ...]:
    """Validate a zero-based, non-repeating list without coercing booleans."""
    if (
        not isinstance(values, list)
        or any(type(item) is not int or item not in SLOTS for item in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError("编号须为 0 到 11 的整数，且不能重复")
    return tuple(values)


def physical(index: int, mapping: tuple[int, ...]) -> int:
    """Find the physical hole for a stable source index."""
    return mapping.index(index)


def logical_slot(
    slot: tuple[int, int], mapping: tuple[int, ...]
) -> tuple[int, int]:
    """Index an observed physical hole by the USB assigned to it."""
    return divmod(mapping[slot[0] * 4 + slot[1]], 4)


def load_mapping(path: Path) -> tuple[int, ...]:
    """Restore a previous partial batch before interpreting occupancy."""
    if not path.exists():
        return SLOTS
    mapping = numbers(json.loads(path.read_text(encoding="utf-8")))
    if len(mapping) != len(SLOTS):
        raise ValueError("下料盘映射不完整")
    return mapping


def save_mapping(path: Path, mapping: tuple[int, ...]) -> None:
    """Commit a complete permutation before the first pickup."""
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(mapping), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclasses.dataclass(frozen=True)
class Inventory:
    """Validated physical inventory at an empty-gripper checkpoint."""

    source: tuple[int, ...]
    detector: int | None
    occupied: tuple[int, ...]
    mapping: tuple[int, ...]

    @classmethod
    def read(
        cls, scene: live_scene.Observation, mapping: tuple[int, ...]
    ) -> Inventory:
        """Convert source identities to the actual visible hole numbers."""
        locations = [scene.objects[f"usb_{index}"].location for index in SLOTS]
        detector = scene.occupant("detector")
        return cls(
            tuple(index for index in SLOTS if locations[index] == "source"),
            locations.index("detector") if detector else None,
            tuple(
                hole for hole in SLOTS if locations[mapping[hole]] == "output"
            ),
            mapping,
        )

    def plan(self, request: dict[str, Any]) -> Plan:
        """Reserve occupied holes and complete an unambiguous permutation."""
        sources = numbers(request.get("source", []))
        outputs = numbers(request.get("output", []))
        remaining = request.get("remaining", True)
        if type(remaining) is not bool:
            raise ValueError("请指定是否继续其余 USB")
        if not set(sources).issubset(self.source):
            raise ValueError("所选源槽没有可用 USB")
        if set(outputs).intersection(self.occupied):
            raise ValueError("下料孔已占用")
        first = () if self.detector is None else (self.detector,)
        order = (
            first
            + sources
            + tuple(index for index in self.source if index not in sources)
        )
        count = len(order) if remaining else len(first) + len(sources)
        if not remaining and not first and not sources and outputs:
            count = len(outputs)
        if len(outputs) > count or not count:
            raise ValueError("下料孔数量与待处理 USB 不匹配")
        assigned = {hole: self.mapping[hole] for hole in self.occupied}
        assigned.update(zip(outputs, order))
        pending = order[len(outputs) :]
        for index in pending:
            if index not in assigned:
                assigned[index] = index
        free = [hole for hole in SLOTS if hole not in assigned]
        displaced = [
            index for index in pending if index not in assigned.values()
        ]
        assigned.update(zip(free, displaced, strict=True))
        mapping = tuple(assigned[hole] for hole in SLOTS)
        return Plan(order[:count], mapping)


@dataclasses.dataclass(frozen=True)
class Plan:
    """A finite source queue and a bijection from holes to USB identities."""

    order: tuple[int, ...]
    mapping: tuple[int, ...]

    def pairs(self) -> list[list[int]]:
        """Return assignments in execution order for confirmation."""
        return [[index, physical(index, self.mapping)] for index in self.order]
