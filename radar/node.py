from __future__ import annotations
from dataclasses import dataclass

@dataclass(order=True, slots=True, frozen=False)
class Node:
    # order=True uses field order for comparisons.
    # Put -val first so default ascending order becomes "val descending".
    _neg_val: float
    key: int
    val: float

    def __init__(self, key: int, val: float):
        self.key = key
        self.val = val
        self._neg_val = -val  # keeps comparisons fast

    def __repr__(self) -> str:
        return f"Node {self.key}: {self.val}"




