"""Conversion between design-file units and SI.

Design files give lengths in millimetres and angles in degrees; everything
from the geometry onwards is in metres and radians. Machines and studies
convert at the point they read a design value, with these helpers, so that
the factor lives in one place.
"""

from __future__ import annotations

import math
from typing import TypeVar

__all__ = ["MM", "DEG", "mm", "deg", "to_mm", "to_deg"]

MM = 1e-3  # metres in a millimetre
DEG = math.pi / 180.0  # radians in a degree

T = TypeVar("T")


def mm(value: T) -> T:
    """Millimetres to metres; a number or a NumPy array."""
    return value * MM  # type: ignore[operator]


def deg(value: T) -> T:
    """Degrees to radians; a number or a NumPy array."""
    return value * DEG  # type: ignore[operator]


def to_mm(value: T) -> T:
    """Metres to millimetres, for display and for files; a number or a NumPy array."""
    return value / MM  # type: ignore[operator]


def to_deg(value: T) -> T:
    """Radians to degrees, for display and for files; a number or a NumPy array."""
    return value / DEG  # type: ignore[operator]
