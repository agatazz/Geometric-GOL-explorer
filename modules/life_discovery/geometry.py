"""Geometry-aware representation and canonicalization of live-cell shapes."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from .engine import Coord


@dataclass(frozen=True)
class GeometryFeatures:
    area: int
    bbox: Tuple[int, int, int, int]
    bbox_aspect_ratio: float
    centroid: Tuple[float, float]
    perimeter: int
    convex_hull: Tuple[Tuple[int, int], ...]
    hull_area: float
    solidity: float
    reflection_symmetry: float
    rotation_symmetry: float
    holes: int
    moments: Dict[str, float]
    canonical_cells: Tuple[Coord, ...]
    canonical_hash: str


class GeometryAnalyzer:

    def analyze(self, cells: Iterable[Coord]) -> GeometryFeatures:
        cell_set = frozenset(cells)
        if not cell_set:
            raise ValueError("cannot analyze an empty shape")

        bbox = _bbox(cell_set)
        min_row, min_col, max_row, max_col = bbox
        height = max_row - min_row + 1
        width = max_col - min_col + 1
        centroid = _centroid(cell_set)
        hull = _convex_hull([(col, row) for row, col in cell_set])
        hull_area = _polygon_area(hull)
        canonical_cells = canonicalize(cell_set)

        return GeometryFeatures(
            area=len(cell_set),
            bbox=bbox,
            bbox_aspect_ratio=width / height,
            centroid=centroid,
            perimeter=_perimeter(cell_set),
            convex_hull=tuple((row, col) for col, row in hull),
            hull_area=hull_area,
            solidity=len(cell_set) / hull_area if hull_area else 1.0,
            reflection_symmetry=_best_reflection_symmetry(cell_set),
            rotation_symmetry=_rotation_symmetry(cell_set),
            holes=_count_holes(cell_set),
            moments=_moments(cell_set, centroid),
            canonical_cells=canonical_cells,
            canonical_hash=shape_hash(canonical_cells),
        )


def canonicalize(cells: Iterable[Coord]) -> Tuple[Coord, ...]:
    """output the normalized minimal reflection variant"""
    cell_tuple = tuple(cells)
    variants = [_normalize(transform) for transform in _dihedral_transforms(cell_tuple)]
    return min(variants)


def shape_hash(canonical_cells: Sequence[Coord]) -> str:
    payload = ";".join(f"{row},{col}" for row, col in canonical_cells)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _dihedral_transforms(cells: Sequence[Coord]) -> List[List[Coord]]:
    transforms = []
    for row, col in cells:
        transforms.append(
            [
                (row, col),
                (row, -col),
                (-row, col),
                (-row, -col),
                (col, row),
                (col, -row),
                (-col, row),
                (-col, -row),
            ]
        )
    return [[cell_variants[index] for cell_variants in transforms] for index in range(8)]


def _normalize(cells: Iterable[Coord]) -> Tuple[Coord, ...]:
    cell_list = list(cells)
    min_row = min(row for row, _ in cell_list)
    min_col = min(col for _, col in cell_list)
    return tuple(sorted((row - min_row, col - min_col) for row, col in cell_list))


def _bbox(cells: Iterable[Coord]) -> Tuple[int, int, int, int]:
    cell_list = list(cells)
    rows = [row for row, _ in cell_list]
    cols = [col for _, col in cell_list]
    return (min(rows), min(cols), max(rows), max(cols))


def _centroid(cells: Iterable[Coord]) -> Tuple[float, float]:
    cell_list = list(cells)
    return (
        sum(row for row, _ in cell_list) / len(cell_list),
        sum(col for _, col in cell_list) / len(cell_list),
    )


def _perimeter(cells: Set[Coord]) -> int:
    perimeter = 0
    for row, col in cells:
        for neighbor in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            if neighbor not in cells:
                perimeter += 1
    return perimeter


def _convex_hull(points: List[Tuple[int, int]]) -> Tuple[Tuple[int, int], ...]:
    unique = sorted(set(points))
    if len(unique) <= 1:
        return tuple(unique)

    def cross(origin: Tuple[int, int], left: Tuple[int, int], right: Tuple[int, int]) -> int:
        return (left[0] - origin[0]) * (right[1] - origin[1]) - (
            left[1] - origin[1]
        ) * (right[0] - origin[0])

    lower: List[Tuple[int, int]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)

    upper: List[Tuple[int, int]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)

    return tuple(lower[:-1] + upper[:-1])


def _polygon_area(points: Sequence[Tuple[int, int]]) -> float:
    if len(points) < 3:
        return 0.0
    total = 0
    for index, (x1, y1) in enumerate(points):
        x2, y2 = points[(index + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2


def _best_reflection_symmetry(cells: Set[Coord]) -> float:
    normalized = set(_normalize(cells))
    variants = [_normalize(transform) for transform in _dihedral_transforms(tuple(normalized))]
    reflected = [set(variant) for variant in variants[1:]]
    return max(_jaccard(normalized, variant) for variant in reflected)


def _rotation_symmetry(cells: Set[Coord]) -> float:
    normalized = set(_normalize(cells))
    rotations = [
        set(_normalize((col, -row) for row, col in normalized)),
        set(_normalize((-row, -col) for row, col in normalized)),
        set(_normalize((-col, row) for row, col in normalized)),
    ]
    return max(_jaccard(normalized, rotation) for rotation in rotations)


def _jaccard(first: Set[Coord], second: Set[Coord]) -> float:
    return len(first & second) / len(first | second)


def _count_holes(cells: Set[Coord]) -> int:
    min_row, min_col, max_row, max_col = _bbox(cells)
    min_row -= 1
    min_col -= 1
    max_row += 1
    max_col += 1
    all_background = {
        (row, col)
        for row in range(min_row, max_row + 1)
        for col in range(min_col, max_col + 1)
        if (row, col) not in cells
    }
    exterior = _flood_fill((min_row, min_col), all_background)
    remaining = all_background - exterior
    holes = 0
    while remaining:
        holes += 1
        start = next(iter(remaining))
        filled = _flood_fill(start, remaining)
        remaining -= filled
    return holes


def _flood_fill(start: Coord, allowed: Set[Coord]) -> Set[Coord]:
    if start not in allowed:
        return set()
    visited = {start}
    stack = [start]
    while stack:
        row, col = stack.pop()
        for neighbor in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            if neighbor in allowed and neighbor not in visited:
                visited.add(neighbor)
                stack.append(neighbor)
    return visited


def _moments(cells: Set[Coord], centroid: Tuple[float, float]) -> Dict[str, float]:
    row_center, col_center = centroid
    mu20 = sum((row - row_center) ** 2 for row, _ in cells)
    mu02 = sum((col - col_center) ** 2 for _, col in cells)
    mu11 = sum((row - row_center) * (col - col_center) for row, col in cells)
    mu30 = sum((row - row_center) ** 3 for row, _ in cells)
    mu03 = sum((col - col_center) ** 3 for _, col in cells)
    area = len(cells)
    return {
        "mu20": mu20 / area,
        "mu02": mu02 / area,
        "mu11": mu11 / area,
        "mu30": mu30 / area,
        "mu03": mu03 / area,
    }

