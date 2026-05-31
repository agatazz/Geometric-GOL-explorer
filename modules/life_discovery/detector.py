
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .engine import Coord, LifeGrid


@dataclass(frozen=True)
class Component:
    """A connected live-cell subpattern found in one grid state."""

    id: Optional[int]
    time: int
    cells: frozenset[Coord]
    bbox: Tuple[int, int, int, int]

    @property
    def area(self) -> int:
        return len(self.cells)

    @property
    def centroid(self) -> Tuple[float, float]:
        rows = [row for row, _ in self.cells]
        cols = [col for _, col in self.cells]
        return (sum(rows) / len(rows), sum(cols) / len(cols))

    @property
    def density(self) -> float:
        min_row, min_col, max_row, max_col = self.bbox
        box_area = (max_row - min_row + 1) * (max_col - min_col + 1)
        return len(self.cells) / box_area


class PatternDetector:
    """Extract components from grids."""

    def __init__(self, *, connectivity: int = 8, min_size: int = 1, min_density: float = 0.0):
        if connectivity not in (4, 8):
            raise ValueError("connectivity must be 4 or 8")
        self.connectivity = connectivity
        self.min_size = min_size
        self.min_density = min_density
        self._deltas = self._neighbor_deltas(connectivity)

    def detect(self, grid: LifeGrid, *, time: int = 0) -> List[Component]:
        live = grid.live_cell_set()
        unvisited = set(live)
        components: List[Component] = []

        while unvisited:
            seed = unvisited.pop()
            stack = [seed]
            cells = {seed}

            while stack:
                row, col = stack.pop()
                for d_row, d_col in self._deltas:
                    neighbor = (row + d_row, col + d_col)
                    if neighbor in unvisited:
                        unvisited.remove(neighbor)
                        cells.add(neighbor)
                        stack.append(neighbor)

            component = Component(
                id = None,
                time = time,
                cells = frozenset(cells),
                bbox = _bbox(cells),
            )
            if component.area >= self.min_size and component.density >= self.min_density:
                components.append(component)

        components.sort(key=lambda item: (item.bbox, item.area))
        return components

    @staticmethod
    def _neighbor_deltas(connectivity: int) -> Sequence[Coord]:
        deltas = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if connectivity == 8:
            deltas.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])
        return tuple(deltas)


class ComponentTracker:
    """Tag stable IDs to components"""

    def __init__(self, *, max_centroid_distance: float = 3.0):
        self.max_centroid_distance = max_centroid_distance
        self._next_id = 1
        self._previous: Dict[int, Component] = {}

    def update(self, components: Iterable[Component]) -> List[Component]:
        assigned: List[Component] = []
        used_previous: Set[int] = set()

        for component in components:
            best_id = self._match(component, used_previous)
            if best_id is None:
                best_id = self._next_id
                self._next_id += 1
            used_previous.add(best_id)
            assigned.append(
                Component(
                    id=best_id,
                    time=component.time,
                    cells=component.cells,
                    bbox=component.bbox,
                )
            )

        self._previous = {component.id: component for component in assigned if component.id}
        return assigned

    def _match(self, component: Component, used_previous: Set[int]) -> Optional[int]:
        best_score = None
        best_id = None
        for previous_id, previous in self._previous.items():
            if previous_id in used_previous:
                continue
            overlap = len(component.cells & previous.cells)
            distance = _centroid_distance(component, previous)
            if overlap == 0 and distance > self.max_centroid_distance:
                continue
            score = (-overlap, distance)
            if best_score is None or score < best_score:
                best_score = score
                best_id = previous_id
        return best_id


def _bbox(cells: Iterable[Coord]) -> Tuple[int, int, int, int]:
    cell_list = list(cells)
    rows = [row for row, _ in cell_list]
    cols = [col for _, col in cell_list]
    return (min(rows), min(cols), max(rows), max(cols))


def _centroid_distance(first: Component, second: Component) -> float:
    first_row, first_col = first.centroid
    second_row, second_col = second.centroid
    return ((first_row - second_row) ** 2 + (first_col - second_col) ** 2) ** 0.5

