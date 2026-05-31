"""Game of Life engine using integer bit rows as the grid representation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, List, Optional, Sequence, Set, Tuple

Coord = Tuple[int, int]


@dataclass(frozen=True)
class Snapshot:
    """Saved grid state at a specific simulation step."""

    step: int
    grid: "LifeGrid"


@dataclass(frozen=True)
class LifeGrid:
    """
    A rectangular GOL grid backed by one integer bitset per row.

    Coordinates are (row, column). 
    Bit rows keep storage compact for large bounded grids while the public API still exposes ordinary coordinates.
    """

    height: int
    width: int
    rows: Tuple[int, ...]

    def __post_init__(self) -> None:
        if self.height <= 0 or self.width <= 0:
            raise ValueError("grid dimensions must be positive")
        if len(self.rows) != self.height:
            raise ValueError("rows length must match height")
        max_row_value = (1 << self.width) - 1
        for row in self.rows:
            if row < 0 or row & ~max_row_value:
                raise ValueError("row contains bits outside grid width")

    @classmethod
    def empty(cls, height: int, width: int) -> "LifeGrid":
        return cls(height=height, width=width, rows=tuple(0 for _ in range(height)))

    @classmethod
    def from_coords(
        cls, height: int, width: int, coords: Iterable[Coord], toroidal: bool = False
    ) -> "LifeGrid":
        rows = [0 for _ in range(height)]
        for row, col in coords:
            if toroidal:
                row %= height
                col %= width
            elif not (0 <= row < height and 0 <= col < width):
                raise ValueError(f"coordinate {(row, col)} outside {height}x{width} grid")
            rows[row] |= 1 << col
        return cls(height=height, width=width, rows=tuple(rows))

    def is_alive(self, row: int, col: int) -> bool:
        if not (0 <= row < self.height and 0 <= col < self.width):
            return False
        return bool(self.rows[row] & (1 << col))

    def live_cells(self) -> Iterator[Coord]:
        for row_index, row_bits in enumerate(self.rows):
            bits = row_bits
            while bits:
                low_bit = bits & -bits
                yield (row_index, low_bit.bit_length() - 1)
                bits ^= low_bit

    def live_cell_set(self) -> Set[Coord]:
        return set(self.live_cells())

    def population(self) -> int:
        return sum(bin(row).count("1") for row in self.rows)

    def to_bitmap(self) -> Tuple[str, ...]:
        return tuple(
            "".join("#" if self.is_alive(row, col) else "." for col in range(self.width))
            for row in range(self.height)
        )

    def render(self, alive: str = "#", dead: str = ".") -> str:
        return "\n".join(
            "".join(alive if self.is_alive(row, col) else dead for col in range(self.width))
            for row in range(self.height)
        )


class LifeEngine:
    """Simulation for Conway-like cellular automata."""

    def __init__(
        self,
        grid: LifeGrid,
        *,
        toroidal: bool = False,
        birth: Sequence[int] = (3,),
        survival: Sequence[int] = (2, 3),
    ) -> None:
        self.grid = grid
        self.toroidal = toroidal
        self.birth = frozenset(birth)
        self.survival = frozenset(survival)
        self.step_number = 0

    def step(self) -> LifeGrid:
        """Advance one generation and return the new grid."""

        neighbor_counts = {}
        live = self.grid.live_cell_set()

        for row, col in live:
            for d_row in (-1, 0, 1):
                for d_col in (-1, 0, 1):
                    if d_row == 0 and d_col == 0:
                        continue
                    next_row = row + d_row
                    next_col = col + d_col
                    if self.toroidal:
                        next_row %= self.grid.height
                        next_col %= self.grid.width
                    elif not (
                        0 <= next_row < self.grid.height and 0 <= next_col < self.grid.width
                    ):
                        continue
                    coord = (next_row, next_col)
                    neighbor_counts[coord] = neighbor_counts.get(coord, 0) + 1

        next_live = []
        for coord, count in neighbor_counts.items():
            if coord in live:
                if count in self.survival:
                    next_live.append(coord)
            elif count in self.birth:
                next_live.append(coord)

        self.grid = LifeGrid.from_coords(
            self.grid.height, self.grid.width, next_live, toroidal=False
        )
        self.step_number += 1
        return self.grid

    def run(
        self,
        steps: int,
        *,
        snapshot_interval: Optional[int] = None,
        include_initial: bool = True,
    ) -> List[Snapshot]:
        """Run a batch simulation and return configured snapshots."""

        if steps < 0:
            raise ValueError("steps must be non-negative")
        if snapshot_interval is not None and snapshot_interval <= 0:
            raise ValueError("snapshot_interval must be positive")

        snapshots: List[Snapshot] = []
        if include_initial and self._should_snapshot(snapshot_interval):
            snapshots.append(Snapshot(self.step_number, self.grid))

        for _ in range(steps):
            self.step()
            if self._should_snapshot(snapshot_interval):
                snapshots.append(Snapshot(self.step_number, self.grid))
        return snapshots

    def _should_snapshot(self, snapshot_interval: Optional[int]) -> bool:
        return snapshot_interval is not None and self.step_number % snapshot_interval == 0
