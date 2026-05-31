import unittest

from modules.life_discovery import LifeEngine, LifeGrid


class LifeEngineTest(unittest.TestCase):
    def test_blinker_oscillates_in_bounded_grid(self):
        grid = LifeGrid.from_coords(5, 5, [(2, 1), (2, 2), (2, 3)])
        engine = LifeEngine(grid)

        first = engine.step()
        second = engine.step()

        self.assertEqual(first.live_cell_set(), {(1, 2), (2, 2), (3, 2)})
        self.assertEqual(second.live_cell_set(), grid.live_cell_set())

    def test_toroidal_edges_wrap(self):
        grid = LifeGrid.from_coords(5, 5, [(4, 1), (0, 1), (1, 1)])
        engine = LifeEngine(grid, toroidal=True)

        next_grid = engine.step()

        self.assertEqual(next_grid.live_cell_set(), {(0, 0), (0, 1), (0, 2)})

    def test_snapshots_at_interval(self):
        grid = LifeGrid.from_coords(5, 5, [(2, 1), (2, 2), (2, 3)])
        engine = LifeEngine(grid)

        snapshots = engine.run(4, snapshot_interval=2)

        self.assertEqual([snapshot.step for snapshot in snapshots], [0, 2, 4])


if __name__ == "__main__":
    unittest.main()
