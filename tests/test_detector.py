import unittest

from modules.life_discovery import ComponentTracker, LifeGrid, PatternDetector


class PatternDetectorTest(unittest.TestCase):
    def test_detects_connected_components_with_bounding_boxes(self):
        grid = LifeGrid.from_coords(8, 8, [(1, 1), (1, 2), (5, 5), (6, 6)])
        detector = PatternDetector(connectivity=8)

        components = detector.detect(grid, time=7)

        self.assertEqual(len(components), 2)
        self.assertEqual([component.bbox for component in components], [(1, 1, 1, 2), (5, 5, 6, 6)])
        self.assertEqual([component.time for component in components], [7, 7])

    def test_filters_by_size_and_density(self):
        grid = LifeGrid.from_coords(8, 8, [(1, 1), (1, 2), (5, 5)])
        detector = PatternDetector(min_size=2, min_density=0.75)

        components = detector.detect(grid)

        self.assertEqual(len(components), 1)
        self.assertEqual(components[0].cells, frozenset({(1, 1), (1, 2)}))

    def test_tracker_preserves_identity_by_overlap(self):
        detector = PatternDetector()
        tracker = ComponentTracker()
        first = detector.detect(LifeGrid.from_coords(5, 5, [(1, 1), (1, 2)]), time=0)
        second = detector.detect(LifeGrid.from_coords(5, 5, [(1, 2), (1, 3)]), time=1)

        tracked_first = tracker.update(first)
        tracked_second = tracker.update(second)

        self.assertEqual(tracked_first[0].id, tracked_second[0].id)


if __name__ == "__main__":
    unittest.main()

