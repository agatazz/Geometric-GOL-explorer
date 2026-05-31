import unittest

from modules.life_discovery.geometry import GeometryAnalyzer, canonicalize


class GeometryAnalyzerTest(unittest.TestCase):
    def test_canonicalization_matches_rotated_shape(self):
        shape = {(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)}
        rotated = {(col, -row) for row, col in shape}

        self.assertEqual(canonicalize(shape), canonicalize(rotated))

    def test_analyzes_block_geometry(self):
        features = GeometryAnalyzer().analyze({(1, 1), (1, 2), (2, 1), (2, 2)})

        self.assertEqual(features.area, 4)
        self.assertEqual(features.bbox, (1, 1, 2, 2))
        self.assertEqual(features.perimeter, 8)
        self.assertEqual(features.holes, 0)
        self.assertEqual(features.reflection_symmetry, 1.0)
        self.assertEqual(features.rotation_symmetry, 1.0)

    def test_counts_hole(self):
        ring = {
            (0, 0), (0, 1), (0, 2),
            (1, 0),         (1, 2),
            (2, 0), (2, 1), (2, 2),
        }

        features = GeometryAnalyzer().analyze(ring)

        self.assertEqual(features.holes, 1)


if __name__ == "__main__":
    unittest.main()

