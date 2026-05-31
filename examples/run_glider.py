from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.life_discovery import GeometryAnalyzer, LifeEngine, LifeGrid, PatternDetector


def main() -> None:
    glider = LifeGrid.from_coords(
        12,
        12,
        [(1, 2), (2, 3), (3, 1), (3, 2), (3, 3)],
    )
    engine = LifeEngine(glider)
    detector = PatternDetector(min_size=2)
    analyzer = GeometryAnalyzer()

    for snapshot in engine.run(4, snapshot_interval=1):
        components = detector.detect(snapshot.grid, time=snapshot.step)
        print(f"\nStep {snapshot.step}, population={snapshot.grid.population()}")
        print(snapshot.grid.render())
        for component in components:
            features = analyzer.analyze(component.cells)
            print(
                f"component area={features.area} bbox={features.bbox} "
                f"hash={features.canonical_hash[:12]}"
            )


if __name__ == "__main__":
    main()
