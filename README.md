# Geometry of Life Discovery

This repository starts the first three stages of a Conway's Game of Life
pattern-discovery system:

1. **Game of Life Engine** - bounded or toroidal evolution, snapshots, and
   batch simulation over a compact integer bit-grid.
2. **Pattern Detector** - connected-component extraction and simple identity
   tracking across time.
3. **Geometric Analyzer** - canonical shape hashes and geometry features for
   pattern equivalence.

The implementation is intentionally dependency-light so it can run before the
later NumPy/Numba, ML, and visualization stages are added.

## Set-up

```bash
python3 -m unittest discover -s tests
python3 examples/run_glider.py
```

## Project layout

```text
modules/life_discovery/
  engine.py      # LifeGrid, LifeEngine, batch simulation, snapshots
  detector.py    # connected components and temporal component tracking
  geometry.py    # geometric descriptors, canonicalization, shape hashes
```

