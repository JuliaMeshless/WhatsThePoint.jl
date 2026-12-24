```@meta
CurrentModule = WhatsThePoint
```

# Migrating to 0.4

0.4 fixes several results that were silently wrong, and cleans up the API while that is still cheap. Point counts and positions will differ from 0.3 even where your code does not change.

## Results that change

- **`SlakKosec`**, the 3D default, now respects the spacing and stops when the domain is full. Before, it ran until `max_points` (10 million by default) with points almost on top of each other. Drop any `max_points` you set only to stop it.
- **Lengths in different units** are converted. If you scaled a spacing by hand to match the mesh's unit, remove the workaround.
- **`BoundaryLayerSpacing`** is exactly `at_wall` at the wall; it used to be somewhat coarser.
- **`LogLike`** starts at `base_size` at the boundary and grows by `growth_rate` per layer. The old formula was zero at the boundary.
- **Boundaries built from bare points** have outward normals and estimated areas.

## Code that changes

| 0.3 | 0.4 |
|-----|-----|
| `using WhatsThePoint` for `boundary`, `volume`, `topology`, `Point`, `coords`, `centroid`, `boundingbox` | also `using WhatsThePoint: boundary, volume, …` |
| `Orthtree(mesh; spacing, alpha=1.0)` | `Orthtree(mesh; alpha=1.0)` — the spacing goes to `discretize` only |
| `Orthtree(…; placement, boundary_oversampling)` | removed; the Poisson-disk front is the only placement |
| `repel(cloud, spacing; α=Δ/20)` | `repel(cloud, spacing; α=0.05)` — a fraction of the local spacing |
| `repel(…; k=21)` | `repel(…; k=20)` — the point itself no longer counts |
| `repel(cloud, spacing, octree)[:boundary]` | surfaces keep their names |
| `LogLike(cloud, h, g)` | `LogLike(boundary, h, g; bulk)` — a cloud still works |
| `spacing_fidelity_metrics(cloud, s)` | `spacing_metrics(cloud, s)`; the old `spacing_metrics` is gone |
| `metrics(cloud)` prints a table | it returns the values, nothing is printed |
| `suggest_spacing(…).n_triangles` | `.n_elements` |
| `save(file, cloud)` | `JLD2.jldsave(file; cloud)` |
| `save(file, x; format=:vtk)` | `export_vtk(file, x)` |
| `search(cloud, KNearestSearch(cloud, k))` | `neighbors(set_topology(cloud, KNNTopology, k - 1))`, which leaves out the point itself |
| `compute_normals(KNearestSearch(pts, k), pts)` | `compute_normals(pts; k)` |
| `set_topology(x, RadiusTopology, f)` with `f(points)` | `f(point)`, called for each point |
| `pointify(x)` | `points(x)` |
| catching `AssertionError` | `ArgumentError` or `DimensionMismatch` |

`discretize` throws when no point fits in the domain, instead of returning an empty volume. Meshes 0.60, NearestNeighbors 1.1 and CoordRefSystems 0.21 are the oldest supported versions.
