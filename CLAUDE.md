# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Package Overview

WhatsThePoint.jl is a Julia package providing tools for manipulating point clouds for use in the solution of PDEs via meshless methods. It is part of the JuliaMeshless organization.

**Important:** This package is under heavy development and does not yet have robust testing for all methods.

## Development Commands

```julia
# Activate package environment
] activate .
] instantiate

# Run full test suite
julia --project -e 'using Pkg; Pkg.test()'

# Build documentation locally (full build, minutes; output in docs/build/1)
julia --project=docs docs/make.jl
```

Preferred local docs workflow — Vitepress dev server with hot reload (styled, instant):

```bash
# 1. Generate the markdown only (VITEPRESS_DEV skips the slow Vitepress build)
VITEPRESS_DEV=1 julia --project=docs docs/make.jl
# 2. Serve with hot reload (from docs/; npm install once first)
cd docs && npm install && npm run docs:dev
```

Re-run step 1 after editing `docs/src/*.md`; the dev server picks up the regenerated markdown automatically. `docs/package.json` is committed (DocumenterVitepress uses it instead of its bundled template) — keep `package-lock.json` committed too so npm deps stay pinned.

Full-build serving gotchas (only if serving `docs/build/1` directly):
- The built site's asset paths are root-absolute (base `/`), so `docs/build/1` must be the web root — opening `index.html` via `file://` or serving `docs/build` yields unstyled pages.
- Clean URLs (`/guide` → `guide.html`) mean deep links 404 on static servers unless you append `.html`; enter at the site root and navigate from there.

Tests use `TestItemRunner.jl` with `@testitem` macros — each test item is self-contained and runs independently. There is no way to run a single test file in isolation; `@run_package_tests` discovers and runs all `@testitem` blocks.

## High-Level Architecture

WhatsThePoint.jl uses a hierarchical type system for representing point clouds:

1. **PointSurface** - Points with normals and areas representing a surface
2. **PointBoundary** - Collection of named surfaces forming a boundary
3. **PointVolume** - Interior volume points
4. **PointCloud** - Combines boundary, volume and topology into a complete point cloud

All types inherit from `Domain{M,C}` where `M<:Manifold` and `C<:CRS` (coordinate reference system) from the Meshes.jl ecosystem. This parameterization enables type stability and proper dispatch.

### Key Design Patterns

- **Composition over inheritance:** Types build on each other (surfaces → boundary → cloud)
- **Immutability:** All types are immutable structs. Functions that return a new cloud copy the boundary, so clouds never share mutable state
- **Mutation convention:** Geometry creation/transformation is functional (returns new objects). Metadata reorganization and derived-quantity recomputation (`split_surface!`, `orient_normals!`, `rebuild_topology!`) mutates in-place, indicated by `!`.
- **StructArrays:** Surface elements stored as StructArray for cache-friendly memory layout
- **Heavy parallelization:** Uses OhMyThreads (tmap, tmapreduce) throughout
- **Units:** Unitful.jl at the API. Trees and samplers work on bare numbers in the geometry's length unit; `_NumericSpacing` (spacings) and `_raw_point`/`_extract_vertex` (points) are the only crossings, and both convert. Never `ustrip` without a target unit
- **Randomness:** every random step takes `rng`; never draw from a shared generator inside a threaded loop
- **Errors:** always throw a specific exception that says what to do. `nothing` is never a failure signal, and `@assert` is only for internal invariants
- **No printing:** library code uses `@debug`, `@info` and `@warn`, never `println` (except the `verbose` probes `suggest_spacing` and `geometry_info`)

## Core Components

### Data Structures (`src/`)
- `surface.jl` - PointSurface and SurfaceElement types
- `boundary.jl` - PointBoundary managing named surfaces
- `volume.jl` - PointVolume for interior points
- `cloud.jl` - PointCloud combining boundary, volume, and topology
- `topology.jl` - Point connectivity (KNNTopology, RadiusTopology)

### Geometry Operations (`src/`)
- `normals.jl` - Normal computation using PCA and orientation via MST+DFS (Hoppe 1992)
- `isinside.jl` - Point-in-polygon/volume tests (2D: closed loops with nesting parity, 3D: Green's function); `_closed_loops` joins open 2D pieces
- `surface_operations.jl` - Split and combine surfaces; everything that can fail runs before the one mutating step
- `shadow.jl` - Shadow point generation
- `surface_sampling.jl` - Graded Poisson-disk sampling of triangle-mesh surfaces (`sample_surface`, `PointBoundary(mesh, spacing)`)

### Orthtree Spatial Indexing (`src/octree/`)
- `spatial_octree.jl` - Core dimension-generic `SpatialTree{N,E,T}` (octree in 3D, quadtree in 2D) with adaptive subdivision and 2:1 balancing
- `triangle_octree.jl` - `TriangleOctree` for mesh-aware spatial queries and leaf classification; defines the `AbstractGeometryIndex{M}` seam both indexes implement
- `segment_quadtree.jl` - `SegmentQuadtree`, the 2D (`𝔼{2}`) counterpart of `TriangleOctree`: indexes boundary loops for accelerated `isinside`/signed-distance queries, with multiply-connected domains resolved by nesting parity
- `spacing_criterion.jl` - `SpacingCriterion` and `build_node_octree` for spacing-driven node-tree subdivision (2D & 3D)
- `geometric_utils.jl` - Triangle-box intersection tests

### Discretization (`src/discretization/`)
Four algorithms available with **important 2D vs 3D considerations:**

- **SlakKosec** (3D only, 3D default) - `algorithms/slak_kosec.jl`
- **VanDerSandeFornberg** (3D only) - `algorithms/vandersande_fornberg.jl`
- **FornbergFlyer** (2D only, `ConstantSpacing` only) - `algorithms/fornberg_flyer.jl`
- **Orthtree** (2D & 3D, 2D default) - `algorithms/orthtree.jl` — dual-tree spacing-driven adaptive fill with a global graded Poisson-disk front (`algorithms/bridson.jl`) seeded from the boundary, and optional gradient-limited spacing (`max_growth`, `algorithms/gradient_limit.jl`) (this is a discretization *algorithm*; not to be confused with `TriangleOctree`/`SegmentQuadtree`, spatial *data structures*)

A new algorithm is a subtype of `AbstractNodeGenerationAlgorithm` with a method of `fill_volume`.

Spacing types in `spacings.jl`: ConstantSpacing, LogLike, BoundaryLayerSpacing (the last two measure distance to the boundary with a KDTree). Entry points take anything `_as_spacing` accepts: a length, a function of position, or an `AbstractSpacing`. `spacing_guidance.jl` provides `suggest_spacing` (geometry probe recommending h_ceiling/h_baseline/h_fine) and the bridson coarse-spacing clamp-and-warn guard.

### Optimization (`src/`)
- `repel.jl` - Node repulsion algorithm (Miotti 2023) for improving point distribution quality
- `repel_forces.jl` - Force laws for `repel` (`ClippedSpacingForce` default, `InverseDistanceForce`, `SpacingEquilibriumForce`, `StrongSpacingForce`)

### IO & Utilities (`src/`)
- `io.jl` - Mesh import with required units (`import_mesh`, `import_surface`, `geometry_info`) and `export_vtk`
- `metrics.jl` - Distribution quality metrics (`metrics`, `spacing_metrics`)
- `geometry.jl` - Internal centroid and bounding box of raw point collections
- `neighbors.jl` - k-nearest-neighbor queries on bare coordinates (`_knn` excludes the point itself, `_neighborhoods` includes it)
- `utils.jl` - Stripping points to bare coordinates, angles between normals

## Important Technical Details

### Geometric Assumptions (Euclidean Manifolds Only)

WhatsThePoint.jl currently supports **Euclidean manifolds only** (`𝔼{2}` and `𝔼{3}`). The following functions have explicit Euclidean type constraints:

- `compute_normals` / `orient_normals!` - Uses PCA and Euclidean dot products
- `discretize` algorithms - Euclidean point generation
- `repel` - Euclidean distance-based repulsion
- `isinside` (Green's function) - Euclidean norms
- `generate_shadows` - Euclidean vector arithmetic

**Coordinate Systems:** Points must be Cartesian (2D or 3D, any length unit); `discretize` rejects anything else.

**Future Extensions:** The type system is designed to support non-Euclidean geometries through multiple dispatch. To add spherical/hyperbolic manifolds, implement manifold-specific methods with appropriate geodesic operations.

### 2D vs 3D Algorithm Differences
The discretization algorithms are dimension-specific:
- 2D geometries: `Orthtree(bnd)` (default; graded spacing OK) or `FornbergFlyer()` (`ConstantSpacing` only)
- 3D geometries: Use `SlakKosec()` (default), `VanDerSandeFornberg()` (`ConstantSpacing` only), or `Orthtree(mesh)`

### Normal Orientation Strategy
Normal computation and orientation uses a two-step process (Hoppe 1992):
1. Compute normals via PCA on local neighborhoods
2. Orient consistently using minimum spanning tree with DFS traversal

Orientation runs over the whole boundary, because a single face does not show which side is out. Boundaries from a mesh use the faces' winding instead.

### Point-in-Volume Testing
Different algorithms for different dimensions:
- **2D:** Closed loops with nesting parity, or `SegmentQuadtree`-accelerated queries
- **3D:** Green's function over the boundary points (unreliable closer to the wall than the boundary spacing), or an exact `TriangleOctree` query when the mesh is available

### Surface Import Behavior
When importing meshes (e.g., STL files), the package uses **face centers** as boundary points, not vertices. This is important for understanding point distributions after import. To place boundary points at a prescribed spacing instead of the tessellation's, use `PointBoundary(mesh, spacing)` — graded Poisson-disk sampling of the continuous surface (`sample_surface`).

### Topology (Point Connectivity)

PointCloud, PointSurface, and PointVolume all support optional topology storing point neighborhoods for meshless stencils. All types use **immutable structs** with functional API (operations return new objects).

```julia
# Add k-nearest neighbor topology (returns new cloud)
cloud = set_topology(cloud, KNNTopology, 21)

# Or radius-based topology (a length, a spacing, or a function of position)
cloud = set_topology(cloud, RadiusTopology, 2mm)

# Surface-level topology (local indices)
surf = set_topology(surf, KNNTopology, 10)
neighbors(surf, i)  # Local indices: 1..length(surf)

# Volume-level topology (local indices)
vol = set_topology(vol, KNNTopology, 15)
neighbors(vol, i)   # Local indices: 1..length(vol)

# Cloud-level topology (global indices)
neighbors(cloud, i) # Global indices: 1..length(cloud)

# Check state
hastopology(cloud)  # true if topology exists
```

**Key behaviors:**
- `NoTopology` is the default
- Topology is built eagerly when `set_topology` is called
- All operations return new objects (immutable design for AD compatibility)
- `repel` returns new cloud with `NoTopology` (points moved)
- No invalidation needed - immutable objects can't become stale

**Type hierarchy:**
- `AbstractTopology{S}` - abstract base with storage type parameter
- `NoTopology` - singleton, no connectivity
- `KNNTopology{S}` - k-nearest neighbors
- `RadiusTopology{S,R}` - radius-based neighbors

**Multi-level topology:**
- PointSurface has `topology::T` field for surface-local connectivity
- PointVolume has `topology::T` field for volume-local connectivity
- PointCloud has `topology::T` field for global connectivity
- Component topologies use local indices; cloud topology uses global indices

## Common Workflows

### Creating a Point Cloud from STL

```julia
using WhatsThePoint

# Import boundary from STL (unit required — mesh files carry no unit metadata)
boundary = PointBoundary("path/to/file.stl", u"m")

# Define spacing
spacing = ConstantSpacing(1m)

# Discretize volume (choose algorithm based on dimensionality)
cloud = discretize(boundary, spacing; alg=Orthtree(import_mesh("path/to/file.stl", u"m")))
```

### Surface Splitting by Normal Angle

```julia
# Split surfaces at 75 degree angle threshold
split_surface!(boundary, 75°)

# This modifies the boundary in-place, creating new named surfaces
# based on normal discontinuities. On a cloud, call it on the cloud itself so
# that its topology is rebuilt
```

### Node Repulsion Optimization

```julia
# Volume-only repulsion (2D or 3D) — only interior points move
cloud = repel(cloud, spacing; β=0.2, max_iters=1000)

# Boundary-aware repulsion (3D only) — all points move, escaped points projected back
octree = TriangleOctree(import_mesh("model.stl", u"m"))
cloud = repel(cloud, spacing, octree; β=0.2, max_iters=1000)

# Production configuration: standoff kicks + quality-based stopping
conv = Float64[]
cloud = repel(cloud, spacing, octree;
              max_iters=300, kick_after=10, cv_target=0.07, stall_after=50,
              convergence=conv)
```

Key keywords (see the `repel` docstrings for the full list):

- `α` — dimensionless step size, a fraction of the local spacing (default 0.05)
- `force_model = ClippedSpacingForce(β)` — default force: repulsion-only with
  compact support, so a cloud that already satisfies the Poisson-disk
  criterion is preserved or improved (never re-packed). The previous default
  `SpacingEquilibriumForce` is still available but its attractive branch
  slowly condenses good clouds (clusters + voids) over long relaxations.
- `cv_target` / `stall_after` — quality-based stopping. The force residual of
  a saturated repulsion-only packing plateaus instead of reaching `tol`, so
  use `cv_target ≈ 0.07` (direct-pipeline raw quality) as the primary stop;
  `stall_after = 50` is the backstop, on by default so default runs terminate
  (`0` disables). `cv_target` is off by default.
- `kick_after` — breaks balanced standoffs (a frozen closest pair) with a
  small random kick; `10`–`20` is reasonable.
- `cull_ratio` — near-duplicate safety net that should NEVER remove anything
  in healthy generation; it `@warn`s when it fires (cull = defect signal).
- `deposit_ratio` (octree method) — escaped volume points convert into
  boundary points (emergent surface sampling).

### Visualization

```julia
using GLMakie

# Visualize point cloud
visualize(cloud; markersize=0.15)

# Visualize boundary
visualize(boundary; markersize=0.15)
```

## Key Functions Reference

- `suggest_spacing` - Probe a geometry and recommend a baseline spacing (the "step 0" before discretize)
- `discretize` - Generate volume points from boundary (returns new cloud)
- `sample_surface` / `PointBoundary(mesh, spacing)` - Poisson-disk surface sampling at a prescribed spacing
- `split_surface!` - Split boundary surfaces by normal angle threshold
- `combine_surfaces!` - Merge multiple surfaces into one
- `compute_normals` / `orient_normals!` - Normal vector handling
- `repel` - Optimize point distribution via node repulsion; two methods: `repel(cloud, spacing)` volume-only, `repel(cloud, spacing, octree)` boundary-projected (returns new cloud)
- `isinside` - Test if points are inside the domain (pass many at once)
- `metrics` / `spacing_metrics` - Distribution quality (separation, fill, mesh ratio, d_NN/h statistics)
- `import_mesh` / `import_surface` - Load from STL/mesh files (via GeoIO.jl) with a required unit that reinterprets the raw coordinates; `geometry_info` probes raw extents first
- `export_vtk` - ParaView `.vtu` export with point_type/surface_id and optional solution fields
- `visualize` - Makie-based visualization (2D and 3D)
- `fill_volume` - Method to define for a new discretization algorithm
- `set_topology` - Build point connectivity and return new object
- `rebuild_topology!` - Rebuild topology in place with same parameters
- `neighbors` - Access point neighborhoods from topology

## Testing Structure

Tests use `TestItemRunner.jl` with `@testitem` macros:

```
test/
├── runtests.jl                  # Main orchestrator (@run_package_tests)
├── testsetup.jl                 # Common imports and test data (CommonImports, TestData, OctreeTestData)
├── api.jl                       # rng, extension hook, export clashes, visualize
├── units.jl                     # Results do not depend on the length unit
├── normals.jl                   # Normal computation tests
├── surface.jl                   # PointSurface tests
├── boundary.jl                  # PointBoundary tests
├── cloud.jl                     # PointCloud tests
├── volume.jl                    # PointVolume tests
├── topology.jl                  # Topology tests (KNNTopology, RadiusTopology)
├── isinside.jl                  # Point-in-volume tests
├── discretization.jl            # Discretization algorithm tests
├── float32_pipeline.jl          # End-to-end Float32 machine-type preservation tests
├── spacing_guidance.jl          # suggest_spacing and coarse-spacing clamp tests
├── surface_sampling.jl          # Poisson-disk surface sampling tests
├── repel.jl                     # Node repulsion tests
├── shadow.jl                    # Shadow point tests
├── surface_operations.jl        # Split/combine surface tests
├── metrics.jl                   # Distribution metrics tests
├── utils.jl                     # Utility function tests
├── io.jl                        # Import/export tests
├── indexing.jl                  # Index-space conversion tests
├── octree.jl                    # Orthtree discretization algorithm tests
├── octree_basic.jl              # Octree data structure tests
├── octree_discretization.jl     # Orthtree discretization tests
├── octree_geometric.jl          # Octree geometry tests
├── octree_isinside.jl           # Octree-accelerated isinside tests
├── octree_spacing_criterion.jl  # Octree spacing criterion tests
├── octree_triangle_octree.jl    # TriangleOctree tests
├── octree_regression_curvature.jl # Octree curvature regression tests
├── segment_quadtree.jl          # SegmentQuadtree and 2D Orthtree discretization tests (incl. discretize default/rejection)
└── data/
    ├── bifurcation.stl          # Test data (24,780 points)
    ├── box.stl                  # Test data
    └── cavity.stl               # Test data
```

## CI/CD

`.github/workflows/CI.yml` runs on Ubuntu with Julia 1.10, 1.11, and 1.12 across a 1- and 2-thread matrix. Tests trigger on pushes to main, tags, and PRs (excluding docs/license changes).

Documentation builds via `documenter.yml`, which also runs doctests, and deploys to GitHub Pages. It runs on pushes to main, on tags, on PRs, and via `workflow_dispatch`; tag runs are what publish the `stable` docs, so they depend on TagBot pushing the tag over SSH with the `DOCUMENTER_KEY` deploy key (a `GITHUB_TOKEN`-created tag would not trigger any workflow). Other workflows: `downgrade.yml` (lower-bound compat tests), `format.yml` (format check), `TagBot.yml`, `dependabot-automerge.yml` (GitHub Actions updates only; Julia compat bumps need a person).


# Julia Best Practices

## Julia Style & Naming
- `snake_case` for functions and variables, `CamelCase` for types and modules, `SCREAMING_SNAKE_CASE` for constants
- `!` suffix for mutating functions (e.g., `normalize!`)
- No type piracy — don't add methods to types you don't own for functions you don't own

## Performance
- Type stability: never change a variable's type mid-function; use concrete types in struct fields
- `const` for global variables, or pass them as function arguments
- Use `@views` for array slices to avoid allocations
- Pre-allocate outputs; prefer in-place operations (`mul!`, `ldiv!`, `@.`)
- Column-major iteration order — inner loop over first index
- No `Vector{Any}` or abstract element types in containers
- Performance-critical code must live inside functions, never at global scope

## Type System & Dispatch
- Prefer multiple dispatch over if/else type-checking
- Don't over-constrain argument types — use duck typing (e.g., `f(x)` not `f(x::Float64)`) unless dispatch requires it
- Use parametric types for generic, performant structs
- Abstract types for API/dispatch hierarchies; concrete types for storage

## Error Handling
- Use specific exception types (`ArgumentError`, `DimensionMismatch`, `BoundsError`, etc.)
- `throw` for actual errors, not control flow

## Package & Module Conventions
- Standard layout: `src/`, `test/`, `docs/`
- Explicit `export` — only export the public API
- Triple-quote docstrings (`"""..."""`) above functions

## Testing
- Investigate the project's test setup first (`Test`, `TestItemRunner`, etc.)
- Use `@test_throws` for error cases
- Each `@testitem` is self-contained with its own `using` statements (TestItems.jl requirement)
