```@meta
CurrentModule = WhatsThePoint
```

# Guide

This guide walks through the core workflow: importing a surface, generating volume points, optimizing the distribution, and preparing the point cloud for a meshless solver.

## Importing a Surface

Mesh files carry no unit metadata — the coordinates are just numbers, and CAD tools commonly export in millimeters or inches. Every file entry point therefore requires the unit those numbers are meant in; inspect first when unsure:

```julia
using WhatsThePoint
using Unitful: mm, °

geometry_info("intake.stl")
# ─── intake.stl ───
#   min:    (0.0, 0.0, 0.0)
#   max:    (120.5, 87.3, 42.0)    ← looks like mm
#   extent: (120.5, 87.3, 42.0)

boundary = PointBoundary("intake.stl", mm)  # 120.5 becomes 120.5 mm, not 0.1205 mm
```

The unit *reinterprets* the stored numbers — no conversion happens. When the mesh itself is needed downstream (octrees, surface sampling), load it once through [`import_mesh`](@ref) and share it:

```julia
mesh = import_mesh("model.stl", mm)
boundary = PointBoundary(mesh)
octree = TriangleOctree(mesh)
```

!!! note "Face centers, not vertices"
    When importing a mesh, WhatsThePoint uses **face centers** as boundary points rather than mesh vertices. Each face becomes a [`SurfaceElement`](@ref) storing its center point, outward normal, and area. Normals follow the winding of the faces, not whatever the file stores.

To place boundary points at a spacing *you* choose instead of the one the tessellation dictates, Poisson-disk sample the surface:

```julia
mesh = import_mesh("model.stl", mm)
boundary = PointBoundary(mesh, spacing)   # blue-noise samples at spacing(x)
```

This throws darts on the continuous triangle surface (see [`sample_surface`](@ref)), producing evenly spaced wall points that also remove tessellation artifacts like near-coincident face centers at sphere poles.

## Inspecting the Boundary

```julia
# Number of boundary points
length(boundary)

# Access named surfaces
names(boundary)              # surface names, e.g. [:surface1]
surf = boundary[:surface1]   # one of them

# Surface element data
points(surf)   # point coordinates
normal(surf)   # normal vectors
area(surf)     # element areas
```

## Surface Operations

Identify distinct geometric faces (walls, inlets, outlets) so you can apply different boundary conditions to each. Split surfaces at normal angle discontinuities:

```julia
split_surface!(boundary, 75°)
```

This builds a k-nearest neighbor graph on the surface, removes edges where adjacent normals differ by more than the threshold angle, and labels each connected component as a separate named surface. See the [Boundary & Normals](boundary_normals.md) page for details on normals, splitting, shadow points, and more.

Combine multiple surfaces back into one:

```julia
combine_surfaces!(boundary, :surface1, :surface2)
```

## Shadow Points (Optional)

Virtual points offset inward from the boundary, used in Hermite-type boundary condition enforcement (e.g., Hermite RBF-FD). Shadow points sit just inside the domain along the inward normal direction.

```julia
shadow = ShadowPoints(0.5mm)
shadow_pts = generate_shadows(surf, shadow)
```

See the [Boundary & Normals](boundary_normals.md) page for more shadow point options including variable offsets.

## Generating Volume Points

Generate volume points from a boundary using `discretize`. The algorithm choice depends on the problem dimension.

Before committing to a spacing, probe the geometry:

```julia
g = suggest_spacing("model.stl", mm)   # extent, volume, h_ceiling / h_baseline / h_fine
spacing = ConstantSpacing(g.h_baseline)
```

### 3D Algorithms

```julia
spacing = ConstantSpacing(1mm)

# SlakKosec (default for 3D) — sphere-based candidate generation
cloud = discretize(boundary, spacing; alg=SlakKosec())

# VanDerSandeFornberg — grid projection with sphere packing
cloud = discretize(boundary, spacing; alg=VanDerSandeFornberg())

# Orthtree — spacing-driven adaptive fill with a global graded Poisson-disk front
mesh = import_mesh("model.stl", mm)
bl_spacing = BoundaryLayerSpacing(boundary; at_wall=0.6mm, bulk=4.0mm, layer_thickness=8.0mm)
cloud = discretize(boundary, bl_spacing; alg=Orthtree(mesh))
```

Give `SlakKosec` a `TriangleOctree` whenever you have the mesh. It is faster, and exact near the wall, where the default inside test is not:

```julia
octree = TriangleOctree(mesh)
cloud = discretize(boundary, spacing; alg=SlakKosec(octree))
```

The fills are random. Pass a generator to repeat one exactly:

```julia
using Random: Xoshiro

cloud = discretize(boundary, spacing; alg=Orthtree(octree), rng=Xoshiro(1))
```

### 2D Algorithms

```julia
# Orthtree is the 2D default — built from the boundary loops automatically
cloud = discretize(boundary, spacing)

# ...or configured explicitly (max_growth, bridson_factor, ...)
cloud = discretize(boundary, spacing; alg=Orthtree(boundary; max_growth=0.15))

# FornbergFlyer: the older height-field fill (requires ConstantSpacing)
cloud = discretize(boundary, spacing; alg=FornbergFlyer())
```

### Spacing Types

Control point density with different spacing strategies:

```julia
# Uniform spacing everywhere
spacing = ConstantSpacing(1mm)
```

Or grade it with the distance to the boundary:

```julia
# Variable spacing — denser near boundary, coarser in interior
spacing = LogLike(boundary, 0.5mm, 1.2)  # base_size, growth_rate
cloud = discretize(boundary, spacing; alg=Orthtree(mesh))
```

See the [Discretization](discretization.md) page for detailed descriptions of each algorithm and spacing type.
For a complete runnable example, see
[examples/octree_boundary_layer.jl](https://github.com/JuliaMeshless/WhatsThePoint.jl/blob/main/examples/octree_boundary_layer.jl).

## Node Repulsion (Optional)

The Orthtree algorithm's Bridson front delivers blue-noise quality by construction, so repulsion is optional polish there; for the other algorithms it refines approximate uniformity to minimize interpolation error in the meshless solver.

```julia
# Volume-only — boundary points stay fixed, escaped volume points are removed
cloud = repel(cloud, spacing; β=0.2, max_iters=1000)

# Boundary-aware (3D) — all points move, escaped points projected back to surface
octree = TriangleOctree(import_mesh("model.stl", u"m"); classify_leaves=true)
cloud = repel(cloud, spacing, octree; β=0.2, max_iters=1000)

# Collect convergence history via keyword
conv = Float64[]
cloud = repel(cloud, spacing, octree; β=0.2, max_iters=1000, convergence=conv)
```

The returned cloud has `NoTopology` since points have moved.

!!! tip "Tuning repulsion"
    The default parameters (`β=0.2`, `k=20`, `max_iters=1000`) work well for most problems. By default the relaxation stops once the spacing quality stalls (`stall_after=50`); set a `cv_target` to stop at a chosen quality instead. See the [Node Repulsion](repel.md) page for detailed parameter guidance.

### Verifying Distribution Quality

Use `metrics` and `spacing_metrics` to inspect the point distribution before and after repulsion:

```julia
metrics(cloud)                            # neighbor distances, separation, fill, mesh ratio
spacing_metrics(cloud, spacing)           # d_NN/h statistics: mean, CV, percentiles, coordination
```

`metrics` reports neighbor-distance statistics plus the global separation (smallest nearest-neighbor distance), fill (largest), and their ratio; `spacing_metrics` measures how closely the actual local spacing matches the prescribed `h(x)` — the numbers that matter for meshless stencil conditioning.

## Topology (Point Connectivity)

Meshless solvers compute derivatives using local neighborhoods. Topology pre-computes these neighborhoods so they are ready when the solver needs them.

```julia
# k-nearest neighbors
cloud = set_topology(cloud, KNNTopology, 21)

# Or radius-based neighbors
cloud = set_topology(cloud, RadiusTopology, 2mm)
cloud = set_topology(cloud, RadiusTopology, p -> 3 * spacing(p))  # radius that follows the spacing

# Access neighbor indices
neighbors(cloud, 5)   # neighbors of point 5
neighbors(cloud)       # all neighborhoods

# Check state
hastopology(cloud)     # true
```

Topology can also be set on individual surfaces and volumes:

```julia
surf = set_topology(surf, KNNTopology, 10)
neighbors(surf, i)  # local indices within the surface
```

!!! note "Local vs global indices"
    Topology on a `PointSurface` or `PointVolume` uses **local indices** (1 through `length(surf)`). Topology on a `PointCloud` uses **global indices** (1 through `length(cloud)`) where boundary points come first, followed by volume points. See [Concepts](@ref) for details.

## Visualization

Visualize point clouds and boundaries using [Makie.jl](https://github.com/MakieOrg/Makie.jl):

```julia
using GLMakie

visualize(cloud; markersize=0.15)
visualize(boundary; markersize=0.15)
```

## Export

Write a ParaView-ready `.vtu` (open it and set *Representation* to *Point Gaussian*). Every point carries `point_type` (boundary vs volume), `surface_id` (colour by named surface), and normals; after solving, attach your result arrays as `fields`:

```julia
export_vtk("cloud", cloud)                                  # geometry
export_vtk("sol", cloud; fields = ("T" => temp, "U" => u))  # with solution data
```

To store a cloud and read it back into Julia, use JLD2: `jldsave("cloud.jld2"; cloud)` and `load("cloud.jld2", "cloud")`. The file mirrors the types of this package and of Meshes.jl, so read it with the same versions that wrote it.
