```@meta
CurrentModule = WhatsThePoint
```

# API Reference

Names shown with the `WhatsThePoint.` prefix are supported but not exported, because Meshes.jl or Makie.jl export the same name. Bring in the ones you use:

```julia
using WhatsThePoint: boundary, volume, Point
```

## Core Types

The fundamental data structures for representing point clouds.

```@docs
PointSurface
WhatsThePoint.SurfaceElement
PointBoundary
PointVolume
PointCloud
```

## Accessors

Common accessor functions for point cloud types.

```@docs
points
normal
area
WhatsThePoint.topology
WhatsThePoint.boundary
WhatsThePoint.volume
surfaces
namedsurfaces
names(::PointBoundary)
copy(::PointCloud)
hassurface
```

## Topology

Point connectivity for meshless stencils.

```@docs
AbstractTopology
NoTopology
KNNTopology
RadiusTopology
set_topology
rebuild_topology!
neighbors
hastopology
```

## Discretization

Volume point generation algorithms and spacing types.

```@docs
discretize
AbstractNodeGenerationAlgorithm
AbstractSpacing
SlakKosec
VanDerSandeFornberg
FornbergFlyer
Orthtree
ConstantSpacing
BoundaryLayerSpacing
LogLike
WhatsThePoint.minimum_spacing
WhatsThePoint.fill_volume
```

## Boundary Operations

Normal computation and surface manipulation.

```@docs
compute_normals
orient_normals!
update_normals!
split_surface!
combine_surfaces!
```

## Shadow Points

Virtual points offset inward from the boundary for Hermite-type boundary condition enforcement.

```@docs
ShadowPoints
generate_shadows
```

## Geometry and Queries

Point-in-volume testing, orthtree acceleration, and spatial utilities.

```@docs
isinside
TriangleOctree
WhatsThePoint.SegmentQuadtree
```

## Node Repulsion

Point distribution optimization.

```@docs
repel
RepelForceModel
ClippedSpacingForce
InverseDistanceForce
SpacingEquilibriumForce
StrongSpacingForce
WhatsThePoint.compute_force
```

## Diagnostics

```@docs
metrics
spacing_metrics
```

## Spacing Guidance

```@docs
suggest_spacing
```

## Geometry Inspection

```@docs
geometry_info
```

## Surface Sampling

```@docs
sample_surface
```

## Visualization

```@docs
visualize
```

## I/O

```@docs
import_mesh
WhatsThePoint.import_surface
export_vtk
```

## Internals

Everything below may change without notice.

```@autodocs
Modules = [WhatsThePoint]
Public = false
Order = [:type, :function]
Filter = f -> f !== names && f !== copy
```
