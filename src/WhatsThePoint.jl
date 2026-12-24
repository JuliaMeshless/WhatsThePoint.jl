module WhatsThePoint

using Meshes
using CoordRefSystems
using LinearAlgebra
using StaticArrays
using StructArrays
using NearestNeighbors
using NearestNeighbors: knn, knn!, nn, inrange
using OhMyThreads: tmap, tmap!, tmapreduce, TaskLocalValue
using OrderedCollections: LittleDict
using Statistics
using Random: Random, AbstractRNG, Xoshiro, default_rng
using GeoIO
using WriteVTK
using Graphs: Graphs, SimpleGraph, add_edge!, connected_components
using Unitful

import Meshes: Manifold, Domain
import Meshes: centroid, boundingbox, discretize, to, crs
import Meshes: elements, nelements, lentype, normal, area

const Angle{T} = Union{Quantity{T, NoDims, typeof(u"rad")}, Quantity{T, NoDims, typeof(u"°")}}

include("utils.jl")
include("geometry.jl")

# Orthtree spatial indexing
include("octree/spatial_octree.jl")
include("octree/geometric_utils.jl")
include("octree/triangle_octree.jl")
include("octree/segment_quadtree.jl")
include("octree/spacing_criterion.jl")

# Point clouds. Topology comes first: the other types store it.
include("topology.jl")
include("surface.jl")
include("volume.jl")
include("boundary.jl")
include("cloud.jl")

include("neighbors.jl")
include("normals.jl")
include("surface_operations.jl")
include("shadow.jl")
include("isinside.jl")

include("discretization/spacings.jl")
include("discretization/discretization.jl")
include("surface_sampling.jl")
include("repel_forces.jl")
include("repel.jl")
include("metrics.jl")
include("io.jl")

"""
    visualize(x; kwargs...)

Plot a `PointCloud`, `PointBoundary`, or `PointSurface`, in 2D or 3D, with one color per surface.
Load a Makie backend first, e.g. `using GLMakie`. Returns the `Figure`; `kwargs` go to Makie's
`meshscatter!` (3D) or `scatter!` (2D).
"""
visualize(x; kwargs...) = throw(
    ArgumentError(
        "no method to plot a $(nameof(typeof(x))) — load a Makie backend first, e.g. `using GLMakie`"
    )
)

# ----------------------------------------------------------------------------
# Public names
# ----------------------------------------------------------------------------

# From a mesh to a boundary
export import_mesh, geometry_info, suggest_spacing, sample_surface

# Point clouds and what they are made of
export PointCloud, PointBoundary, PointSurface, PointVolume
export points, normal, area, surfaces, namedsurfaces, hassurface
export compute_normals, orient_normals!, update_normals!
export split_surface!, combine_surfaces!
export ShadowPoints, generate_shadows

# Filling the volume
export discretize, isinside
export AbstractSpacing, ConstantSpacing, LogLike, BoundaryLayerSpacing
export AbstractNodeGenerationAlgorithm, SlakKosec, VanDerSandeFornberg, FornbergFlyer, Orthtree
export TriangleOctree

# Improving and judging it
export repel
export RepelForceModel, ClippedSpacingForce, InverseDistanceForce, SpacingEquilibriumForce,
    StrongSpacingForce
export metrics, spacing_metrics

# Connecting and exporting it
export AbstractTopology, NoTopology, KNNTopology, RadiusTopology
export neighbors, hastopology, set_topology, rebuild_topology!
export visualize, export_vtk

# Supported, but not exported: `boundary`, `topology` and `volume` also exist in Meshes, and
# `Point`, `volume` and `boundingbox` in Makie, so exporting them would make the plain names
# unusable next to those packages.
@static if VERSION >= v"1.11"
    eval(
        Expr(
            :public,
            :boundary, :volume, :topology, :Point, :coords, :centroid, :boundingbox,
            :import_surface, :minimum_spacing, :fill_volume, :compute_force,
            :SegmentQuadtree, :SurfaceElement,
        )
    )
end

using PrecompileTools

@setup_workload begin
    using Unitful: m, °
    @compile_workload begin
        mesh = import_mesh(joinpath(@__DIR__, "precompile_tools_dummy.stl"), m)
        b = PointBoundary(mesh)
        split_surface!(b, 75°)
        octree = TriangleOctree(mesh)
        h = suggest_spacing(mesh; verbose = false).h_baseline
        b = PointBoundary(mesh, h)
        discretize(b, h; alg = SlakKosec(octree))
        cloud = discretize(b, h; alg = Orthtree(octree))
        # Quiet: a relaxation this short always warns that it was cut off.
        Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            repel(cloud, h; max_iters = 2)
            repel(cloud, h, octree; max_iters = 2)
        end
        set_topology(cloud, KNNTopology, 5)

        square = PointBoundary(Point.([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]))
        discretize(square, 0.2m)
    end
end

end # module
