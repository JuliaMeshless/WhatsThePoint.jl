module WhatsThePoint

using Meshes
using CoordRefSystems
using LinearAlgebra
using StaticArrays
using StructArrays
using NearestNeighbors
using NearestNeighbors: knn, knn!
using ChunkSplitters
using OhMyThreads: tmap, tmap!, tmapreduce, TaskLocalValue
using OrderedCollections: LittleDict
using Statistics
using Random
using FileIO
using ProgressMeter
using GeoIO
using WriteVTK
using Graphs, SimpleWeightedGraphs

using Unitful

import Meshes: Manifold, Domain
import Meshes: centroid, boundingbox, discretize, to, crs
import Meshes: elements, nelements, lentype, normal, area
# Point, coords, centroid, boundingbox from Meshes.jl; isinside and points defined locally
export Point, coords, isinside, centroid, boundingbox, points
export KNearestSearch, BallSearch, MetricBall, search, searchdists

const spinner_icons = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
const Angle{T} = Union{Quantity{T, NoDims, typeof(u"rad")}, Quantity{T, NoDims, typeof(u"°")}}

include("utils.jl")
export metrics, spacing_metrics, spacing_fidelity_metrics

include("geometry.jl")

# Orthtree spatial indexing
include("octree/spatial_octree.jl")
include("octree/geometric_utils.jl")
include("octree/triangle_octree.jl")
include("octree/segment_quadtree.jl")
include("octree/spacing_criterion.jl")
include("octree/cut_surface.jl")
export TriangleOctree, num_leaves, num_triangles, has_consistent_normals
export SegmentQuadtree, num_segments

include("points.jl")

include("shadow.jl")
export ShadowPoints

# Topology must come before surface/volume/cloud since they use topology types
include("topology.jl")
export AbstractTopology, NoTopology, KNNTopology, RadiusTopology
export neighbors, hastopology, set_topology, rebuild_topology!

include("surface.jl")
export AbstractSurface, PointSurface, SurfaceElement
export normal, area

include("volume.jl")
export PointVolume

include("boundary.jl")
export PointBoundary, surfaces, namedsurfaces, names, hassurface

include("cloud.jl")
export PointCloud, boundary, volume, topology

include("normals.jl")
export compute_normals, orient_normals!, update_normals!

include("neighbors.jl")

include("surface_operations.jl")
export generate_shadows, combine_surfaces!, split_surface!

include("isinside.jl")
export isinside

include("discretization/spacings.jl")
export AbstractSpacing, ConstantSpacing, LogLike, BoundaryLayerSpacing

include("discretization/discretization.jl")
export AbstractNodeGenerationAlgorithm, SlakKosec, VanDerSandeFornberg, FornbergFlyer, Orthtree
export discretize, suggest_spacing

include("surface_sampling.jl")
export sample_surface

include("discretized_boundary.jl")
export DiscretizedBoundary, discretize_boundary

include("regions.jl")
export label!, split_regions!

include("octree/domain_octree.jl")
include("octree/quadrature.jl")
export DomainOctree, quadrature, surface_quadrature

include("repel_forces.jl")
export RepelForceModel, InverseDistanceForce, SpacingEquilibriumForce, StrongSpacingForce,
    ClippedSpacingForce, compute_force

include("repel.jl")
export repel

include("metrics.jl")

include("io.jl")
export import_mesh, import_surface, geometry_info, visualize, save, export_vtk

# visualize function is defined in WhatsThePointMakieExt when Makie is loaded
"""
    visualize(x; kwargs...)

Plot a `PointCloud`, `PointBoundary`, or `PointSurface` with Makie. Requires a
Makie backend to be loaded (e.g. `using GLMakie`); the implementation lives in
the `WhatsThePointMakieExt` package extension.
"""
function visualize end

# Backward compatibility for deprecated Meshes.jl pointify
Base.@deprecate pointify(x) points(x)

######################################################
using PrecompileTools

@setup_workload begin
    using Unitful: m, °
    @compile_workload begin
        mesh = import_mesh(joinpath(@__DIR__, "precompile_tools_dummy.stl"), m)
        b = PointBoundary(mesh)
        split_surface!(b, 75°)
        cloud = discretize(b, ConstantSpacing(1m); alg = VanDerSandeFornberg())
    end
end

end # module
