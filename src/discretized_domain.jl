"""
    struct DiscretizedDomain{M,C} <: Domain{M,C}

A domain filled with points and divided into the leaves of an octree.

# Fields
- `boundary`: the [`DiscretizedBoundary`](@ref) enclosing the domain
- `point_volume`: the interior points
- `spatial_octree`: octree whose leaves are sized by the spacing. Its
  `leaf_classification` holds one value per leaf:
    - `LEAF_INTERIOR`: the leaf is inside the domain
    - `LEAF_EXTERIOR`: the leaf is outside the domain
    - `LEAF_BOUNDARY`: the boundary may pass through the leaf

# Type Parameters
- `M <: Manifold`: the space the domain lives in
- `C <: CRS`: the coordinate reference system, including the units
"""
struct DiscretizedDomain{
        M <: Manifold, C <: CRS, B <: DiscretizedBoundary{M, C}, V <: PointVolume{M, C}, O <: SpatialOctree,
    } <: Domain{M, C}
    boundary::B
    point_volume::V
    spatial_octree::O

    function DiscretizedDomain(
            boundary::B, point_volume::V, spatial_octree::O
        ) where {
            M, C, B <: DiscretizedBoundary{M, C}, V <: PointVolume{M, C}, O <: SpatialOctree,
        }
        return new{M, C, B, V, O}(boundary, point_volume, spatial_octree)
    end
end

function Base.show(io::IO, ::MIME"text/plain", domain::DiscretizedDomain)
    n_triangles = nelements(domain.boundary.triangles.geometry)
    n_boundary_points = nelements(domain.boundary.points.geometry)
    leaf_classification = domain.spatial_octree.leaf_classification
    n_interior = count(==(LEAF_INTERIOR), leaf_classification)
    n_boundary = count(==(LEAF_BOUNDARY), leaf_classification)
    n_exterior = count(==(LEAF_EXTERIOR), leaf_classification)

    println(io, "DiscretizedDomain")
    println(io, "  boundary: $n_triangles triangles, $n_boundary_points points")
    println(io, "  regions: $(join(domain.boundary.names, ", "))")
    println(io, "  point_volume: $(length(domain.point_volume)) points")
    print(io, "  spatial_octree leaves: $n_interior interior, $n_boundary boundary, $n_exterior exterior")
    return nothing
end

Base.show(io::IO, ::DiscretizedDomain) = print(io, "DiscretizedDomain")
