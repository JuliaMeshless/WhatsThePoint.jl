"""
    abstract type AbstractTopology{S}

Abstract base type for point cloud topology (connectivity).
Type parameter `S` is the storage format for neighbor indices.
"""
abstract type AbstractTopology{S} end

"""
    struct NoTopology <: AbstractTopology{Nothing}

Singleton type representing no topology. Default for PointCloud.
"""
struct NoTopology <: AbstractTopology{Nothing} end

"""
    mutable struct KNNTopology{S} <: AbstractTopology{S}

k-nearest neighbors topology.

# Fields
- `neighbors::S` - neighbor indices storage
- `k::Int` - number of neighbors per point
"""
mutable struct KNNTopology{S} <: AbstractTopology{S}
    neighbors::S
    k::Int
end

"""
    mutable struct RadiusTopology{S,R} <: AbstractTopology{S}

Radius-based topology where neighbors are all points within a given radius.

# Fields
- `neighbors::S` - neighbor indices storage
- `radius::R` - search radius: a length, an `AbstractSpacing`, or a function of position
"""
mutable struct RadiusTopology{S, R} <: AbstractTopology{S}
    neighbors::S
    radius::R
end

Base.copy(t::NoTopology) = t
Base.copy(t::KNNTopology) = KNNTopology(copy.(t.neighbors), t.k)
Base.copy(t::RadiusTopology) = RadiusTopology(copy.(t.neighbors), t.radius)

# Adjacency list type alias
const AdjacencyList = Vector{Vector{Int}}

"""
    neighbors(t::AbstractTopology)

Return the neighbor storage from a topology.
"""
neighbors(t::AbstractTopology) = t.neighbors

"""
    neighbors(t::AbstractTopology, i::Int)

Return neighbors of point `i`.
"""
neighbors(t::AbstractTopology, i::Integer) = t.neighbors[i]

neighbors(::NoTopology) = _throw_no_topology()
neighbors(::NoTopology, ::Integer) = _throw_no_topology()

_throw_no_topology() = throw(
    ArgumentError("no neighbors have been computed — build them with set_topology(x, KNNTopology, k)")
)

"""
    isvalid(t::AbstractTopology)

Check if topology is valid. With immutable design, topology is always valid if it exists.
"""
Base.isvalid(::Union{KNNTopology, RadiusTopology}) = true
Base.isvalid(::NoTopology) = true

# Build functions for creating topology from points

"""
    _build_knn_neighbors(points, k) -> Vector{Vector{Int}}

The `k` nearest neighbors of each point, nearest first, the point itself excluded.
"""
_build_knn_neighbors(points, k::Integer) = first(_knn(points, k))

"""
    _build_radius_neighbors(points, radius) -> Vector{Vector{Int}}

Neighbors within `radius` of each point, the point itself excluded. `radius` is a length, an
`AbstractSpacing`, or a function of position returning a length.
"""
function _build_radius_neighbors(points, radius)
    len_unit = _len_unit(points)
    r = _as_spacing(radius)
    x = _coordinates(points)
    tree = KDTree(x)
    return tmap(eachindex(points, x)) do i
        filter!(!=(i), inrange(tree, x[i], ustrip(len_unit, r(points[i]))))
    end
end

# In-place rebuild functions

"""
    rebuild_topology!(topo::NoTopology, points)

No-op for NoTopology (nothing to rebuild).
"""
rebuild_topology!(::NoTopology, points) = nothing

"""
    rebuild_topology!(topo::KNNTopology, points)

Rebuild k-nearest neighbor topology in place.
"""
function rebuild_topology!(topo::KNNTopology, points)
    topo.neighbors = _build_knn_neighbors(points, topo.k)
    return nothing
end

"""
    rebuild_topology!(topo::RadiusTopology, points)

Rebuild radius-based topology in place.
"""
function rebuild_topology!(topo::RadiusTopology, points)
    topo.neighbors = _build_radius_neighbors(points, topo.radius)
    return nothing
end

# Pretty printing
function Base.show(io::IO, ::MIME"text/plain", t::KNNTopology)
    n = length(t.neighbors)
    println(io, "KNNTopology")
    println(io, "├─k: $(t.k)")
    return println(io, "└─points: $n")
end

function Base.show(io::IO, ::MIME"text/plain", t::RadiusTopology)
    n = length(t.neighbors)
    println(io, "RadiusTopology")
    println(io, "├─radius: $(t.radius)")
    return println(io, "└─points: $n")
end

Base.show(io::IO, ::NoTopology) = print(io, "NoTopology()")
Base.show(io::IO, t::KNNTopology) = print(io, "KNNTopology(k=$(t.k))")
Base.show(io::IO, t::RadiusTopology) = print(io, "RadiusTopology(r=$(t.radius))")
