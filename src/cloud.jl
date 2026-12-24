"""
    struct PointCloud{M,C,T,V} <: Domain{M,C}

A point cloud with optional topology (connectivity).

# Type Parameters
- `M<:Manifold` - manifold type
- `C<:CRS` - coordinate reference system
- `T<:AbstractTopology` - topology type for cloud-level connectivity
- `V<:PointVolume{M,C}` - type of the volume
"""
struct PointCloud{M <: Manifold, C <: CRS, T <: AbstractTopology, V <: PointVolume{M, C}} <: Domain{M, C}
    boundary::PointBoundary{M, C}
    volume::V
    topology::T
end

function PointCloud(boundary::PointBoundary{M, C}, volume::PointVolume{M, C}) where {M, C}
    return PointCloud(boundary, volume, NoTopology())
end

function PointCloud(boundary::PointBoundary{M, C}) where {M, C}
    vol = PointVolume{M, C}()
    return PointCloud(copy(boundary), vol, NoTopology())
end

PointCloud(filepath::AbstractString, unit::Unitful.Units) = PointCloud(PointBoundary(filepath, unit))
PointCloud(filepath::AbstractString) = _throw_missing_unit("PointCloud", filepath)

"""
    PointCloud(boundary::PointBoundary{M,C1}, volume::PointVolume{M,C2}, topo)

When boundary and volume carry different machine types (e.g. a Float32 boundary
from binary STL combined with Float64 volume points from the Orthtree algorithm),
promote both to their common promoted type so a single-CRS `PointCloud` can be
assembled. This makes the cloud construction robust to any `Real` mactype
combination rather than failing on a CRS mismatch. CRS that differ in more
than machine type (units, CRS kind) are rejected with an `ArgumentError`.
"""
function PointCloud(
        boundary::PointBoundary{M, C1},
        volume::PointVolume{M, C2},
        topo::T = NoTopology(),
    ) where {M, C1, C2, T <: AbstractTopology}
    TC = promote_type(CoordRefSystems.mactype(C1), CoordRefSystems.mactype(C2))
    bnd = _promote_mactype(boundary, TC)
    vol = _promote_mactype(volume, TC)
    # Guard against re-dispatching into this same method forever: only the
    # machine type is promoted, so any other CRS difference must throw.
    crs(bnd) === crs(vol) || throw(
        ArgumentError(
            "boundary and volume CRS still differ after machine-type promotion " *
                "($(crs(bnd)) vs $(crs(vol))): mixed units or CRS kinds cannot be " *
                "combined into one PointCloud — convert one side first",
        ),
    )
    return PointCloud(bnd, vol, topo)
end

"""
    copy(x::Union{PointCloud, PointBoundary, PointSurface, PointVolume})

Independent copy: changing the surfaces, normals or topology of one leaves the other alone.
"""
Base.copy(cloud::PointCloud) =
    PointCloud(copy(boundary(cloud)), copy(volume(cloud)), copy(topology(cloud)))

# --- mactype promotion helpers ---

@inline _promote_mactype_point(p::Point, ::Type{T}) where {T} = Point((T.(to(p)))...)

function _promote_mactype(surf::PointSurface{M, C}, ::Type{T}) where {M, C, T}
    CoordRefSystems.mactype(C) === T && return surf
    pts = [_promote_mactype_point(p, T) for p in points(surf)]
    nrm = [T.(n) for n in normal(surf)]
    ar = [one(T) * a for a in area(surf)]
    return PointSurface(pts, nrm, ar)
end

function _promote_mactype(bnd::PointBoundary{M, C}, ::Type{T}) where {M, C, T}
    CoordRefSystems.mactype(C) === T && return bnd
    promoted = [name => _promote_mactype(surf, T) for (name, surf) in namedsurfaces(bnd)]
    surfaces = LittleDict{Symbol, typeof(last(first(promoted)))}(promoted...)
    return PointBoundary(surfaces)
end

function _promote_mactype(vol::PointVolume{M, C}, ::Type{T}) where {M, C, T}
    CoordRefSystems.mactype(C) === T && return vol
    pts = [_promote_mactype_point(p, T) for p in points(vol)]
    return PointVolume(pts, topology(vol))
end

Base.length(cloud::PointCloud) = length(boundary(cloud)) + length(volume(cloud))
Base.size(cloud::PointCloud) = (length(cloud),)
Meshes.element(cloud::PointCloud, i::Int) = cloud[i]
Meshes.centroid(cloud::PointCloud) = _centroid(points(cloud))

# `==` is inherited from `Meshes.Domain` and compares the points alone.
Base.hash(x::Union{PointCloud, PointBoundary, PointVolume}, h::UInt) = hash(collect(points(x)), h)
Base.hash(surf::PointSurface, h::UInt) = hash(collect(parent(surf)), h)
Base.getindex(cloud::PointCloud, name::Symbol) = boundary(cloud)[name]
function Base.setindex!(cloud::PointCloud, surf::PointSurface, name::Symbol)
    boundary(cloud)[name] = surf
    rebuild_topology!(cloud)
    return nothing
end
function Base.getindex(cloud::PointCloud{M, C}, index::Int) where {M, C}
    component, local_idx = global_to_local(cloud, index)
    if component === :volume
        return volume(cloud)[local_idx]
    else
        return points(cloud[component])[local_idx]::Point{M, C}
    end
end
Base.eltype(::Type{<:PointCloud{M, C}}) where {M, C} = Point{M, C}
Base.iterate(cloud::PointCloud, state = (points(cloud), 1)) = _iterate_points(state...)
Base.names(cloud::PointCloud) = names(boundary(cloud))

to(cloud::PointCloud) = to.(points(cloud))
function to(namedsurfaces::LittleDict{Symbol, <:PointSurface})
    return mapreduce(to, vcat, values(namedsurfaces))
end
"""
    boundary(cloud::PointCloud)

Return the cloud's `PointBoundary`.
"""
boundary(cloud::PointCloud) = cloud.boundary

"""
    volume(cloud::PointCloud)

Return the cloud's `PointVolume` of interior points.
"""
volume(cloud::PointCloud) = cloud.volume
namedsurfaces(cloud::PointCloud) = namedsurfaces(boundary(cloud))
surfaces(cloud::PointCloud) = surfaces(boundary(cloud))
normal(cloud::PointCloud) = mapreduce(normal, vcat, surfaces(cloud))
area(cloud::PointCloud) = mapreduce(area, vcat, surfaces(cloud))

hassurface(cloud::PointCloud, name) = hassurface(boundary(cloud), name)

# Index-space conversion utilities

"""
    local_to_global(cloud::PointCloud, name::Symbol, local_idx::Int) -> Int

Convert a surface-local index to a cloud-global index.
"""
function local_to_global(cloud::PointCloud, name::Symbol, local_idx::Int)
    return local_to_global(boundary(cloud), name, local_idx)
end

"""
    volume_to_global(cloud::PointCloud, local_idx::Int) -> Int

Convert a volume-local index to a cloud-global index.
"""
volume_to_global(cloud::PointCloud, local_idx::Int) = length(boundary(cloud)) + local_idx

"""
    global_to_local(cloud::PointCloud, global_idx::Int) -> (Symbol, Int)

Convert a cloud-global index to a `(component, local_index)` tuple.
Returns `(:volume, local_idx)` for volume indices, or
`(surface_name, local_idx)` for boundary indices.
"""
function global_to_local(cloud::PointCloud, global_idx::Int)
    1 <= global_idx <= length(cloud) || throw(BoundsError(cloud, global_idx))
    b = boundary(cloud)
    if global_idx <= length(b)
        return global_to_local(b, global_idx)
    else
        return (:volume, global_idx - length(b))
    end
end

# Topology accessors
"""
    topology(cloud::PointCloud)

Return the topology of the point cloud.
"""
topology(cloud::PointCloud) = cloud.topology

"""
    hastopology(cloud::PointCloud)

Check if point cloud has a topology (not NoTopology).
"""
hastopology(cloud::PointCloud) = !isa(topology(cloud), NoTopology)

"""
    neighbors(cloud::PointCloud)

Return all neighbor lists from the topology. Throws error if no topology or invalid.
"""
neighbors(cloud::PointCloud) = neighbors(topology(cloud))

"""
    neighbors(cloud::PointCloud, i::Int)

Return neighbors of point `i`. Throws error if no topology or invalid.
"""
neighbors(cloud::PointCloud, i::Integer) = neighbors(topology(cloud), i)

# Topology operations (functional style - return new clouds)
"""
    set_topology(cloud::PointCloud, ::Type{KNNTopology}, k::Int)

Build and return new cloud with k-nearest neighbor topology.
"""
function set_topology(cloud::PointCloud, ::Type{KNNTopology}, k::Integer)
    pts = points(cloud)
    adj = _build_knn_neighbors(pts, k)
    topo = KNNTopology(adj, Int(k))
    return PointCloud(copy(boundary(cloud)), copy(volume(cloud)), topo)
end

"""
    set_topology(cloud::PointCloud, ::Type{RadiusTopology}, radius)

Build and return new cloud with radius-based topology.
"""
function set_topology(cloud::PointCloud, ::Type{RadiusTopology}, radius)
    pts = points(cloud)
    adj = _build_radius_neighbors(pts, radius)
    topo = RadiusTopology(adj, radius)
    return PointCloud(copy(boundary(cloud)), copy(volume(cloud)), topo)
end

"""
    rebuild_topology!(cloud::PointCloud)

Rebuild topology in place using same parameters. No-op if NoTopology.
"""
function rebuild_topology!(cloud::PointCloud)
    pts = points(cloud)
    rebuild_topology!(topology(cloud), pts)
    return nothing
end

"""
    points(cloud::PointCloud)

Return vector of all points (boundary + volume).
"""
function points(cloud::PointCloud{M, C}) where {M, C}
    return convert(Vector{Point{M, C}}, vcat(points(boundary(cloud)), points(volume(cloud))))
end
function Meshes.nelements(cloud::PointCloud)
    return Meshes.nelements(boundary(cloud)) + Meshes.nelements(volume(cloud))
end
function Meshes.boundingbox(cloud::PointCloud)
    return _boundingbox(points(cloud))
end

# pretty printing
function Base.show(io::IO, ::MIME"text/plain", cloud::PointCloud)
    M, C = manifold(cloud), crs(cloud)
    println(io, "PointCloud{$M, $C}")
    println(io, "├─$(length(cloud)) points")
    has_vol = !iszero(length(cloud.volume))
    if !isnothing(namedsurfaces(cloud))
        println(io, "├─Boundary: $(length(boundary(cloud))) points")
        N = length(namedsurfaces(cloud))
        vert = "│ "
        for (i, name) in enumerate(names(boundary(cloud)))
            char = i < N ? "├" : "└"
            println(io, vert * char * "─$(name)")
        end
    end
    if has_vol
        println(io, "├─Volume: $(length(volume(cloud))) points")
    end
    topo = topology(cloud)
    topo_name = nameof(typeof(topo))
    return println(io, "└─Topology: $topo_name")
end

Base.show(io::IO, cloud::PointCloud) =
    print(io, "PointCloud($(length(boundary(cloud))) boundary + $(length(volume(cloud))) volume points)")
