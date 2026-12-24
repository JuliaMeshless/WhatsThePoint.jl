"""
    struct PointBoundary{M,C} <: Domain{M,C}

A boundary of points.

# Fields
- `surfaces`: Named surfaces forming the boundary

# Type Parameters
- `M <: Manifold`: The manifold type
- `C <: CRS`: The coordinate reference system
"""
struct PointBoundary{M <: Manifold, C <: CRS} <: Domain{M, C}
    surfaces::LittleDict{Symbol, PointSurface{M, C}}

    #basic constructor starting from surfaces
    function PointBoundary(
            surfaces::LittleDict{Symbol, <:PointSurface{M, C}},
        ) where {M <: Manifold, C <: CRS}
        foreach(_check_surface_name, keys(surfaces))
        return new{M, C}(surfaces)
    end
end

PointBoundary(points, normals, areas) = _single_surface_boundary(PointSurface(points, normals, areas))

# `global_to_local` reports volume points as `(:volume, i)`.
function _check_surface_name(name::Symbol)
    name === :volume && throw(ArgumentError("a surface cannot be named :volume, which denotes the interior points"))
    return name
end

"""
    PointBoundary(name => surface, ...)

Boundary from named surfaces, e.g. `PointBoundary(:inlet => inlet, :wall => wall)`.
"""
PointBoundary(named::Pair{Symbol, <:PointSurface}...) = _boundary_from(named)

"""
    PointBoundary(points; k = 5)

Boundary with the single surface `:surface1`, whose normals and areas are estimated from the
points (see [`PointSurface`](@ref)).
"""
PointBoundary(points; k::Integer = 5) = _single_surface_boundary(PointSurface(points; k))

function _single_surface_boundary(surf::PointSurface)
    return PointBoundary(LittleDict{Symbol, PointSurface{manifold(surf), crs(surf)}}(:surface1 => surf))
end

"""
    PointBoundary(filepath, unit::Unitful.Units)

Load a surface mesh and take its face centers as boundary points. The file's
raw coordinates are reinterpreted in `unit` (see [`import_mesh`](@ref)); run
[`geometry_info`](@ref) first when unsure which unit the file was exported in.
"""
PointBoundary(filepath::AbstractString, unit::Unitful.Units) = PointBoundary(import_mesh(filepath, unit))

# A bare path would otherwise fall into the generic `points` method and fail
# deep inside it.
PointBoundary(filepath::AbstractString) = _throw_missing_unit("PointBoundary", filepath)

function _throw_missing_unit(name, filepath)
    throw(
        ArgumentError(
            "$name(filepath) requires a unit, e.g. $name($(repr(filepath)), u\"mm\"). " *
                "Mesh files carry no unit metadata — run geometry_info(filepath) to inspect the raw extents.",
        )
    )
end

"""
    PointBoundary(mesh::SimpleMesh)

Create a `PointBoundary` from a `SimpleMesh` by taking the centroids of its
elements as points, with the elements' own normals (from their winding) and
areas. Elements of zero area have no normal and are dropped with a warning.

The points are only as evenly spaced as the mesh; use
`PointBoundary(mesh, spacing)` to sample the surface at a chosen spacing.
"""
function PointBoundary(mesh::SimpleMesh)
    points, normals, areas = _face_samples(mesh)
    return PointBoundary(points, normals, areas)
end

function _face_samples(mesh::SimpleMesh)
    faces = collect(elements(mesh))
    areas = map(Meshes.area, faces)
    keep = findall(>(zero(eltype(areas))), areas)
    n_dropped = length(faces) - length(keep)
    n_dropped > 0 && @warn "Dropped $n_dropped mesh element(s) of zero area"
    isempty(keep) && throw(ArgumentError("mesh has no element with a nonzero area"))
    normals = map(f -> (n = Meshes.normal(f); SVector(ntuple(d -> ustrip(n[d]), length(n)))), faces[keep])
    return map(centroid, faces[keep]), normals, areas[keep]
end

Base.copy(boundary::PointBoundary) = _boundary_from(n => copy(s) for (n, s) in pairs(namedsurfaces(boundary)))

"Boundary from an iterator of `name => surface` pairs."
function _boundary_from(named)
    surf = last(first(named))
    surfaces = LittleDict{Symbol, PointSurface{manifold(surf), crs(surf)}}()
    foreach(((name, s),) -> surfaces[name] = s, named)
    return PointBoundary(surfaces)
end

to(boundary::PointBoundary) = to.(points(boundary))
centroid(boundary::PointBoundary) = _centroid(points(boundary))
boundingbox(boundary::PointBoundary) = _boundingbox(points(boundary))

boundary(boundary::PointBoundary) = boundary

"""
    namedsurfaces(boundary::PointBoundary)

Return the ordered dictionary mapping surface names (`Symbol`) to their `PointSurface`s.
"""
namedsurfaces(boundary::PointBoundary) = boundary.surfaces

"""
    surfaces(boundary::PointBoundary)

Return an iterator over the boundary's `PointSurface`s (without their names).
"""
surfaces(boundary::PointBoundary) = values(boundary.surfaces)
normal(boundary::PointBoundary) = mapreduce(normal, vcat, surfaces(boundary))
area(boundary::PointBoundary) = mapreduce(area, vcat, surfaces(boundary))

"""
    hassurface(boundary::PointBoundary, name) -> Bool

Return `true` if the boundary has a surface named `name`.
"""
hassurface(boundary::PointBoundary, name) = haskey(namedsurfaces(boundary), name)

# Index-space conversion utilities

"""
    surface_offset(boundary::PointBoundary, name::Symbol) -> Int

Return the global offset for the start of surface `name` within the boundary.
The first point of surface `name` has boundary-global index `surface_offset(...) + 1`.
"""
function surface_offset(boundary::PointBoundary, name::Symbol)
    offset = 0
    for (n, s) in pairs(namedsurfaces(boundary))
        n == name && return offset
        offset += length(s)
    end
    throw(ArgumentError("Surface :$name not found in boundary"))
end

"""
    local_to_global(boundary::PointBoundary, name::Symbol, local_idx::Int) -> Int

Convert a surface-local index to a boundary-global index.
"""
function local_to_global(boundary::PointBoundary, name::Symbol, local_idx::Int)
    return surface_offset(boundary, name) + local_idx
end

"""
    global_to_local(boundary::PointBoundary, global_idx::Int) -> (Symbol, Int)

Convert a boundary-global index to a `(surface_name, local_index)` tuple.
"""
function global_to_local(boundary::PointBoundary, global_idx::Int)
    global_idx >= 1 || throw(BoundsError(boundary, global_idx))
    offset = 0
    for (name, s) in pairs(namedsurfaces(boundary))
        if global_idx <= offset + length(s)
            return (name, global_idx - offset)
        end
        offset += length(s)
    end
    throw(BoundsError(boundary, global_idx))
end

"""
    points(boundary::PointBoundary)

Return vector of all points from all surfaces in the boundary.
"""
function points(boundary::PointBoundary{M, C}) where {M, C}
    return convert(Vector{Point{M, C}}, mapreduce(points, vcat, surfaces(boundary)))
end

Meshes.nelements(boundary::PointBoundary) = length(boundary)

Base.length(boundary::PointBoundary) = sum(s -> length(s)::Int, surfaces(boundary); init = 0)

"""
    names(boundary::PointBoundary) -> Vector{Symbol}

Return the names of all surfaces in the boundary.
"""
Base.names(boundary::PointBoundary) = collect(keys(namedsurfaces(boundary)))
Base.size(boundary::PointBoundary) = (length(boundary),)
Meshes.element(boundary::PointBoundary, i::Int) = boundary[i]
Base.getindex(boundary::PointBoundary, name::Symbol) = namedsurfaces(boundary)[name]
function Base.getindex(boundary::PointBoundary{M, C}, index::Int) where {M, C}
    name, local_idx = global_to_local(boundary, index)
    return points(boundary[name])[local_idx]::Point{M, C}
end
function Base.setindex!(boundary::PointBoundary, surf::PointSurface, name::Symbol)
    _check_surface_name(name)
    hassurface(boundary, name) && throw(ArgumentError("there already is a surface $(repr(name)); delete! it first to replace it"))
    namedsurfaces(boundary)[name] = surf
    return nothing
end

Base.eltype(::Type{<:PointBoundary{M, C}}) where {M, C} = Point{M, C}
# Collects the points once; looking each one up walks the surfaces every time.
Base.iterate(boundary::PointBoundary, state = (points(boundary), 1)) = _iterate_points(state...)
_iterate_points(pts, i) = i > length(pts) ? nothing : (pts[i], (pts, i + 1))

Base.delete!(boundary::PointBoundary, name::Symbol) = delete!(namedsurfaces(boundary), name)

# pretty printing
function Base.show(io::IO, ::MIME"text/plain", boundary::PointBoundary{Dim, T}) where {Dim, T}
    println(io, "PointBoundary{$Dim, $T}")
    println(io, "├─$(length(boundary)) points")
    return if !isnothing(namedsurfaces(boundary))
        println(io, "└─Surfaces")
        N = length(namedsurfaces(boundary))
        for (i, name) in enumerate(names(boundary))
            i < N ? println(io, "  ├─$(name)") : println(io, "  └─$(name)")
        end
    end
end

Base.show(io::IO, bnd::PointBoundary) = print(io, "PointBoundary($(length(bnd)) points)")
