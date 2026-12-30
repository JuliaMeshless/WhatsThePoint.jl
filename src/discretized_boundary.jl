using GeoIO.GeoTables: GeoTable, georef

"""
    struct DiscretizedBoundary{M,C} <: Domain{M,C}

A surface mesh together with the boundary points placed on it.

# Fields
- `triangles`: table with one row per triangle
    - `geometry`: the triangle
    - `region`: number of the region it belongs to
- `points`: table with one row per boundary point
    - `geometry`: the point
    - `triangle`: row of the triangle it lies on
    - `area`: surface area assigned to it
- `names`: name of each region, so region 2 is called `names[2]`
- `triangle_octree`: finds the triangles near a location and tells inside from outside

# Type Parameters
- `M <: Manifold`: the space the surface lives in
- `C <: CRS`: the coordinate reference system, including the units
"""
struct DiscretizedBoundary{M <: Manifold, C <: CRS, T <: GeoTable, P <: GeoTable, O <: TriangleOctree} <: Domain{M, C}
    triangles::T
    points::P
    names::Vector{Symbol}
    triangle_octree::O

    function DiscretizedBoundary(
            triangles::T, points::P, names, triangle_octree::O
        ) where {T <: GeoTable, P <: GeoTable, O <: TriangleOctree}
        M = manifold(triangles.geometry)
        C = crs(triangles.geometry)
        return new{M, C, T, P, O}(triangles, points, names, triangle_octree)
    end
end

"""
    discretize_boundary(file, unit, spacing) -> DiscretizedBoundary

Read a surface mesh and spread boundary points over it, about `spacing` apart.

Mesh files carry no units: `unit` says what the numbers in the file mean. All triangles
start in one region called `:surface`. A mesh with flipped or inside-out triangles is an
error.

```julia
boundary = discretize_boundary("model.stl", mm, ConstantSpacing(1mm))
```
"""
function discretize_boundary(file::AbstractString, unit::Unitful.Units, spacing::AbstractSpacing)
    mesh = import_mesh(file, unit)
    number_type = CoordRefSystems.mactype(crs(mesh))
    min_ratio = _auto_min_ratio(number_type, nelements(mesh), 3)   # as in Orthtree(mesh)
    triangle_octree = TriangleOctree(mesh; min_ratio)

    points, triangle, area = _sample_surface(mesh, spacing)

    region = ones(Int, nelements(mesh))
    return DiscretizedBoundary(
        georef((; region), mesh),
        georef((; triangle, area), points),
        [:surface],
        triangle_octree,
    )
end

function Base.show(io::IO, ::MIME"text/plain", boundary::DiscretizedBoundary)
    println(io, "DiscretizedBoundary")
    println(io, "  $(nelements(boundary.triangles.geometry)) triangles")
    println(io, "  $(nelements(boundary.points.geometry)) points")
    print(io, "  regions:")
    for (number, name) in enumerate(boundary.names)
        n_triangles = count(==(number), boundary.triangles.region)
        print(io, "\n    $name: $n_triangles triangles")
    end
    return nothing
end

Base.show(io::IO, ::DiscretizedBoundary) = print(io, "DiscretizedBoundary")
