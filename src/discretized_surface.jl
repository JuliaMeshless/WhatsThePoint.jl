using GeoIO.GeoTables: GeoTable, georef

"""
    struct DiscretizedSurface{M,C} <: Domain{M,C}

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

# Type Parameters
- `M <: Manifold`: the space the surface lives in
- `C <: CRS`: the coordinate reference system, including the units
"""
struct DiscretizedSurface{M <: Manifold, C <: CRS, T <: GeoTable, P <: GeoTable} <: Domain{M, C}
    triangles::T
    points::P
    names::Vector{Symbol}

    function DiscretizedSurface(triangles::T, points::P, names) where {T <: GeoTable, P <: GeoTable}
        M = manifold(triangles.geometry)
        C = crs(triangles.geometry)
        return new{M, C, T, P}(triangles, points, names)
    end
end

"""
    discretize_boundary(file, unit, spacing) -> DiscretizedSurface

Read a surface mesh and spread boundary points over it, about `spacing` apart.

Mesh files carry no units: `unit` says what the numbers in the file mean. All triangles
start in one region called `:surface`.

```julia
surf = discretize_boundary("model.stl", mm, ConstantSpacing(1mm))
```
"""
function discretize_boundary(file::AbstractString, unit::Unitful.Units, spacing::AbstractSpacing)
    mesh = import_mesh(file, unit)
    points, triangle, area = _sample_surface(mesh, spacing)

    region = ones(Int, nelements(mesh))
    return DiscretizedSurface(
        georef((; region), mesh),
        georef((; triangle, area), points),
        [:surface],
    )
end

function Base.show(io::IO, ::MIME"text/plain", surf::DiscretizedSurface)
    println(io, "DiscretizedSurface")
    println(io, "  $(nelements(surf.triangles.geometry)) triangles")
    println(io, "  $(nelements(surf.points.geometry)) points")
    print(io, "  regions:")
    for (number, name) in enumerate(surf.names)
        n_triangles = count(==(number), surf.triangles.region)
        print(io, "\n    $name: $n_triangles triangles")
    end
    return nothing
end

Base.show(io::IO, ::DiscretizedSurface) = print(io, "DiscretizedSurface")
