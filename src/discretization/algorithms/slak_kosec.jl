"""
    SlakKosec <: AbstractNodeGenerationAlgorithm

Slak-Kosec algorithm for volume point generation with optional octree acceleration.

Starting from the boundary points, every point in turn proposes `n` candidates on the sphere of
radius `h` around it, `h` being the local spacing. A candidate is accepted if it is inside the
domain and no point placed so far — boundary points included — is closer than `h`. The fill ends
when no point has room left around it.

# Fields
- `n::Int` - Number of candidate points per sphere (default: 10)
- `octree::Union{Nothing,TriangleOctree}` - Optional octree for fast isinside queries

# Constructors
```julia
SlakKosec()                          # Default: n=10, no octree
SlakKosec(20)                        # Custom n, no octree
SlakKosec(octree::TriangleOctree)    # Use octree acceleration with n=10
SlakKosec(20, octree)                # Custom n with octree acceleration
```

# Performance
- **Without octree**: sums over all boundary points per `isinside` query, and is unreliable
  closer to the wall than the boundary spacing
- **With octree**: exact and orders of magnitude faster

# Usage Examples

## Standard Usage (Green's function)
```julia
using WhatsThePoint

# Load boundary
boundary = PointBoundary("model.stl", u"m")
cloud = PointCloud(boundary)

# Discretize without octree (slow for large domains)
spacing = ConstantSpacing(1.0u"m")
result = discretize(cloud, spacing; alg=SlakKosec())
```

## Octree-Accelerated Usage (Recommended for large domains)
```julia
using WhatsThePoint

# Load the mesh once; boundary and octree share it
mesh = import_mesh("model.stl", u"m")
boundary = PointBoundary(mesh)
cloud = PointCloud(boundary)
octree = TriangleOctree(mesh; min_ratio=1e-6, classify_leaves=true)

# Use octree-accelerated discretization 
spacing = ConstantSpacing(1.0u"m")
alg = SlakKosec(octree)  # Pass octree to algorithm
result = discretize(cloud, spacing; alg=alg)
```

# References
Šlak J, Kosec G. "On generation of node distributions for meshless PDE discretizations" (2019)
"""
struct SlakKosec{O <: Union{Nothing, TriangleOctree}} <: AbstractNodeGenerationAlgorithm
    n::Int
    octree::O
end
function SlakKosec(n::Integer = 10)
    n >= 1 || throw(ArgumentError("SlakKosec needs at least one candidate per point, got n = $n"))
    return SlakKosec(Int(n), nothing)
end
SlakKosec(octree::TriangleOctree) = SlakKosec(10, octree)

function fill_volume(
        cloud::PointCloud{𝔼{3}, C},
        spacing::AbstractSpacing,
        alg::SlakKosec;
        max_points::Union{Integer, Nothing} = nothing,
        rng::AbstractRNG = default_rng(),
    ) where {C}
    T = CoordRefSystems.mactype(C)
    lu = Unitful.unit(lentype(C))
    h = _numeric_spacing(spacing, lu)
    is_inside = isnothing(alg.octree) ? _inside_test(boundary(cloud)) : p -> isinside(p, alg.octree)

    pts = map(p -> _extract_vertex(T, p, lu), points(boundary(cloud)))
    n_boundary = length(pts)
    grid = _BridsonGrid(
        reduce((a, b) -> min.(a, b), pts), reduce((a, b) -> max.(a, b), pts),
        minimum(p -> _spacing_value(T, h, p), pts),
    )
    foreach(p -> _grid_insert!(grid, p), pts)

    cap = @something(max_points, typemax(Int))
    # A candidate sits exactly `r` from its parent, which must not reject it through roundoff.
    slack = 1 - 64 * eps(T)
    i = 0
    while i < length(pts)
        i += 1
        r = _spacing_value(T, h, pts[i])
        for _ in 1:alg.n
            d = randn(rng, SVector{3, T})
            c = pts[i] + r * d / norm(d)
            _is_clear(grid, pts, c, slack * r) || continue
            is_inside(Point((c .* lu)...)) || continue
            if length(pts) - n_boundary == cap
                @warn "SlakKosec stopped at max_points before the domain was full" max_points
                return PointVolume(_points_with_unit(pts[(n_boundary + 1):end], lu))
            end
            push!(pts, c)
            _grid_insert!(grid, c)
        end
    end
    return PointVolume(_points_with_unit(pts[(n_boundary + 1):end], lu))
end
