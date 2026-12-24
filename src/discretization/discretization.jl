"""
    AbstractNodeGenerationAlgorithm

Abstract supertype for volume discretization algorithms
(`SlakKosec`, `VanDerSandeFornberg`, `FornbergFlyer`, `Orthtree`).
"""
abstract type AbstractNodeGenerationAlgorithm end

# Discretization algorithms
include("algorithms/fornberg_flyer.jl")
include("algorithms/vandersande_fornberg.jl")
include("algorithms/slak_kosec.jl")
include("algorithms/bridson.jl")
include("algorithms/gradient_limit.jl")
include("algorithms/orthtree.jl")
include("spacing_guidance.jl")

"""
    discretize(bnd::PointBoundary, spacing; alg=auto, max_points=nothing)

Generate volume points for the given boundary and return a new PointCloud.

`spacing` is an [`AbstractSpacing`](@ref), a bare length such as `1mm`, or a function of
position returning a length. Its unit need not match the boundary's.

# Keyword Arguments
- `alg`: Discretization algorithm (default: `SlakKosec()` in 3D; in 2D, an
  `Orthtree` built from the boundary loops — pass `alg = FornbergFlyer()` for the
  older height-field fill, which requires `ConstantSpacing`)
- `max_points`: Optional cap on the number of volume points. `SlakKosec` and `Orthtree`
  stop by themselves once the domain is full, so it is only a safeguard for them; the
  other algorithms default to 10_000_000. Hitting the cap leaves part of the domain
  unfilled and warns.

# Example
```julia
mesh = import_mesh("model.stl", u"m")
boundary = PointBoundary(mesh)
cloud = discretize(boundary, 3.0m; alg=Orthtree(mesh))
```

!!! note
    WhatsThePoint's `discretize` generates volume fill points from a boundary.
    This differs from Meshes.jl's `discretize` which converts continuous geometry
    into a mesh. No dispatch collision exists — argument types are distinct.
"""
function discretize(
        bnd::PointBoundary,
        spacing::SpacingLike;
        alg::Union{Nothing, AbstractNodeGenerationAlgorithm} = nothing,
        max_points::Union{Int, Nothing} = nothing,
    )
    return discretize(PointCloud(bnd), spacing; alg, max_points)
end

"""
    _resolve_alg(bnd, spacing, alg) -> AbstractNodeGenerationAlgorithm

Pick (or validate) the algorithm for a boundary, dispatching on its manifold.
Single place for the decision, so the `PointBoundary` and `PointCloud` entry
points cannot drift, and so every rejected combination throws an instructive
`ArgumentError` rather than deferring to a raw `MethodError` inside
`_discretize_volume` dispatch.
"""
_resolve_alg(bnd::PointBoundary{𝔼{2}}, spacing, ::Nothing) = Orthtree(bnd)

_resolve_alg(::PointBoundary{𝔼{3}}, spacing, ::Nothing) = SlakKosec()

_resolve_alg(::PointBoundary{𝔼{2}}, spacing, alg::Orthtree{𝔼{2}}) = alg

_resolve_alg(::PointBoundary{𝔼{3}}, spacing, alg::Orthtree{𝔼{3}}) = alg

function _resolve_alg(::PointBoundary{𝔼{2}}, spacing, alg::Orthtree)
    throw(
        ArgumentError(
            "this `Orthtree` indexes 3D geometry ($(nameof(typeof(alg.geometry)))) and " *
                "cannot fill a 2D boundary — build the 2D one with `Orthtree(bnd)`, " *
                "which indexes the boundary loops with a `SegmentQuadtree`."
        )
    )
end

function _resolve_alg(::PointBoundary{𝔼{3}}, spacing, alg::Orthtree)
    throw(
        ArgumentError(
            "this `Orthtree` indexes 2D geometry ($(nameof(typeof(alg.geometry)))) and " *
                "cannot fill a 3D boundary — build the 3D one with `Orthtree(mesh)`, " *
                "which indexes the surface mesh with a `TriangleOctree`."
        )
    )
end

function _resolve_alg(::PointBoundary{𝔼{2}}, spacing, alg::FornbergFlyer)
    spacing isa ConstantSpacing || throw(
        ArgumentError(
            "FornbergFlyer only supports ConstantSpacing; got $(nameof(typeof(spacing))). " *
                "For a graded spacing in 2D use the default `Orthtree` (drop the `alg` " *
                "keyword, or pass `alg = Orthtree(bnd)`)."
        )
    )
    return alg
end

_resolve_alg(::PointBoundary{𝔼{3}}, spacing, alg::SlakKosec) = alg

function _resolve_alg(::PointBoundary{𝔼{3}}, spacing, alg::VanDerSandeFornberg)
    spacing isa ConstantSpacing || throw(
        ArgumentError(
            "VanDerSandeFornberg only supports ConstantSpacing; got " *
                "$(nameof(typeof(spacing))). For a graded spacing in 3D use `SlakKosec` " *
                "(the default) or `Orthtree(mesh)`."
        )
    )
    return alg
end

function _resolve_alg(::PointBoundary{𝔼{2}}, spacing, alg::AbstractNodeGenerationAlgorithm)
    throw(
        ArgumentError(
            "2D discretization supports Orthtree (the default) and FornbergFlyer " *
                "(ConstantSpacing only); got $(nameof(typeof(alg)))."
        )
    )
end

function _resolve_alg(::PointBoundary{𝔼{3}}, spacing, alg::AbstractNodeGenerationAlgorithm)
    throw(
        ArgumentError(
            "3D discretization supports SlakKosec (the default), VanDerSandeFornberg " *
                "(ConstantSpacing only), and Orthtree; got $(nameof(typeof(alg)))."
        )
    )
end

function _resolve_alg(bnd::PointBoundary, spacing, alg)
    throw(
        ArgumentError(
            "discretize supports 2D and 3D Euclidean boundaries; got $(typeof(bnd))."
        )
    )
end

"""
    discretize(cloud::PointCloud, spacing; alg=auto, max_points=nothing)

Generate volume points for an existing cloud and return a new PointCloud with the volume populated.
Takes the same keywords as the method for a `PointBoundary`.
"""
function discretize(
        cloud::PointCloud,
        spacing::SpacingLike;
        alg::Union{Nothing, AbstractNodeGenerationAlgorithm} = nothing,
        max_points::Union{Int, Nothing} = nothing,
    )
    isnothing(max_points) || max_points >= 1 ||
        throw(ArgumentError("max_points must be at least 1, got $max_points"))
    spacing = _as_spacing(spacing)
    resolved = _resolve_alg(boundary(cloud), spacing, alg)
    new_volume = _discretize_volume(cloud, spacing, resolved; max_points = max_points)
    isempty(new_volume) && throw(
        ArgumentError(
            "$(nameof(typeof(resolved))) placed no point inside the domain. The spacing is probably " *
                "too coarse for it (see `suggest_spacing`); otherwise check that the boundary is " *
                "closed and its normals point outward."
        )
    )
    return PointCloud(copy(boundary(cloud)), new_volume, NoTopology())
end

function calculate_ninit(cloud::PointCloud{𝔼{3}}, s::ConstantSpacing)
    bbox = boundingbox(cloud)
    extent = maximum(bbox) - minimum(bbox)
    return (ceil(Int, Unitful.NoUnits(extent[1] * 10 / s.Δx)), ceil(Int, Unitful.NoUnits(extent[2] * 10 / s.Δx)))
end

function calculate_ninit(cloud::PointCloud{𝔼{2}}, s::ConstantSpacing)
    bbox = boundingbox(cloud)
    extent = maximum(bbox) - minimum(bbox)
    return ceil(Int, Unitful.NoUnits(extent[1] * 10 / s.Δx))
end
