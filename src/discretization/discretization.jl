"""
    AbstractNodeGenerationAlgorithm

Abstract supertype for volume discretization algorithms
(`SlakKosec`, `VanDerSandeFornberg`, `FornbergFlyer`, `Orthtree`). To add one, define a subtype
and a method of `WhatsThePoint.fill_volume`.
"""
abstract type AbstractNodeGenerationAlgorithm end

# Discretization algorithms
include("algorithms/height_field.jl")
include("algorithms/fornberg_flyer.jl")
include("algorithms/vandersande_fornberg.jl")
include("algorithms/slak_kosec.jl")
include("algorithms/bridson.jl")
include("algorithms/gradient_limit.jl")
include("algorithms/orthtree.jl")
include("spacing_guidance.jl")

"""
    discretize(bnd::PointBoundary, spacing; alg=auto, max_points=nothing, rng)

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
- `rng`: Random number generator, e.g. `Xoshiro(1)` for a repeatable cloud.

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
        max_points::Union{Integer, Nothing} = nothing,
        rng::AbstractRNG = default_rng(),
    )
    return discretize(PointCloud(bnd), spacing; alg, max_points, rng)
end

"""
    fill_volume(cloud, spacing, alg; max_points, rng) -> PointVolume

Generate the interior points of `cloud`. This is what [`discretize`](@ref) calls, and the method
to define for a new algorithm:

```julia
struct MyFill <: AbstractNodeGenerationAlgorithm end

function WhatsThePoint.fill_volume(
        cloud::PointCloud{𝔼{3}}, spacing::AbstractSpacing, alg::MyFill; max_points, rng,
    )
    # ...
    return PointVolume(points)
end
```

`max_points` is an integer or `nothing`, and all randomness should come from `rng`. The points
must be inside the boundary and in its length unit.
"""
function fill_volume(cloud, spacing, alg; kwargs...)
    throw(
        ArgumentError(
            "$(nameof(typeof(alg))) cannot fill a $(_manifold_dim(manifold(cloud)))D boundary with " *
                "$(nameof(typeof(spacing))). $(_requirements(alg))"
        )
    )
end

_requirements(alg) = "Define `WhatsThePoint.fill_volume` for this combination."
_requirements(::SlakKosec) = "It is 3D only; in 2D leave out `alg` or use `Orthtree(boundary)`."
_requirements(::VanDerSandeFornberg) =
    "It needs a 3D boundary and a ConstantSpacing; otherwise use `Orthtree(mesh)` or `SlakKosec()`."
_requirements(::FornbergFlyer) =
    "It needs a 2D boundary and a ConstantSpacing; otherwise use `Orthtree`."
_requirements(::Orthtree{𝔼{2}}) = "It was built from a 2D boundary; build it with `Orthtree(mesh)`."
_requirements(::Orthtree{𝔼{3}}) = "It was built from a 3D mesh; build it with `Orthtree(boundary)`."

_default_algorithm(bnd::PointBoundary{𝔼{2}}) = Orthtree(bnd)
_default_algorithm(::PointBoundary{𝔼{3}}) = SlakKosec()

"""
    discretize(cloud::PointCloud, spacing; alg=auto, max_points=nothing, rng)

Generate volume points for an existing cloud and return a new PointCloud with the volume populated.
Takes the same keywords as the method for a `PointBoundary`.
"""
function discretize(
        cloud::PointCloud,
        spacing::SpacingLike;
        alg::Union{Nothing, AbstractNodeGenerationAlgorithm} = nothing,
        max_points::Union{Integer, Nothing} = nothing,
        rng::AbstractRNG = default_rng(),
    )
    isnothing(max_points) || max_points >= 1 ||
        throw(ArgumentError("max_points must be at least 1, got $max_points"))
    # The fills place points in Cartesian coordinates.
    crs(cloud) <: Cartesian || throw(
        ArgumentError("discretize needs Cartesian coordinates, got $(crs(cloud)) — convert the boundary first")
    )
    spacing = _as_spacing(spacing)
    alg = @something(alg, _default_algorithm(boundary(cloud)))
    new_volume = fill_volume(cloud, spacing, alg; max_points, rng)
    isempty(new_volume) && throw(
        ArgumentError(
            "$(nameof(typeof(alg))) placed no point inside the domain. The spacing is probably " *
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
