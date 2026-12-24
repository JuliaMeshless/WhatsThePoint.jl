"""
    AbstractSpacing

Interface for spacing functions that control node density during discretization.

A subtype must be callable with a `Point` and return the desired node spacing at
that location as a positive `Unitful.Length`, in any length unit:

    (s::MySpacing)(p::Point) -> Unitful.Length

Optionally, extend `WhatsThePoint.minimum_spacing(s::MySpacing)` to return the finest
spacing the field prescribes. [`Orthtree`](@ref) sizes its node tree from it.

See [`ConstantSpacing`](@ref), [`LogLike`](@ref), and [`BoundaryLayerSpacing`](@ref) for
concrete implementations.
"""
abstract type AbstractSpacing end

"""
    minimum_spacing(s::AbstractSpacing) -> Union{Unitful.Length, Nothing}

Finest spacing the field prescribes anywhere, or `nothing` when it is unknown.
"""
minimum_spacing(::AbstractSpacing) = nothing

function _check_positive(name, h)
    h > zero(h) || throw(ArgumentError("$name must be a positive length, got $h"))
    return h
end

"""
    ConstantSpacing(Δx::Unitful.Length) <: AbstractSpacing

Constant node spacing.
"""
struct ConstantSpacing{L <: Unitful.Length} <: AbstractSpacing
    Δx::L
    ConstantSpacing(Δx::L) where {L <: Unitful.Length} = new{L}(_check_positive("spacing", Δx))
end
(s::ConstantSpacing)() = s.Δx
(s::ConstantSpacing)(_) = s.Δx
minimum_spacing(s::ConstantSpacing) = s.Δx

# ----------------------------------------------------------------------------
# What the package accepts as a spacing
# ----------------------------------------------------------------------------

struct _FunctionSpacing{F} <: AbstractSpacing
    f::F
end
(s::_FunctionSpacing)(p) = s.f(p)

# Everything the entry points accept as a spacing.
const SpacingLike = Union{AbstractSpacing, Unitful.Length, Function}

_as_spacing(s::AbstractSpacing) = s
_as_spacing(h::Unitful.Length) = ConstantSpacing(h)
_as_spacing(f::Function) = _FunctionSpacing(f)
_as_spacing(x) = throw(
    ArgumentError(
        "expected a length with units such as 0.1u\"m\", an AbstractSpacing, or a function of " *
            "position returning a length; got $(repr(x))"
    )
)

# ----------------------------------------------------------------------------
# Unit-stripped evaluation
# ----------------------------------------------------------------------------
#
# The trees and samplers work on bare numbers in the geometry's length unit.
# `_NumericSpacing` is the only crossing between the two: it labels the query
# point with that unit before calling the spacing and converts the result back
# into it, so a spacing may be written in any unit.

struct _NumericSpacing{S, U <: Unitful.Units}
    spacing::S
    len_unit::U
end

_numeric_spacing(s, len_unit::Unitful.Units) = _NumericSpacing(_as_spacing(s), len_unit)
_numeric_spacing(s::_NumericSpacing, ::Unitful.Units) = s

@inline function _spacing_value(::Type{T}, s::_NumericSpacing, p::SVector{N, T}) where {N, T}
    h = s.spacing(Point((p .* s.len_unit)...))
    h > zero(h) || throw(ArgumentError("spacing must be positive everywhere, got $h at $(p .* s.len_unit)"))
    return T(ustrip(s.len_unit, h))
end

# A spacing that arrives without a geometry is evaluated in metres.
@inline _spacing_value(::Type{T}, s::AbstractSpacing, p::SVector{N, T}) where {N, T} =
    _spacing_value(T, _NumericSpacing(s, Unitful.m), p)

# ----------------------------------------------------------------------------
# Distance-based spacings
# ----------------------------------------------------------------------------

_boundary_points(pts::AbstractVector{<:Point}) = pts
_boundary_points(bnd::PointBoundary) = points(bnd)
_boundary_points(cloud::PointCloud) = points(boundary(cloud))

"Distance to the nearest of a set of boundary points, in O(log n)."
struct _BoundaryDistance{K <: KDTree, U <: Unitful.Units}
    tree::K
    len_unit::U
end

function _BoundaryDistance(boundary)
    pts = _boundary_points(boundary)
    isempty(pts) && throw(ArgumentError("a distance-based spacing needs at least one boundary point"))
    len_unit = unit(lentype(first(pts)))
    return _BoundaryDistance(KDTree(map(p -> _raw_point(p, len_unit), pts)), len_unit)
end

function (d::_BoundaryDistance)(p::Point)
    _, dist = nn(d.tree, _raw_point(p, d.len_unit); parallel = false)
    return dist * d.len_unit
end

"""
    LogLike(boundary, base_size, growth_rate; bulk = nothing) <: AbstractSpacing

Spacing that grows geometrically away from the boundary:
`h(d) = base_size + (growth_rate - 1) * d`, where `d` is the distance to the nearest
boundary point. Successive layers of nodes are then `growth_rate` times farther apart,
and the number of layers grows with the logarithm of the distance they cover.

- `boundary`: a `PointBoundary`, a `PointCloud` (its boundary is used), or a vector of points
- `base_size`: spacing at the boundary
- `growth_rate`: ratio between neighbouring layers, greater than 1 (typically 1.1–1.3)
- `bulk`: optional upper limit on the spacing
"""
struct LogLike{H <: Unitful.Length, G <: Real, B, D <: _BoundaryDistance} <: AbstractSpacing
    base_size::H
    growth_rate::G
    bulk::B
    distance::D
end

function LogLike(
        boundary, base_size::Unitful.Length, growth_rate::Real;
        bulk::Union{Nothing, Unitful.Length} = nothing,
    )
    _check_positive("base_size", base_size)
    growth_rate > 1 || throw(ArgumentError("growth_rate must be greater than 1, got $growth_rate"))
    isnothing(bulk) || bulk >= base_size ||
        throw(ArgumentError("bulk ($bulk) must be at least base_size ($base_size)"))
    return LogLike(base_size, growth_rate, bulk, _BoundaryDistance(boundary))
end

function (s::LogLike)(p::Point)
    h = s.base_size + (s.growth_rate - 1) * s.distance(p)
    return isnothing(s.bulk) ? h : min(h, s.bulk)
end
minimum_spacing(s::LogLike) = s.base_size

"""
    BoundaryLayerSpacing(boundary; at_wall, bulk, layer_thickness) <: AbstractSpacing

Smooth transition from fine spacing at the boundary to coarse spacing in the bulk.

- `boundary`: a `PointBoundary`, a `PointCloud` (its boundary is used), or a vector of points
- `at_wall`: spacing at the boundary
- `bulk`: spacing far from the boundary
- `layer_thickness`: distance `δ` over which 95% of the transition happens

# Example
```julia
# Fine 0.5m spacing at walls, coarse 10m in bulk, 8m boundary layer
spacing = BoundaryLayerSpacing(boundary; at_wall = 0.5m, bulk = 10m, layer_thickness = 8m)
```

The transition is a sigmoid `σ(d) = 1 / (1 + exp(-(d - δ/2) / (δ/6)))`, rescaled so that the
spacing is exactly `at_wall` at `d = 0` and tends to `bulk`.
"""
struct BoundaryLayerSpacing{H <: Unitful.Length, L <: Unitful.Length, D <: _BoundaryDistance} <: AbstractSpacing
    at_wall::H
    bulk::H
    layer_thickness::L
    distance::D
end

function BoundaryLayerSpacing(
        boundary; at_wall::Unitful.Length, bulk::Unitful.Length, layer_thickness::Unitful.Length,
    )
    _check_positive("at_wall", at_wall)
    _check_positive("bulk", bulk)
    _check_positive("layer_thickness", layer_thickness)
    return BoundaryLayerSpacing(promote(at_wall, bulk)..., layer_thickness, _BoundaryDistance(boundary))
end

function (s::BoundaryLayerSpacing)(p::Point)
    # Distance in layer thicknesses, so the sigmoid is unit-free.
    t = Unitful.NoUnits(s.distance(p) / s.layer_thickness)
    σ = inv(1 + exp(3 - 6t))
    σ0 = inv(1 + exp(oftype(t, 3)))
    return s.at_wall + (s.bulk - s.at_wall) * ((σ - σ0) / (1 - σ0))
end
minimum_spacing(s::BoundaryLayerSpacing) = min(s.at_wall, s.bulk)
