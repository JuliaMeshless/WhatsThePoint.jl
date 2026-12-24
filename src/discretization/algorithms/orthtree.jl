"""
    Orthtree <: AbstractNodeGenerationAlgorithm

Spacing-driven volume discretization algorithm.

**Note:** This is not solution-adaptive (AMR). Refinement is determined a priori
by a prescribed spacing function, not by computed solution features.

!!! note
    `Orthtree` is a **discretization algorithm** that generates volume fill points.
    [`TriangleOctree`](@ref) is a separate **spatial data structure** used internally
    for mesh geometry queries. They serve different purposes.

# Algorithm
Uses two trees internally (octrees in 3D, quadtrees in 2D):
- **Geometry index**: [`TriangleOctree`](@ref) (3D) / [`SegmentQuadtree`](@ref) (2D) — captures geometry (surfaces, curvature)
- **Node tree**: Spacing-driven subdivision where `h_box ≤ alpha * h_spacing(x)`

Points come from a single global advancing-front Poisson-disk pass (Bridson 2007),
graded to `h(x)` and seeded from the boundary points: every generated point keeps
a distance of at least `min(rᵢ, rⱼ)` with `r = bridson_factor · h(x)` from every
other point — including the boundary — *by construction*. The front stops by
itself once the domain is saturated. `max_points` is an optional cap; if it cuts
the front off before saturation, parts of the domain stay unfilled and a warning
is emitted.

# Key Parameters
- `min_ratio`: Geometry-index resolution (default: auto from geometry complexity)
- `node_min_ratio`: Node tree resolution (default: from the finest spacing being filled)
- `alpha`: Subdivision aggressiveness, `h_box ≤ alpha * h_spacing` (default: 2.0, use 1.0 for fine boundary layers)
- `bridson_factor`: Poisson-disk radius relative to `h(x)` (default: 0.75)
- `max_growth`: Lipschitz cap on the spacing gradient `|∇h|` (default: `0.0` = off).
  When `> 0`, the prescribed spacing is gradient-limited so neighbouring points
  differ in spacing by no more than this rate — steep variations stay sharp
  where the geometry forces them but transition *smoothly*, which RBF-FD
  stencils need. `0.1`–`0.2` matches CFD boundary-layer growth ratios of
  1.1–1.2. See "Gradient-limited spacing" below.

# Gradient-limited spacing (`max_growth`)
A raw spacing function may vary faster than a meshless stencil can tolerate: two
adjacent points with very different target spacings give an asymmetric,
ill-conditioned neighbourhood. With `max_growth = g > 0` the algorithm replaces
the prescribed field `h₀(x)` with its `g`-Lipschitz envelope
`h(x) = minᵧ (h₀(y) + g·‖x − y‖)` — the steepest field that is everywhere ≤ `h₀`
and grows no faster than `g`. The limiter runs on the node-tree leaves (a
multi-source min-plus relaxation over a k-NN graph of leaf centres) and, because
limiting can make the field *finer* than `h₀` in a transition band, it then
**refines** any leaf the new field out-resolves and re-limits, to a fixpoint.
The sampler, the grid resolution, and the point-count estimate all then read the
limited field, so the delivered point distribution grades smoothly. The limiter
is a no-op (no refinement) when `h₀` is already `g`-smooth.

# Packing density
A saturated graded front packs ≈ 0.46–0.52 points per `r³` (k = 30 attempts;
≈ 1.09/h³ on a convex box, ≈ 1.22/h³ on the non-convex Stanford bunny). At the
0.75 default that is ≈ 1.1–1.2× the prescribed `1/h³` density. Use `1.0` for
strict `d_NN ≥ h` Poisson-disk sampling, which gives ≈ 50% fewer points than
`1/h³`.

# Examples
```julia
# Automatic (recommended)
alg = Orthtree(mesh)
cloud = discretize(boundary, spacing; alg)

# Manual geometry resolution
alg = Orthtree(mesh; min_ratio=1e-3, alpha=1.0)

# 2D: closed loop(s) of ordered boundary points (SegmentQuadtree inside)
bnd = PointBoundary(loop_points)
alg = Orthtree(bnd)
cloud = discretize(bnd, spacing; alg)
```
"""
struct Orthtree{M <: Manifold, T <: Real, G <: AbstractGeometryIndex{M}} <: AbstractNodeGenerationAlgorithm
    geometry::G  # TriangleOctree{T} (3D) or SegmentQuadtree{T} (2D)
    alpha::T
    node_min_ratio::Union{Nothing, T}  # `nothing`: sized from the spacing being filled
    bridson_factor::T
    max_growth::T
end

function Orthtree(
        geometry::AbstractGeometryIndex{M};
        node_min_ratio::Union{Nothing, Real} = nothing,
        alpha::Real = 2,
        bridson_factor::Real = 0.75,
        max_growth::Real = 0,
    ) where {M}
    alpha > 0 || throw(ArgumentError("alpha must be positive"))
    bridson_factor > 0 || throw(ArgumentError("bridson_factor must be positive"))
    max_growth >= 0 || throw(ArgumentError("max_growth must be ≥ 0 (0 disables the limiter)"))
    isnothing(node_min_ratio) || node_min_ratio > 0 || throw(ArgumentError("node_min_ratio must be positive"))
    T = eltype(first(domain_bounds(geometry)))
    return Orthtree{M, T, typeof(geometry)}(
        geometry,
        alpha,
        node_min_ratio,
        bridson_factor,
        max_growth,
    )
end

function Orthtree(
        mesh::SimpleMesh{M, C};
        min_ratio::Real = _auto_min_ratio(CoordRefSystems.mactype(C), Meshes.nelements(mesh), 3),
        tolerance_relative::Real = 1.0e-6,
        verify_orientation::Bool = true,
        kwargs...,
    ) where {M, C}
    return Orthtree(
        TriangleOctree(mesh; tolerance_relative, min_ratio, classify_leaves = true, verify_orientation);
        kwargs...,
    )
end

"""
    Orthtree(bnd::PointBoundary{𝔼{2}}; kwargs...)

Build the spacing-driven discretization algorithm over a 2D boundary — the
[`SegmentQuadtree`](@ref) counterpart of `Orthtree(mesh)`. The surfaces of `bnd`
must form closed loops of points ordered around the loop (any orientation);
multiple loops describe multiply-connected domains (outer boundary plus
holes). Same keywords as the 3D constructor, minus `verify_orientation`
(loop orientation is normalized during construction).
"""
function Orthtree(
        bnd::PointBoundary{𝔼{2}, C};
        min_ratio::Real = _auto_min_ratio(CoordRefSystems.mactype(C), length(bnd), 2),
        tolerance_relative::Real = 1.0e-6,
        kwargs...,
    ) where {C}
    return Orthtree(
        SegmentQuadtree(bnd; tolerance_relative, min_ratio, classify_leaves = true); kwargs...
    )
end

# ============================================================================
# Discretization
# ============================================================================

function fill_volume(
        cloud::PointCloud{M, C},
        spacing::AbstractSpacing,
        alg::Orthtree{M, T};
        max_points::Union{Integer, Nothing} = nothing,
        rng::AbstractRNG = default_rng(),
    ) where {M <: Manifold, C, T}
    # Unit of the bare numbers below, re-attached at the exit.
    lu = Unitful.unit(lentype(C))
    geometry = alg.geometry
    _check_same_unit(geometry, lu)
    seeds = map(p -> _extract_vertex(T, p, lu), points(boundary(cloud)))

    # The clamp must precede the node tree, whose resolution follows the spacing.
    spacing = _guard_coarse_spacing(spacing, geometry, alg.bridson_factor)
    min_ratio = @something(alg.node_min_ratio, _node_min_ratio(T, spacing, geometry, seeds, alg.alpha))
    h = _numeric_spacing(spacing, lu)

    node_tree = build_node_octree(geometry, h, alg.alpha, min_ratio)
    classification = classify_node_octree(node_tree, geometry)
    @debug "Built node tree" leaves = length(all_leaves(node_tree))

    if alg.max_growth > 0
        node_tree, classification, h = _apply_gradient_limit(
            node_tree, classification, h, geometry;
            alg.max_growth, alg.alpha, min_ratio,
        )
        @debug "Gradient-limited the spacing" leaves = length(all_leaves(node_tree))
    end

    volume_points = _generate_bridson(
        node_tree, classification, geometry, h, seeds, max_points; factor = alg.bridson_factor, rng,
    )
    @debug "Filled the volume" seeds = length(seeds) points = length(volume_points)
    return PointVolume(_points_with_unit(volume_points, lu))
end

"""
    _node_min_ratio(T, spacing, geometry, seeds, alpha) -> T

Smallest node box, relative to the domain, needed to resolve the finest spacing: `h_min / alpha`.
A spacing that does not define `minimum_spacing` is sampled on the boundary and on a coarse
interior grid.
"""
function _node_min_ratio(::Type{T}, spacing, geometry, seeds, alpha) where {T}
    lu = len_unit(geometry)
    lo, hi = domain_bounds(geometry)
    declared = minimum_spacing(spacing)
    h_min = if isnothing(declared)
        h = _numeric_spacing(spacing, lu)
        minimum(p -> _spacing_value(T, h, p), seeds; init = _probe_min_spacing(h, lo, hi))
    else
        T(ustrip(lu, declared))
    end
    return h_min / T(alpha) / maximum(hi - lo)
end

# ============================================================================
# Helper functions
# ============================================================================

"Spatial dimension of a Euclidean manifold type (`𝔼{2}` → 2, `𝔼{3}` → 3)."
@inline _manifold_dim(::Type{𝔼{Dim}}) where {Dim} = Dim

"""
    _points_with_unit(raw, len_unit)

Rebuild `Point`s from unit-stripped magnitudes, re-attaching the unit that was
stripped on entry. `Point(pt...)` on bare numbers is *not* unit-agnostic —
`Cartesian` attaches metres unconditionally — so a boundary in any other unit
would exit numerically-in-its-own-unit but typed as metres, and `PointCloud`
assembly would either throw on the CRS mismatch or mix coordinates 1000× apart.
"""
@inline _points_with_unit(raw::AbstractVector{<:SVector}, len_unit::Unitful.Units) =
    [Point((pt .* len_unit)...) for pt in raw]

"""
    _check_same_unit(geometry, len_unit)

Throw unless a geometry index stores its coordinates in the cloud's length unit.
"""
function _check_same_unit(geometry::AbstractGeometryIndex, lu::Unitful.Units)
    len_unit(geometry) == lu || throw(
        ArgumentError(
            "the geometry index is in $(len_unit(geometry)) but the points are in $lu — " *
                "import the mesh and the boundary with the same unit"
        )
    )
    return nothing
end

"""
    _auto_min_ratio(::Type{T}, n, dim) where {T}

Default geometry tree resolution from the element count: `1 / (4 * n^(1/dim))`
— `n^(1/3)` for triangle meshes in 3D, `n^(1/2)` for segment loops in 2D. The
3D exponent applied to a many-segment 2D boundary floors subdivision far too
coarsely, degrading leaf queries toward per-leaf linear scans.

Factor of 4 (vs. 2) ensures accurate geometry in high-curvature regions.
Override with explicit `min_ratio` parameter if needed.
"""
function _auto_min_ratio(::Type{T}, n::Int, dim::Int) where {T}
    # Factor of 4 (rather than 2) for 2× finer subdivision
    # This ensures accurate geometry representation in high-curvature regions
    return inv(T(4) * T(n)^inv(T(dim)))
end
