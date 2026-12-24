# ============================================================================
# Bridson graded Poisson-disk sampling
# ============================================================================
#
# Global advancing-front Poisson-disk sampling (Bridson 2007), graded to the
# spacing function h(x). Separation is enforced through one background bucket
# grid spanning the whole domain; sampling each tree leaf on its own would leave
# points on either side of a leaf face arbitrarily close. The grid cell size is h_min/√3 so that, at constant spacing, a cell
# holds at most one accepted point; buckets are linked lists because boundary
# seeds may be mutually closer than h (only candidates are tested, never the
# seeds against each other).

struct _BridsonGrid{N, T <: Real}
    gmin::SVector{N, T}
    cell::T
    dims::NTuple{N, Int}
    head::Vector{Int32}  # per-cell index of the most recent point, 0 = empty
    nxt::Vector{Int32}   # per-point link to the previous point in its cell
end

function _BridsonGrid(gmin::SVector{N, T}, gmax::SVector{N, T}, h_min::T) where {N, T}
    cell = h_min / sqrt(T(N))
    extent = gmax - gmin
    # Memory guard: coarsen the grid if the domain is huge relative to h_min.
    # Correctness is unaffected (buckets hold multiple points); only the
    # neighbor scan gets slightly wider.
    max_cells = 1 << 27
    n_est = prod(max(ceil(x / cell), 1.0) for x in extent)
    if n_est > max_cells
        cell *= T((n_est / max_cells)^(1 / N))
    end
    dims = ntuple(d -> max(ceil(Int, extent[d] / cell), 1), N)
    return _BridsonGrid{N, T}(gmin, cell, dims, zeros(Int32, prod(dims)), Int32[])
end

@inline function _grid_cell(g::_BridsonGrid{N, T}, p::SVector{N, T}) where {N, T}
    return ntuple(N) do d
        clamp(floor(Int, (p[d] - g.gmin[d]) / g.cell) + 1, 1, g.dims[d])
    end
end

@inline function _grid_lin(g::_BridsonGrid{N}, cell::NTuple{N, Int}) where {N}
    l = cell[N] - 1
    for d in (N - 1):-1:1
        l = l * g.dims[d] + (cell[d] - 1)
    end
    return l + 1
end

"""
    _grid_insert!(grid, p)

Insert the point with the next sequential index into its bucket. Points must be
inserted in index order (1, 2, …) — the link vector grows by one per call.
"""
function _grid_insert!(g::_BridsonGrid{N, T}, p::SVector{N, T}) where {N, T}
    l = _grid_lin(g, _grid_cell(g, p))
    push!(g.nxt, g.head[l])
    g.head[l] = Int32(length(g.nxt))
    return nothing
end

"Buckets of the grid that a ball of radius `r` around `c` can reach."
@inline function _cells_within(g::_BridsonGrid{N, T}, c::SVector{N, T}, r::T) where {N, T}
    lo = _grid_cell(g, c .- r)
    hi = _grid_cell(g, c .+ r)
    return CartesianIndices(ntuple(d -> lo[d]:hi[d], Val(N)))
end

"`true` when no point of the grid is closer than `r` to `c`."
function _is_clear(
        g::_BridsonGrid{N, T}, pts::Vector{SVector{N, T}}, c::SVector{N, T}, r::T
    ) where {N, T}
    @inbounds for ci in _cells_within(g, c, r)
        idx = g.head[_grid_lin(g, Tuple(ci))]
        while idx != 0
            sum(abs2, c - pts[idx]) < r * r && return false
            idx = g.nxt[idx]
        end
    end
    return true
end

"""
    _bridson_separated(grid, pts, rs, c, r_c) -> Bool

`true` when candidate `c` (local disk radius `r_c`) is at least `min(r_c, r_q)`
away from every accepted point `q`. Any rejecting point lies within `r_c` of
`c`, so scanning buckets within `r_c` suffices.
"""
function _bridson_separated(
        g::_BridsonGrid{N, T}, pts::Vector{SVector{N, T}}, rs::Vector{T},
        c::SVector{N, T}, r_c::T,
    ) where {N, T}
    @inbounds for ci in _cells_within(g, c, r_c)
        idx = g.head[_grid_lin(g, Tuple(ci))]
        while idx != 0
            r = min(r_c, rs[idx])
            sum(abs2, c - pts[idx]) < r * r && return false
            idx = g.nxt[idx]
        end
    end
    return true
end

"""
    _leaf_class(c, node_tree, classification, geometry) -> Int8

Class of the node-tree leaf holding a Bridson candidate; exterior outside the geometry's
bounding box.
"""
@inline function _leaf_class(c::SVector, node_tree, classification, geometry)
    gmin, gmax = domain_bounds(geometry)
    (any(c .<= gmin) || any(c .>= gmax)) && return LEAF_EXTERIOR
    return classification[find_leaf(node_tree, c)]
end

"Exact domain test, needed only in boundary leaves: the other classes are decided."
@inline _is_inside_leaf(c, class, geometry) =
    class == LEAF_INTERIOR || (class == LEAF_BOUNDARY && isinside(c, geometry))

"""
    _non_exterior_leaves(node_tree, classification) -> Vector{Int}

Indices of every leaf that is not classified `LEAF_EXTERIOR` (interior +
boundary). The shared leaf set behind the spacing-integral helpers below.
"""
function _non_exterior_leaves(node_tree, classification)
    leaves = Int[]
    for idx in 1:node_tree.num_boxes[]
        is_leaf(node_tree, idx) || continue
        classification[idx] == LEAF_EXTERIOR && continue
        push!(leaves, idx)
    end
    return leaves
end

"""
    _bridson_h_min(node_tree, classification, spacing, seed_spacings) -> T

Smallest spacing over the non-exterior leaf centers and the seeds — sets the background grid
resolution. Seeds count because a graded spacing is finest at the wall, which no leaf center
touches.
"""
function _bridson_h_min(
        node_tree::SpatialTree{<:Any, <:Any, T}, classification, spacing, seed_spacings
    ) where {T}
    leaves = _non_exterior_leaves(node_tree, classification)
    isempty(leaves) && throw(
        ArgumentError(
            "no part of the domain is inside the boundary — check that the boundary is closed " *
                "and its normals point outward"
        )
    )
    h_min = tmapreduce(idx -> _spacing_value(T, spacing, box_center(node_tree, idx)), min, leaves)
    return minimum(seed_spacings; init = h_min)
end

"""
    _expected_points(node_tree, classification, spacing) -> Int

Number of points `∫ 1/h(x)ᴺ dx` that a fill at spacing `h` holds, from one sample per leaf.
Used only to reserve memory: with strong grading the leaf centers miss the finest spacing, and
the estimate can be several times too low.
"""
function _expected_points(
        node_tree::SpatialTree{N, <:Any, T}, classification, spacing
    ) where {N, T}
    leaves = _non_exterior_leaves(node_tree, classification)
    isempty(leaves) && return 0
    integral = tmapreduce(+, leaves) do idx
        (box_size(node_tree, idx) / _spacing_value(T, spacing, box_center(node_tree, idx)))^N
    end
    return ceil(Int, min(integral, T(1.0e7)))
end

"""
    _generate_bridson(node_tree, classification, geometry, spacing, seeds,
                      max_points; factor=0.75, k_attempts=30, rng)
        -> Vector{SVector{N,T}}

Graded Bridson Poisson-disk sampling of the domain volume with disk radius
`factor · h(x)` (see the `Orthtree` docstring for the choice of `factor`).
`seeds` (boundary points) initialize the advancing front and occupy the
background grid so volume points keep their distance from the wall, but are
not returned. The front runs until saturation, or until `max_points` volume
points exist when a cap is given; truncation warns because it leaves the far
side of the front unfilled.
"""
function _generate_bridson(
        node_tree, classification, geometry, spacing,
        seeds::Vector{SVector{N, T}}, max_points::Union{Integer, Nothing} = nothing;
        factor::Real = 0.75,
        k_attempts::Int = 30,
        rng::AbstractRNG = default_rng(),
    ) where {N, T <: Real}
    f = T(factor)
    cap = @something(max_points, typemax(Int))
    seed_spacings = map(p -> _spacing_value(T, spacing, p), seeds)
    r_min = f * _bridson_h_min(node_tree, classification, spacing, seed_spacings)
    gmin, gmax = domain_bounds(geometry)
    grid = _BridsonGrid(gmin, gmax, r_min)

    pts = copy(seeds)
    rs = f .* seed_spacings
    n_expected = min(cap, _expected_points(node_tree, classification, spacing))
    sizehint!(pts, length(seeds) + n_expected)
    sizehint!(rs, length(seeds) + n_expected)
    foreach(p -> _grid_insert!(grid, p), pts)
    active = collect(1:length(pts))
    n_seeds = length(seeds)

    # Boundary-free start: seed the front from the first valid leaf center
    # (interior leaves first — they need no isinside check).
    if isempty(active)
        for want_interior in (true, false), leaf_idx in all_leaves(node_tree)
            cls = classification[leaf_idx]
            (want_interior ? cls == LEAF_INTERIOR : cls == LEAF_BOUNDARY) || continue
            c = box_center(node_tree, leaf_idx)
            _is_inside_leaf(c, cls, geometry) || continue
            push!(pts, c)
            push!(rs, f * _spacing_value(T, spacing, c))
            _grid_insert!(grid, c)
            push!(active, length(pts))
            break
        end
        isempty(active) && return SVector{N, T}[]
    end

    n_generated = length(pts) - n_seeds
    while !isempty(active) && n_generated < cap
        ai = rand(rng, 1:length(active))
        a = active[ai]
        found = false
        for _ in 1:k_attempts
            ρ = rs[a] * (1 + rand(rng, T))
            d = randn(rng, SVector{N, T})
            c = pts[a] + ρ * (d / norm(d))
            # Cheapest test first; most candidates fail the separation test, and the exact
            # inside test costs a nearest-triangle search.
            class = _leaf_class(c, node_tree, classification, geometry)
            class == LEAF_EXTERIOR && continue
            r_c = f * _spacing_value(T, spacing, c)
            _bridson_separated(grid, pts, rs, c, r_c) || continue
            _is_inside_leaf(c, class, geometry) || continue
            push!(pts, c)
            push!(rs, r_c)
            _grid_insert!(grid, c)
            push!(active, length(pts))
            n_generated += 1
            found = true
            n_generated >= cap && break
        end
        if !found
            active[ai] = active[end]
            pop!(active)
        end
    end

    if n_generated >= cap && !isempty(active)
        # The cap aborts the sweep with unprocessed entries still in `active`,
        # so a non-empty front alone cannot distinguish "cap == saturation
        # count" (benign: scattered single-dart holes at most) from a genuine
        # truncation that leaves uncovered volume. Probe with a bounded burst
        # of extra darts (nothing inserted): any acceptable candidate proves
        # room remains and the warning is real.
        truncated = false
        for _ in 1:200
            a = active[rand(rng, 1:length(active))]
            ρ = rs[a] * (1 + rand(rng, T))
            d = randn(rng, SVector{N, T})
            c = pts[a] + ρ * (d / norm(d))
            class = _leaf_class(c, node_tree, classification, geometry)
            class == LEAF_EXTERIOR && continue
            r_c = f * _spacing_value(T, spacing, c)
            _bridson_separated(grid, pts, rs, c, r_c) || continue
            _is_inside_leaf(c, class, geometry) || continue
            truncated = true
            break
        end
        truncated &&
            @warn "Bridson front truncated by max_points before saturation — parts of the domain may be unfilled" max_points
    end

    return pts[(n_seeds + 1):end]
end
