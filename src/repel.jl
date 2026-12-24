# ======================================================================
# Public API
# ======================================================================

"""
    repel(cloud::PointCloud, spacing; kwargs...) -> PointCloud

Optimize the point distribution via node repulsion. Only volume
points move; boundary points form a fixed wall. Points pushed outside the
domain are discarded (`isinside` filter). Returns a new cloud with `NoTopology`.

Each iteration rebuilds the k-NN graph from the *current* positions, computes
the repel force on every point, and moves it by the adaptive step
`α_i·|F_i|` in units of the local spacing, with `α_i = clamp(1/|F_i|, α_min, α)`,
capped at one spacing. Convergence is the largest force `max_i |F_i|`, which
vanishes at equilibrium. Both are dimensionless, so a run does not depend on
the length unit.

# Keywords
- `force_model = ClippedSpacingForce(β)`: force law, any
  [`RepelForceModel`](@ref); the default is repulsive below `r = s` and zero
  beyond, so a cloud that already satisfies the Poisson-disk criterion is
  preserved rather than re-packed. `β = 0.2` feeds the default and is ignored
  when `force_model` is passed explicitly.
- `α = 0.05`, `α_min = α/100`: dimensionless step-size bounds — a point under unit
  force moves `α` of its local spacing per iteration.
- `k = 20`: number of neighbors that act on a point.
- `max_iters = 1000`, `tol = 1e-6`: iteration and convergence limits.
- `cv_target = 0.0`: quality-based stop — end the relaxation once the movable
  points' d_NN/s coefficient of variation drops to this value (read off the
  sweep's nearest-neighbor data, no extra cost). The natural setting is the
  raw quality of the direct generation pipeline (`≈ 0.07` on the cavity):
  relaxing past the quality a re-seed would give is wasted budget. The stop
  returns the configuration the measurement describes (the pre-sweep
  snapshot), so a cloud already at target comes back unchanged. Off when `0`.
- `stall_after = 50`: stop when that same CV has not improved by ≥0.1 % for
  this many consecutive iterations. The force residual of a saturated
  repulsion-only packing plateaus at a nonzero value instead of reaching
  `tol`, so `cv_target`/`stall_after` are the practical stops for the default
  force; CV keeps creeping down for hundreds of iterations, making
  `stall_after` the backstop (on by default so default runs terminate instead
  of burning `max_iters`) and `cv_target` the primary. Pass `0` to disable
  and rely on `tol`/`max_iters` alone.
- `rebuild_every = 1`: iterations between k-NN graph rebuilds (larger = cheaper,
  staler).
- `kick_after = 0`: if the closest pair freezes at the same `r/s` for this many
  iterations (a balanced standoff), kick one point by `0.1·s` in a random
  direction to break the symmetry. Off when `0`; `10`–`20` is reasonable.
- `cull_ratio = 0.0`: after relaxation, drop near-duplicates closer than
  `cull_ratio·spacing` to a kept point. A safety net — a healthy relaxation
  leaves nothing to cull, so a `@warn` is emitted whenever it fires.
- `convergence`: pass an empty float vector (e.g. `Float64[]`) to collect the
  per-iteration force norm; entries are computed in the cloud's machine type
  and convert on insertion.
- `trace`: pass a `NamedTuple[]` to record the closest pair each iteration
  (global boundary-then-volume indices, measured on that iteration's snapshot).
- `rng`: random number generator for kicks and for separating coincident points.
"""
function repel(
        cloud::PointCloud{𝔼{N}, C},
        spacing::SpacingLike;
        β = 0.2,
        force_model::RepelForceModel = ClippedSpacingForce(β),
        α::Real = 0.05,
        α_min::Real = α / 100,
        k = 20,
        max_iters = 1000,
        tol = 1.0e-6,
        rebuild_every::Int = 1,
        cull_ratio::Real = 0.0,
        kick_after::Int = 0,
        stall_after::Int = 50,
        cv_target::Real = 0.0,
        convergence::Union{Nothing, AbstractVector{<:AbstractFloat}} = nothing,
        trace::Union{Nothing, AbstractVector{<:NamedTuple}} = nothing,
        rng::AbstractRNG = default_rng(),
    ) where {N, C <: CRS}
    _check_repel_options(; α, α_min, k, rebuild_every, cull_ratio, kick_after, stall_after, cv_target)
    spacing = _as_spacing(spacing)
    bnd_p = points(boundary(cloud))
    n_bnd = length(bnd_p)
    p = copy(volume(cloud).points)
    p_old = copy(p)
    # Search snapshot: fixed boundary head (the wall) + movable volume tail.
    snap = vcat(bnd_p, p)

    conv = _relax!(
        p, p_old, snap, spacing, force_model, (id, xi, x_proposed) -> x_proposed;
        n_fixed = n_bnd, n_protected = n_bnd,
        α_lo = α_min, α_max = α,
        k, max_iters, tol, rebuild_every, kick_after, stall_after, cv_target, trace, rng,
    )
    isnothing(convergence) || append!(convergence, conv)

    survivors = p[isinside(p, cloud)]
    if cull_ratio > 0 && !isempty(survivors)
        survivors = survivors[_cull(survivors, spacing, cull_ratio)]
    end
    return PointCloud(copy(boundary(cloud)), PointVolume(survivors), NoTopology())
end

"""
    repel(cloud::PointCloud, spacing, octree::TriangleOctree; kwargs...) -> PointCloud

Node repulsion with boundary projection: *all* points move, boundary points are
re-projected onto the mesh surface every iteration, and volume points that
escape the domain bounce back — or stick to the surface (see `deposit_ratio`).
Step size, convergence, and the shared keywords are as in the method without
`octree`.

Every boundary point stays with the surface it belongs to, also when it slides
across an edge; topology is `NoTopology`.

# Additional keywords
- `deposit_ratio = 0.0`: when `> 0`, an escaped volume point is *deposited* —
  projected onto the nearest triangle and converted into a boundary point,
  accepted only if no boundary point already lies within
  `deposit_ratio·spacing` of the landing site. Surface sampling then emerges
  from volume containment instead of the mesh tessellation; the acceptance test
  keeps the deposited density self-limiting (conversion is one-way). Deposited
  points join the surface of the nearest boundary point, with the landing
  triangle's normal and `spacing²` as area.
  `0.5`–`0.7` is reasonable.
- `cull_ratio = 0.0`: as in the volume-only method; here it also targets
  boundary pairs that the deterministic projection parks on a shared
  edge/vertex.
"""
function repel(
        cloud::PointCloud{𝔼{3}, C},
        spacing::SpacingLike,
        octree::TriangleOctree{TO};
        β = 0.2,
        force_model::RepelForceModel = ClippedSpacingForce(β),
        α::Real = 0.05,
        α_min::Real = α / 100,
        k = 20,
        max_iters = 1000,
        tol = 1.0e-6,
        rebuild_every::Int = 1,
        cull_ratio::Real = 0.0,
        kick_after::Int = 0,
        stall_after::Int = 50,
        cv_target::Real = 0.0,
        deposit_ratio::Real = 0.0,
        convergence::Union{Nothing, AbstractVector{<:AbstractFloat}} = nothing,
        trace::Union{Nothing, AbstractVector{<:NamedTuple}} = nothing,
        rng::AbstractRNG = default_rng(),
    ) where {C <: CRS, TO}
    _check_repel_options(; α, α_min, k, rebuild_every, cull_ratio, kick_after, stall_after, cv_target)
    spacing = _as_spacing(spacing)
    deposit_ratio >= 0 || throw(ArgumentError("deposit_ratio must be ≥ 0"))
    all_p = points(cloud)
    npoints = length(all_p)
    n_boundary = length(boundary(cloud))
    p, p_old, snap = copy(all_p), copy(all_p), copy(all_p)

    len_unit = Unitful.unit(lentype(C))
    _check_same_unit(octree, len_unit)
    offset_dist = TO(1.0e-6) * norm(octree.index.bbox_max - octree.index.bbox_min)
    tri_indices = zeros(Int, npoints)
    # Mutable membership: deposition converts volume points into boundary
    # points. Vector{Bool} (not BitVector) — per-slot writes from tmap! tasks
    # are safe.
    is_bnd = [id <= n_boundary for id in 1:npoints]
    escaped = fill(false, npoints)

    constrain = (id, xi, x_proposed) -> _constrain_octree(
        id, xi, x_proposed, is_bnd, escaped, tri_indices, octree, offset_dist, len_unit
    )
    deposit! = deposit_ratio <= 0 ? nothing : (p_cur, tree, iter) -> begin
            n = _deposit_escaped!(
                p_cur, tree, min(k + 1, length(p_cur)), escaped, is_bnd, tri_indices, octree,
                spacing, deposit_ratio, offset_dist, len_unit,
            )
            n > 0 && @debug "Deposited $n escaped point(s) onto the boundary at iteration $iter"
            return nothing
        end

    conv = _relax!(
        p, p_old, snap, spacing, force_model, constrain;
        n_fixed = 0, n_protected = n_boundary,
        α_lo = α_min, α_max = α,
        k, max_iters, tol, rebuild_every, kick_after, stall_after, cv_target,
        trace, deposit!, rng,
    )
    isnothing(convergence) || append!(convergence, conv)

    keep = cull_ratio > 0 ? _cull(p, spacing, cull_ratio) : trues(npoints)
    # The wall rule sends an escaping point back to where it was, so only points
    # that started outside can still be there.
    outside = .!is_bnd .& .!isinside(p, octree)
    if any(outside)
        @warn "Dropped $(count(outside)) volume point(s) that lay outside the mesh from the start"
        keep .&= .!outside
    end
    return _reconstruct_cloud(cloud, p, tri_indices, is_bnd, n_boundary, octree, spacing, keep)
end

function _check_repel_options(; α, α_min, k, rebuild_every, counts_and_ratios...)
    0 < α_min <= α || throw(ArgumentError("need 0 < α_min ≤ α, got α_min = $α_min and α = $α"))
    k >= 1 || throw(ArgumentError("k must be at least 1, got $k"))
    rebuild_every >= 1 || throw(ArgumentError("rebuild_every must be ≥ 1"))
    for (name, value) in pairs(counts_and_ratios)
        value >= 0 || throw(ArgumentError("$name must be ≥ 0 (0 turns it off), got $value"))
    end
    return nothing
end

# ======================================================================
# Core relaxation loop
# ======================================================================

"""
    _relax!(p, p_old, snap, spacing, force_model, constrain; kwargs...) -> Vector{T}

Shared relaxation loop behind both `repel` methods. `p` holds the movable
points (updated in place); `snap` is the search snapshot whose first `n_fixed`
entries are static and whose tail mirrors `p`, refreshed every `rebuild_every`
iterations. `constrain(id, xi, x_proposed)` maps a proposed position to the
final one (identity, or the octree wall rule). `deposit!(p, method, i)`, when
given, runs serially after each sweep. Kick targets prefer indices past
`n_protected`. `cv_target > 0` and `stall_after > 0` add the
quality-based stops: end when the movable points' d_NN/s CV (read off the
sweep's nearest-neighbor data, no extra search) reaches the target, or has
not improved for that many iterations. Returns the force-norm convergence
history `max_i |F_i|` in the points' machine type `T`.
"""
function _relax!(
        p, p_old, snap, spacing, force_model, constrain;
        n_fixed, n_protected, α_lo, α_max, k, max_iters, tol, rebuild_every,
        kick_after, trace, rng, stall_after = 0, cv_target = 0.0, (deposit!) = nothing,
    )
    n_move = length(p)
    kk = min(k + 1, length(snap))  # a point is among its own hits
    len_unit = Unitful.unit(lentype(first(snap)))
    spacings = ustrip.(len_unit, spacing.(snap))
    # Raw-coordinate kd-tree queried via in-place knn! into task-local buffers:
    # the per-query allocations of the generic searchdists path were 66% of the
    # loop's allocations (the tree rebuild itself is only ~3% of its time).
    # Ref so the per-iteration rebuild does not rebind a captured variable
    # (OhMyThreads' tmap! rejects boxed closure captures).
    coords = _raw_point.(snap, len_unit)
    T = eltype(eltype(coords))
    tree_ref = Ref(KDTree(coords))
    # knn! requires the distance buffer eltype to match the tree's own float
    # type, so the buffers must carry the cloud's machine type.
    buffers = TaskLocalValue{Tuple{Vector{Int}, Vector{T}}}(
        () -> (Vector{Int}(undef, kk), Vector{T}(undef, kk))
    )
    # Geometry type is authoritative for the step bounds. Fresh names: a rebind
    # of the captured kwargs would box them inside the sweep closure.
    αT_lo, αT_max = T(α_lo), T(α_max)
    # Force-norm convergence data: at equilibrium forces vanish, so this detects
    # convergence earlier than displacement (which can be small mid-oscillation).
    forces = zeros(T, n_move)
    # Per-point nearest neighbor, recorded during the sweep — gives the closest
    # pair for trace/kick without an extra search.
    nn_dist = fill(typemax(T), n_move)
    nn_id = zeros(Int, n_move)
    # d_NN/s state carries the promoted distance/spacing type so the NamedTuple
    # and CV comparisons stay type-stable across rebinds.
    U = typeof(one(T) / one(eltype(spacings)))
    kick_state = (; pair = (0, 0), rs = typemax(U), count = 0)
    best_cv = typemax(U)
    last_cv_improvement = 0

    # Coincident points are separated from inside the threaded sweep, where a shared
    # generator would be a race; each draws from a stream of its own.

    conv = T[]
    i = 1
    while i <= max_iters
        p_old .= p
        if (i - 1) % rebuild_every == 0
            @views snap[(n_fixed + 1):end] .= p
            @views coords[(n_fixed + 1):end] .= _raw_point.(p, len_unit)
            # For variable spacings the CV monitor and kick magnitude must see
            # the local target at each point's current position, not where it
            # started.
            @views spacings[(n_fixed + 1):end] .= ustrip.(len_unit, spacing.(p))
            tree_ref[] = KDTree(coords)
        end
        direction_seed = rand(rng, UInt64)
        # Jacobi-style sweep: every force is evaluated against the same frozen
        # snapshot.
        tmap!(p, 1:n_move) do id
            xi = p_old[id]
            ids, dists = buffers[]
            knn!(ids, dists, tree_ref[], _raw_point(xi, len_unit), kk)
            s = uconvert(len_unit, spacing(xi))

            # Skip the point's own snapshot entry by index, not by position:
            # on a stale tree (rebuild_every > 1) the moved point is no longer
            # guaranteed to be its own first, zero-distance hit — assuming so
            # would drop a genuine nearest neighbor and repel off a self-ghost.
            self = id + n_fixed
            nn_id[id] = 0
            nn_dist[id] = typemax(T)
            repel_force = zero(_raw_point(xi, len_unit))
            @inbounds for j in 1:kk
                ids[j] == self && continue
                if nn_id[id] == 0
                    nn_id[id] = ids[j]
                    nn_dist[id] = dists[j]
                end
                xj = snap[ids[j]]
                r = dists[j] * len_unit
                # Both points of a pair must see the same separation: scaling by
                # each one's own spacing pushes the coarse point harder than its
                # fine neighbor, and a graded cloud drifts into its coarse region.
                # The finer spacing is also the Poisson-disk criterion.
                s_pair = min(ustrip(s), spacings[ids[j]]) * len_unit
                repel_force += compute_force(force_model, r / s_pair) *
                    _safe_direction(xi, xj, r, (direction_seed, id, j))
            end

            F_norm = norm(repel_force)
            forces[id] = F_norm
            # Adaptive per-point step, capped at one local spacing.
            α_i = clamp(inv(F_norm + oftype(F_norm, 1.0e-30)), αT_lo, αT_max)
            disp = Vec(s * α_i * repel_force)
            d_norm = norm(disp)
            if d_norm > s
                disp = disp * (s / d_norm)
            end
            return constrain(id, xi, xi + disp)
        end
        push!(conv, maximum(forces; init = zero(T)))
        if n_move > 0 && (!isnothing(trace) || kick_after > 0)
            pair = _closest_pair(nn_dist, nn_id, spacings, n_fixed)
            isnothing(trace) || push!(trace, (; iteration = i, pair...))
            if kick_after > 0
                kick_state, kicked = _maybe_kick!(
                    p, pair, kick_state, kick_after, spacings, n_fixed,
                    n_protected, len_unit, rng,
                )
                if kicked != 0
                    # A kick is a move like any other and must respect the wall.
                    p[kicked] = constrain(kicked, p_old[kicked], p[kicked])
                    @debug "Kicked frozen pair at iteration $i"
                end
            end
        end
        if (stall_after > 0 || cv_target > 0) && n_move > 0
            cv = _dnn_cv(nn_dist, spacings, n_fixed)
            if cv_target > 0 && cv <= cv_target
                # The monitor reads the sweep's nn data, which measures the
                # *pre-sweep* snapshot — return that configuration, so a cloud
                # already at target comes back untouched. Must run before
                # deposit!: the sweep and kick mutate only positions (undone
                # here), while deposition also flips is_bnd/tri_indices state
                # that a position revert cannot undo.
                p .= p_old
                @info "Node repel stopped in $i iterations: spacing CV target reached" cv cv_target
                break
            end
            if stall_after > 0
                if cv < best_cv * (1 - 1.0e-3)
                    best_cv = cv
                    last_cv_improvement = i
                elseif i - last_cv_improvement >= stall_after
                    @info "Node repel stopped in $i iterations: spacing CV stalled for $stall_after iterations" cv convergence = conv[end]
                    break
                end
            end
        end
        isnothing(deposit!) || deposit!(p, tree_ref[], i)
        if conv[end] < tol
            @info "Node repel finished in $i iterations" convergence = conv[end]
            break
        end
        i += 1
    end
    if i > max_iters && !isempty(conv)
        @warn "Node repel reached maximum iterations" max_iters convergence = conv[end]
    end
    return conv
end

# ======================================================================
# Per-iteration helpers
# ======================================================================

"""
    _safe_direction(xi, xj, r, key) -> Vec

Unit direction from xj to xi; when `r == 0`, a random unit vector determined by `key`,
avoiding the 0/0 NaN that traps coincident points.
"""
function _safe_direction(xi, xj, r, key)
    if r > zero(r)
        return (xi - xj) / r
    end
    d = randn(Xoshiro(hash(key)), typeof(_raw_point(xi, unit(r))))
    return d / norm(d)
end

"""
    _dnn_cv(nn_dist, spacings, n_fixed) -> Real

Coefficient of variation of `d_NN/s` over the movable points, read off the
sweep's per-point nearest-neighbor data. The quality monitor behind
`stall_after`: it tracks the gate's binding spacing-CV metric for free.
Computed in the promoted distance/spacing type.
"""
function _dnn_cv(nn_dist, spacings, n_fixed)
    n = length(nn_dist)
    U = typeof(one(eltype(nn_dist)) / one(eltype(spacings)))
    s1 = zero(U)
    s2 = zero(U)
    @inbounds for i in 1:n
        u = nn_dist[i] / spacings[i + n_fixed]
        s1 += u
        s2 += u * u
    end
    μ = s1 / n
    return sqrt(max(s2 / n - μ * μ, zero(μ))) / μ
end

"""
    _closest_pair(nn_dist, nn_id, spacings, n_fixed) -> NamedTuple

Closest pair read off the sweep's per-point nearest-neighbor data (no extra
search). Returns `(; r, s, r_over_s, idx_a, idx_b)` in snapshot-global indices.
A frozen `r_over_s` across iterations indicates a balanced standoff; an
oscillating one, an overshoot limit-cycle.
"""
function _closest_pair(nn_dist, nn_id, spacings, n_fixed)
    i = argmin(nn_dist)
    j = nn_id[i]
    ig = i + n_fixed
    r = nn_dist[i]
    s = (spacings[ig] + spacings[j]) / 2
    return (; r, s, r_over_s = r / s, idx_a = min(ig, j), idx_b = max(ig, j))
end

"""
    _maybe_kick!(p, pair, state, kick_after, spacings, n_fixed, n_protected, len_unit, rng)
        -> (state, index of the kicked point in `p`, or 0)

Kick one point of the closest pair by `0.1·s` in a random direction once the
pair has stayed frozen (same indices and `r/s`) for `kick_after` consecutive
iterations. Prefers an index past `n_protected` (a volume point) and always
picks a movable one (past `n_fixed`). `state` is the `(pair, rs, count)` tuple
the caller threads through.
"""
function _maybe_kick!(
        p::AbstractVector, pair::NamedTuple, state::NamedTuple, kick_after::Int,
        spacings::AbstractVector{<:AbstractFloat}, n_fixed::Int, n_protected::Int,
        len_unit, rng::AbstractRNG,
    )
    frozen = (pair.idx_a, pair.idx_b) == state.pair &&
        abs(pair.r_over_s - state.rs) < 1.0e-8
    count = frozen ? state.count + 1 : 1
    if count < kick_after
        return (; pair = (pair.idx_a, pair.idx_b), rs = pair.r_over_s, count), 0
    end

    a, b = pair.idx_a, pair.idx_b
    target = a > n_protected ? a : (b > n_protected ? b : (a > n_fixed ? a : b))
    s = spacings[target]
    d = randn(rng, typeof(_raw_point(p[target - n_fixed], len_unit)))
    p[target - n_fixed] += Vec((s / 10) * (d / norm(d)) * len_unit)
    return (; pair = (a, b), rs = pair.r_over_s, count = 0), target - n_fixed
end

# ======================================================================
# Octree wall handling
# ======================================================================

"""
    _constrain_octree(id, xi, x_proposed, is_bnd, escaped, tri_indices,
                      octree, offset_dist, len_unit) -> Point

Wall rule for one point: boundary points are re-projected onto the mesh
(falling back to projecting their previous position), volume points keep the
proposed position while it stays inside, and escapees revert — flagged in
`escaped` as deposition candidates.
"""
function _constrain_octree(
        id, xi, x_proposed, is_bnd, escaped, tri_indices,
        octree::TriangleOctree{T}, offset_dist, len_unit,
    ) where {T}
    # Geometry queries run at the octree's machine type; results convert back
    # to the point's own machine type before a stored Point is built.
    sv_proposed = _extract_vertex(T, x_proposed, len_unit)
    if is_bnd[id]
        sv, tri_idx = _project_to_boundary(sv_proposed, octree, offset_dist)
        if tri_idx == 0
            sv, tri_idx = _project_to_boundary(
                _extract_vertex(T, xi, len_unit), octree, offset_dist
            )
        end
        tri_indices[id] = tri_idx
        svc = CoordRefSystems.mactype(crs(xi)).(sv)
        return Point(svc[1] * len_unit, svc[2] * len_unit, svc[3] * len_unit)
    end
    isinside(sv_proposed, octree) && return x_proposed
    escaped[id] = true
    return xi
end

"""
    _deposit_escaped!(p, tree, kq, escaped, is_bnd, tri_indices, octree, spacing,
                      deposit_ratio, offset_dist, len_unit) -> n_deposited

One deposition pass: each escaped volume point is projected onto its nearest
triangle and converted to a boundary point, unless another boundary point
already sits within `deposit_ratio·spacing` of the landing site. `tree` is the
sweep's snapshot kd-tree and `kq` the neighbor count to inspect. Serial on
purpose — earlier deposits must be visible to later candidates, because
conversion is one-way and a parallel pass would over-deposit when a whole
layer escapes in one iteration.
"""
function _deposit_escaped!(
        p, tree, kq, escaped, is_bnd, tri_indices,
        octree::TriangleOctree{T},
        spacing, deposit_ratio, offset_dist, len_unit,
    ) where {T}
    n_dep = 0
    isempty(p) && return n_dep
    Tc = CoordRefSystems.mactype(crs(first(p)))
    for id in eachindex(p)
        escaped[id] || continue
        escaped[id] = false
        is_bnd[id] && continue
        site, tri_idx = _project_to_boundary(
            _extract_vertex(T, p[id], len_unit), octree, offset_dist
        )
        tri_idx == 0 && continue
        sitec = Tc.(site)
        site_pt = Point(sitec[1] * len_unit, sitec[2] * len_unit, sitec[3] * len_unit)
        thr = deposit_ratio * ustrip(len_unit, spacing(site_pt))
        ids_near, _ = knn(tree, _raw_point(site_pt, len_unit), kq)
        occupied = any(
            j -> j != id && is_bnd[j] && ustrip(len_unit, norm(p[j] - site_pt)) < thr,
            ids_near,
        )
        occupied && continue
        p[id] = site_pt
        is_bnd[id] = true
        tri_indices[id] = tri_idx
        n_dep += 1
    end
    return n_dep
end

"""
    _project_to_boundary(sv, octree, offset_dist) -> (SVector, tri_idx)

Nearest point on the mesh surface, nudged `offset_dist` inward along the
triangle normal. `tri_idx == 0` means no triangle was found.
"""
function _project_to_boundary(
        sv::SVector{3, <:Real}, octree::TriangleOctree{T}, offset_dist::Real,
    ) where {T}
    # Seam policy: convert a foreign-precision query once at the entry point;
    # the search and projection run strictly in the octree's machine type T.
    p = SVector{3, T}(sv)
    state = NearestTriangleState{T}(p)
    _nearest_triangle_octree!(p, octree.tree, octree.index, 1, state)
    state.closest_idx == 0 && return (p, 0)

    v1, v2, v3 = _get_triangle_vertices(octree.index, state.closest_idx)
    projected = closest_point_on_triangle(p, v1, v2, v3)

    n = octree.index.face[state.closest_idx]
    return (projected - T(offset_dist) * n, state.closest_idx)
end

# ======================================================================
# Post-processing
# ======================================================================

"""
    _cull(pts, spacing, ratio) -> BitVector

Near-duplicate keep-mask plus the defect warning: the cull is a safety net, so
any non-zero removal is surfaced.
"""
function _cull(pts, spacing, ratio)
    keep = _near_duplicate_keep_mask(pts, ustrip.(unit(lentype(first(pts))), spacing.(pts)), ratio)
    n_culled = count(!, keep)
    n_culled > 0 &&
        @warn "Cull removed $n_culled near-duplicate point(s) — repel left defects behind" cull_ratio = ratio
    return keep
end

"""
    _near_duplicate_keep_mask(pts, spacings, ratio) -> BitVector

Greedy, order-preserving keep-mask: drop any point closer than `ratio·spacing`
to a kept, lower-indexed point (so boundary points, indexed first, survive over
volume points). The ball search at the largest cull radius sees *every* point
inside the threshold, so the guarantee holds for clusters of any size.
"""
function _near_duplicate_keep_mask(pts, spacings, ratio)
    n = length(pts)
    keep = trues(n)
    (ratio <= 0 || n < 2) && return keep
    len_unit = Unitful.unit(lentype(first(pts)))
    method = BallSearch(pts, MetricBall(ratio * maximum(spacings) * len_unit))
    @inbounds for i in 1:n
        keep[i] || continue
        thr = ratio * spacings[i]
        for j in search(pts[i], method)
            (j == i || !keep[j]) && continue
            ustrip(norm(pts[j] - pts[i])) < thr && (keep[j] = false)
        end
    end
    return keep
end

"""
    _reconstruct_cloud(cloud, p, tri_indices, is_bnd, n_boundary, octree, spacing, keep)

Rebuild a `PointCloud` after octree repel from the kept points. Boundary points return to the
surfaces they came from; deposited ones (`id > n_boundary`) join the surface of the nearest
original boundary point, with area `spacing²`. Normals are those of the landing triangles.
"""
function _reconstruct_cloud(
        cloud::PointCloud{𝔼{3}, C},
        p::AbstractVector{<:Point{𝔼{3}, C}},
        tri_indices::Vector{Int},
        is_bnd::AbstractVector{Bool},
        n_boundary::Int,
        octree::TriangleOctree,
        spacing,
        keep::AbstractVector{Bool} = trues(length(p)),
    ) where {C <: CRS}
    bnd = boundary(cloud)
    # With a single surface these are its own arrays, not fresh ones.
    normals, areas = copy(normal(bnd)), copy(area(bnd))
    Tc = CoordRefSystems.mactype(C)

    surface_of = reduce(vcat, [fill(i, length(s)) for (i, s) in enumerate(surfaces(bnd))])
    deposited = filter(id -> is_bnd[id] && keep[id], (n_boundary + 1):length(p))
    if !isempty(deposited)
        x = _coordinates(p)
        tree = KDTree(x[1:n_boundary])
        for id in deposited
            push!(surface_of, surface_of[first(nn(tree, x[id]))])
            push!(normals, normals[1])
            push!(areas, spacing(p[id])^2)
        end
    end

    on_boundary = vcat(1:n_boundary, deposited)
    for (slot, id) in enumerate(on_boundary)
        tri_indices[id] > 0 &&
            (normals[slot] = SVector{3, Tc}(octree.index.face[tri_indices[id]]))
    end

    slots = [Int[] for _ in surfaces(bnd)]
    for (slot, id) in enumerate(on_boundary)
        keep[id] && push!(slots[surface_of[slot]], slot)
    end
    new_bnd = _boundary_from(
        name => PointSurface(p[on_boundary[s]], normals[s], areas[s])
            for (name, s) in zip(names(bnd), slots) if !isempty(s)
    )

    new_vol_pts = p[keep .& .!is_bnd]
    new_vol = isempty(new_vol_pts) ? PointVolume{𝔼{3}, C}() : PointVolume(new_vol_pts)
    return PointCloud(new_bnd, new_vol, NoTopology())
end
