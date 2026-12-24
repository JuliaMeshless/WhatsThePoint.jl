# ============================================================================
# Gradient-limited (Lipschitz) spacing  —  steep-but-smooth grading
# ============================================================================
#
# A raw spacing field h₀(x) can vary faster than a meshless stencil tolerates.
# The gradient limiter replaces it with its g-Lipschitz envelope
#   h(x) = minᵧ ( h₀(y) + g·‖x − y‖ ),
# the steepest field ≤ h₀ that grows no faster than g per unit length. The
# field is computed on the node-tree leaves (one value per leaf centre) by a
# multi-source min-plus relaxation over a k-NN graph of the centres (Bellman-
# style Jacobi sweeps; each sweep propagates fineness one hop, monotone and
# bounded below, so it converges). The sampler then reads the limited field by
# leaf lookup (`_LeafSpacing`), so the delivered density grades smoothly.

"""
    _leaf_spacing_field(::Type{T}, node_tree, leaves, spacing) -> Vector{T}

Box-indexed vector of the finest prescribed spacing at each leaf's centre and corners
(zero for non-leaf / exterior boxes). Parallel over leaves.
"""
function _leaf_spacing_field(::Type{T}, node_tree, leaves, spacing) where {T}
    field = zeros(T, node_tree.num_boxes[])
    vals = tmap(leaves) do idx
        _finest_spacing(T, spacing, node_tree, idx)
    end
    @inbounds for (i, idx) in enumerate(leaves)
        field[idx] = vals[i]
    end
    return field
end

"""
    _gradient_limit_field(node_tree, leaves, h0_field, g; k, tol, max_sweeps)
        -> Vector{T}

Box-indexed g-Lipschitz envelope of `h0_field`, restricted to `leaves`.
Multi-source min-plus relaxation over a k-NN graph of leaf centres: every leaf
is a source carrying its own `h₀`, and `h[i] ← min(h[i], min_j h[j] + g·dᵢⱼ)`
is swept to a fixpoint. The k-NN edges approximate Euclidean distance through
multi-hop paths, so the result converges to the Euclidean envelope as the leaf
sampling refines. Propagation crosses only the leaf graph, so thin exterior
gaps between interior regions are bridged only if their centres are k-NN close
(acceptable; a geodesic limiter would be exact but is not needed here).
"""
function _gradient_limit_field(
        node_tree, leaves, h0_field::Vector{T}, g::T;
        k::Int = 12, tol::Real = 1.0e-3, max_sweeps::Int = 2000,
    ) where {T}
    n = length(leaves)
    n == 0 && return h0_field
    centers = [box_center(node_tree, idx) for idx in leaves]
    kk = min(k, n)
    tree = KDTree(centers)
    idxs, dists = knn(tree, centers, kk)

    # Double-buffered: `h`/`hnew` are mutated in place and never rebound, so the
    # `tmap!` closure's capture of `h` is not boxed (a rebound capture trips
    # OhMyThreads' boxed-capture guard under multithreading).
    h = T[h0_field[idx] for idx in leaves]   # local-indexed working copy
    hnew = similar(h)
    for _ in 1:max_sweeps
        tmap!(hnew, 1:n) do a
            hi = h[a]
            nbr, dd = idxs[a], dists[a]
            @inbounds for t in eachindex(nbr)
                cand = h[nbr[t]] + g * dd[t]
                cand < hi && (hi = cand)
            end
            hi
        end
        maxrel = zero(T)
        @inbounds for a in 1:n
            rel = abs(hnew[a] - h[a]) / h[a]
            rel > maxrel && (maxrel = rel)
        end
        copyto!(h, hnew)
        maxrel < tol && break
    end

    out = copy(h0_field)
    @inbounds for a in 1:n
        out[leaves[a]] = h[a]
    end
    return out
end

"""
    _LeafSpacing(node_tree, field, prescribed)

Spacing that reads a precomputed per-leaf field (the gradient-limited envelope)
by `find_leaf` lookup. One value per leaf is coarser than the prescribed spacing in
parts of the leaf, so the finer of the two is returned.
Like `_NumericSpacing`, it answers `_spacing_value` in bare numbers.
"""
struct _LeafSpacing{T, NT, S}
    node_tree::NT
    field::Vector{T}
    prescribed::S
end

@inline function _spacing_value(::Type{T}, s::_LeafSpacing, c::SVector{N, T}) where {N, T}
    h = _spacing_value(T, s.prescribed, c)
    leaf = find_leaf(s.node_tree, c)
    # Exterior leaves hold 0: the limiter does not cover them.
    limited = checkbounds(Bool, s.field, leaf) ? s.field[leaf] : zero(T)
    return limited > 0 ? min(limited, h) : h
end

"""
    _apply_gradient_limit(node_tree, classification, spacing, geometry; max_growth, alpha, min_ratio)
        -> (node_tree, classification, spacing_used)

Gradient-limit the spacing on the node-tree leaves with `max_growth`, and
refine any leaf the limited field now out-resolves (`box_size > alpha·h`),
re-limiting to a fixpoint. Returns the (possibly further-subdivided) tree, the
refreshed classification, and a `_LeafSpacing` that serves the limited field.
A no-op tree-wise when `h₀` is already `g`-smooth.
"""
function _apply_gradient_limit(
        node_tree::SpatialTree{<:Any, <:Any, T}, classification, spacing, geometry;
        max_growth, alpha, min_ratio,
    ) where {T}
    g = T(max_growth)
    leaves0 = _non_exterior_leaves(node_tree, classification)
    isempty(leaves0) && return node_tree, classification, spacing
    bbox_min, bbox_max = bounding_box(geometry_tree(geometry))
    diagonal = norm(bbox_max - bbox_min)
    criterion = SpacingCriterion(spacing, diagonal; alpha, min_ratio)

    local h_field
    max_rounds = 12
    for round in 1:max_rounds
        leaves = _non_exterior_leaves(node_tree, classification)
        h0_field = _leaf_spacing_field(T, node_tree, leaves, spacing)
        h_field = _gradient_limit_field(node_tree, leaves, h0_field, g)

        violators = Int[]
        for idx in leaves
            if box_size(node_tree, idx) > alpha * h_field[idx] &&
                    can_subdivide(criterion, node_tree, idx)
                push!(violators, idx)
            end
        end
        isempty(violators) && break

        # Never subdivide on the last round: h_field is sized for the current
        # tree, and leaves created after it was computed would fall through
        # _LeafSpacing's lookup to the raw (unsmoothed) spacing.
        if round == max_rounds
            @warn "Gradient limiter refinement did not reach a fixpoint — the delivered field is g-Lipschitz but some leaves stay coarser than alpha·h" max_rounds n_violators = length(violators)
            break
        end

        for idx in violators
            subdivide!(node_tree, idx)
        end
        balance_octree!(node_tree, criterion)
        classification = classify_node_octree(node_tree, geometry)
    end

    return node_tree, classification, _LeafSpacing(node_tree, h_field, spacing)
end
