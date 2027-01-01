# Layer 1: Spatial Tree (dimension-generic)
#
# `SpatialTree{N,E,T}` is an adaptive 2^N-tree over N-dimensional Cartesian space
# (N=3 octree, N=2 quadtree). Integer (cell, level) coordinates give O(1)
# neighbour arithmetic and 2:1 balance enforcement. It is element- and CRS-blind:
# the whole structure lives in stripped `SVector{N,T}` numeric space.
#
# `const SpatialOctree{E,T} = SpatialTree{3,E,T}` keeps the 3D call sites (and the
# public name) unchanged.

"""
    SubdivisionCriterion

Abstract type for tree subdivision decision logic. Subtypes implement
`should_subdivide(criterion, tree, box_idx)` (subdivide if content/size
demands it) and `can_subdivide(criterion, tree, box_idx)` (physical limits
only — used during balancing).
"""
abstract type SubdivisionCriterion end

#=============================================================================
Core Data Structure
=============================================================================#

"""
    SpatialTree{N,E,T}

Adaptive 2^N-tree over N-d Cartesian space (N=3 octree, N=2 quadtree). Uses a
`(cell, level)` integer coordinate system:
- `cell` are integer coordinates at refinement `level`
- box center = `origin + (2*cell + 1) * (root_size / level) / 2`
- O(1) neighbour calculation from coordinates

Children of a subdivided box are the contiguous block
`first_child .+ (0:2^N-1)` (`first_child == 0` marks a leaf).

INVARIANT: `subdivide!` always allocates the `2^N` children contiguously, and
children are never re-mutated (there is no coarsening). A future merge/coarsen
feature MUST preserve this or replace `first_child` with an explicit child list.

# Type Parameters
- `N`: spatial dimension
- `E`: element type stored per box (e.g. `Int` for triangle IDs)
- `T`: coordinate numeric type (`Float64`, `Float32`)
"""
struct SpatialTree{N, E, T <: Real}
    parent::Vector{Int}
    first_child::Vector{Int}          # 0 = leaf; children are first_child .+ (0:2^N-1)
    cell::Vector{SVector{N, Int}}     # integer coords at `level`
    level::Vector{Int}                # refinement level (root = 1, doubles per subdivide)
    origin::SVector{N, T}
    root_size::T
    element_lists::Vector{Vector{E}}
    num_boxes::Base.RefValue{Int}
    leaf_classification::Vector{Int8} # LEAF_INTERIOR, LEAF_BOUNDARY or LEAF_EXTERIOR per leaf; empty until `classify_leaves!`
end

"3D octree — the historical name and the default 3D specialization."
const SpatialOctree{E, T} = SpatialTree{3, E, T}

@inline n_children(::SpatialTree{N}) where {N} = 1 << N   # 2^N — single source of truth

#=============================================================================
Constructor
=============================================================================#

"""
    SpatialTree{N,E,T}(origin::SVector{N,T}, size::T; initial_capacity=1000)

Create an empty tree with a single root box (cubic, edge length `size`).
"""
function SpatialTree{N, E, T}(
        origin::SVector{N, T},
        size::T;
        initial_capacity = 1000,
    ) where {N, E, T}
    parent = zeros(Int, initial_capacity)
    first_child = zeros(Int, initial_capacity)
    cell = [zero(SVector{N, Int}) for _ in 1:initial_capacity]
    level = ones(Int, initial_capacity)               # root level = 1
    element_lists = [E[] for _ in 1:initial_capacity]

    num_boxes = Ref(1)
    return SpatialTree{N, E, T}(
        parent, first_child, cell, level, origin, size, element_lists, num_boxes, Int8[]
    )
end

#=============================================================================
Child access (replaces the old `children` field)
=============================================================================#

"Range of child indices of `box` (empty range if `box` is a leaf)."
@inline function children(t::SpatialTree, box::Int)
    fc = t.first_child[box]
    return fc == 0 ? (1:0) : (fc:(fc + n_children(t) - 1))
end

#=============================================================================
Box Geometry
=============================================================================#

"""
    box_center(tree, box_idx) -> SVector{N}

`center = origin + (2*cell + 1) * box_size / 2`, `box_size = root_size / level`.
"""
@inline function box_center(t::SpatialTree{N, E, T}, box::Int) where {N, E, T}
    c = t.cell[box]
    h = t.root_size / t.level[box]
    return t.origin + SVector{N, T}(ntuple(d -> (2 * c[d] + 1) * h / 2, N))
end

"""
    box_size(tree, box_idx) -> Real

Edge length of the box: `root_size / level`.
"""
@inline box_size(t::SpatialTree, box::Int) = t.root_size / t.level[box]

"""
    box_bounds(tree, box_idx) -> (min_corner, max_corner)
"""
@inline function box_bounds(t::SpatialTree{N, E, T}, box::Int) where {N, E, T}
    c = t.cell[box]
    h = t.root_size / t.level[box]
    lo = t.origin + SVector{N, T}(ntuple(d -> c[d] * h, N))
    hi = t.origin + SVector{N, T}(ntuple(d -> (c[d] + 1) * h, N))   # not lo + h: must equal the neighbour's lo
    return (lo, hi)
end

#=============================================================================
Tree Structure Queries
=============================================================================#

"""
    is_leaf(tree, box_idx) -> Bool
"""
@inline is_leaf(t::SpatialTree, box::Int) = t.first_child[box] == 0

"""
    has_children(tree, box_idx) -> Bool
"""
@inline has_children(t::SpatialTree, box::Int) = !is_leaf(t, box)

"""
    num_elements(tree) -> Int
"""
function num_elements(t::SpatialTree)
    return sum(i -> length(t.element_lists[i]), 1:t.num_boxes[]; init = 0)
end

"""
    bounding_box(tree) -> (min_corner, max_corner)

Root box bounds.
"""
function bounding_box(t::SpatialTree{N, E, T}) where {N, E, T}
    max_corner = t.origin + SVector{N, T}(ntuple(_ -> t.root_size, N))
    return (t.origin, max_corner)
end

#=============================================================================
Tree Modification
=============================================================================#

"""
    add_box!(tree, cell::SVector{N,Int}, level, parent_idx) -> Int

Append a new leaf box at `(cell, level)`; grows arrays as needed. Returns index.
"""
function add_box!(t::SpatialTree{N, E, T}, cell::SVector{N, Int}, level::Int, parent::Int) where {N, E, T}
    t.num_boxes[] += 1
    box = t.num_boxes[]

    if box > length(t.parent)
        old = length(t.parent)
        newcap = 2 * old
        resize!(t.parent, newcap)
        resize!(t.first_child, newcap)
        @inbounds for i in (old + 1):newcap
            t.first_child[i] = 0
        end
        resize!(t.level, newcap)
        append!(t.cell, [zero(SVector{N, Int}) for _ in 1:(newcap - old)])
        append!(t.element_lists, [E[] for _ in 1:(newcap - old)])
    end

    t.parent[box] = parent
    t.first_child[box] = 0
    t.cell[box] = cell
    t.level[box] = level
    return box
end

"""
    subdivide!(tree, box_idx) -> UnitRange{Int}

Subdivide a leaf into `2^N` children (contiguous block). Returns the child range.
Child `m` (0-based) sits at `2*cell + bits(m)`, where bit `d-1` of `m` is the
offset along axis `d` — generalizing the standard octant ordering.
"""
function subdivide!(t::SpatialTree{N, E, T}, box::Int) where {N, E, T}
    @assert is_leaf(t, box) "Cannot subdivide non-leaf box"
    c = t.cell[box]
    child_level = 2 * t.level[box]
    first = t.num_boxes[] + 1
    for m in 0:(n_children(t) - 1)
        childcell = SVector{N, Int}(ntuple(d -> 2 * c[d] + ((m >> (d - 1)) & 1), N))
        add_box!(t, childcell, child_level, box)
    end
    t.first_child[box] = first
    empty!(t.leaf_classification)   # no longer describes the current leaves
    return first:(first + n_children(t) - 1)
end

#=============================================================================
Point Queries
=============================================================================#

"""
    find_leaf(tree, point::SVector{N}) -> Int

Leaf box containing `point`, O(log n) from root.
"""
@inline function find_leaf(t::SpatialTree{N, E, T}, point::SVector{N, T}) where {N, E, T}
    current = 1
    while t.first_child[current] != 0
        c = box_center(t, current)
        offset = 0
        @inbounds for d in 1:N
            offset += (point[d] >= c[d] ? 1 : 0) << (d - 1)
        end
        current = t.first_child[current] + offset
    end
    return current
end

#=============================================================================
Nearest-Element Search (generic branch-and-bound)
=============================================================================#

"Squared distance from `point` to the axis-aligned box `[bbox_min, bbox_max]`."
@inline function _point_box_distance_sq(
        point::SVector{N, T},
        bbox_min::SVector{N, T},
        bbox_max::SVector{N, T},
    ) where {N, T <: Real}
    d2 = zero(T)
    @inbounds for d in 1:N
        δ = point[d] < bbox_min[d] ? (bbox_min[d] - point[d]) :
            (point[d] > bbox_max[d] ? (point[d] - bbox_max[d]) : zero(T))
        d2 += δ * δ
    end
    return d2
end

"""
    NearestElementState{N,T}

Mutable traversal state for [`_nearest_element_tree!`](@ref): the best squared
distance found so far, the winning element id, the closest point on it, and the
feature code of that closest point (element interior / edge / vertex — the
codes are geometry-specific, see `geometric_utils.jl`).
"""
mutable struct NearestElementState{N, T <: Real}
    best_dist_sq::T
    closest_idx::Int
    closest_pt::SVector{N, T}
    closest_feature::Int8
end

NearestElementState(point::SVector{N, T}) where {N, T <: Real} =
    NearestElementState{N, T}(typemax(T), 0, point, Int8(0))

"""
    _nearest_element_tree!(point, tree, box_idx, state, update!)

Generic branch-and-bound nearest-element descent: prunes boxes farther than
`state.best_dist_sq`, visits children nearest-first, and calls
`update!(element_id)` for every element of each surviving leaf. `update!` is a
callable (typically a small struct, not a closure, to stay allocation-free)
that tightens `state` when the element beats the current best. Shared by the
3D triangle and 2D segment indexes.
"""
function _nearest_element_tree!(
        point::SVector{N, T},
        tree::SpatialTree{N, Int, T},
        box_idx::Int,
        state::NearestElementState{N, T},
        update!::F,
    ) where {N, T <: Real, F}
    bbox_min, bbox_max = box_bounds(tree, box_idx)
    _point_box_distance_sq(point, bbox_min, bbox_max) > state.best_dist_sq && return

    if is_leaf(tree, box_idx)
        @inbounds for el in tree.element_lists[box_idx]
            update!(el)
        end
        return
    end

    # Visit children nearest-first (insertion sort into fixed 8-slot buffers —
    # sized for the widest case, 2^3; a quadtree simply uses the first 4).
    kids = children(tree, box_idx)
    dists = MVector{8, T}(ntuple(_ -> typemax(T), Val(8)))
    idxs = MVector{8, Int}(ntuple(_ -> 0, Val(8)))
    n_valid = 0
    @inbounds for child_idx in kids
        cmin, cmax = box_bounds(tree, child_idx)
        d2 = _point_box_distance_sq(point, cmin, cmax)
        if d2 <= state.best_dist_sq
            n_valid += 1
            pos = n_valid
            while pos > 1 && d2 < dists[pos - 1]
                dists[pos] = dists[pos - 1]
                idxs[pos] = idxs[pos - 1]
                pos -= 1
            end
            dists[pos] = d2
            idxs[pos] = child_idx
        end
    end

    return @inbounds for i in 1:n_valid
        _nearest_element_tree!(point, tree, idxs[i], state, update!)
    end
end

#=============================================================================
Neighbour Finding
=============================================================================#

"Axis-aligned neighbour offset for a direction code in `1:2N` (odd = negative face)."
@inline function _neighbor_offset(direction::Int, ::Val{N}) where {N}
    axis = (direction + 1) >> 1          # ceil(direction/2)
    s = isodd(direction) ? -1 : 1        # odd = negative face, even = positive
    return SVector{N, Int}(ntuple(d -> d == axis ? s : 0, N))
end

"""
    find_neighbor(tree, box_idx, direction) -> Vector{Int}

Neighbour(s) across the face `direction` (`1:2N`). Handles the 2:1 level
difference: returns `[same-level]`, or the finer boxes covering the face, or
`Int[]` at a boundary.
"""
function find_neighbor(t::SpatialTree{N}, box::Int, direction::Int) where {N}
    cell = t.cell[box]
    lvl = t.level[box]
    ncell = cell + _neighbor_offset(direction, Val(N))
    @inbounds for d in 1:N
        (ncell[d] < 0 || ncell[d] >= lvl) && return Int[]   # outside root
    end
    return find_boxes_at_coords(t, ncell, lvl)
end

"""
    find_boxes_at_coords(tree, target_cell::SVector{N,Int}, target_level) -> Vector{Int}

Box(es) covering `(target_cell, target_level)`: exact match, the coarser box
covering it, or `Int[]` if absent.
"""
function find_boxes_at_coords(t::SpatialTree{N}, target_cell::SVector{N, Int}, target_level::Int) where {N}
    current = 1
    while true
        cell = t.cell[current]
        lvl = t.level[current]

        if lvl == target_level
            return cell == target_cell ? [current] : Int[]
        elseif lvl < target_level
            is_leaf(t, current) && return [current]      # coarser leaf covers target
            scale = target_level ÷ lvl
            scaled = target_cell .÷ scale
            scaled == cell || return Int[]               # target not in this subtree
            offset = 0
            @inbounds for d in 1:N
                b = (target_cell[d] - cell[d] * scale) ÷ (scale >> 1)
                b > 1 && (b = 1)
                offset += b << (d - 1)
            end
            current = t.first_child[current] + offset
        else
            return [current]                             # current finer than target
        end
    end
    return
end

"3D convenience overload preserving the historical `(i,j,k,N)` signature."
find_boxes_at_coords(t::SpatialTree{3}, i::Int, j::Int, k::Int, N::Int) =
    find_boxes_at_coords(t, SVector{3, Int}(i, j, k), N)

#=============================================================================
Iteration Utilities
=============================================================================#

"""
    all_leaves(tree) -> Vector{Int}
"""
function all_leaves(t::SpatialTree)
    leaves = Int[]
    for box in 1:t.num_boxes[]
        is_leaf(t, box) && push!(leaves, box)
    end
    return leaves
end

"""
    all_boxes(tree) -> Vector{Int}
"""
all_boxes(t::SpatialTree) = collect(1:t.num_boxes[])

@inline function _boxes_overlap(a_min, a_max, b_min, b_max)
    @inbounds for d in eachindex(a_min)
        a_min[d] > b_max[d] && return false
        a_max[d] < b_min[d] && return false
    end
    return true
end

"""
    any_leaf_overlapping(tree, bbox_min, bbox_max, predicate) -> Bool

`true` if any leaf overlapping `[bbox_min, bbox_max]` satisfies `predicate`.
Prunes non-overlapping subtrees for O(log L) expected cost.
"""
function any_leaf_overlapping(t::SpatialTree, bbox_min, bbox_max, predicate)
    return _any_leaf_overlapping(t, 1, bbox_min, bbox_max, predicate)
end

function _any_leaf_overlapping(t::SpatialTree, box::Int, bmin, bmax, predicate)
    node_min, node_max = box_bounds(t, box)
    _boxes_overlap(bmin, bmax, node_min, node_max) || return false
    if is_leaf(t, box)
        return predicate(box)
    end
    for ch in children(t, box)
        _any_leaf_overlapping(t, ch, bmin, bmax, predicate) && return true
    end
    return false
end

#=============================================================================
Balancing (2:1 Constraint)
=============================================================================#

"""
    needs_balancing(tree, box_idx) -> Bool

`true` if subdividing this leaf would leave a 2-level jump with any face
neighbour (i.e. a neighbour that already has grandchildren).
"""
function needs_balancing(t::SpatialTree{N}, box::Int) where {N}
    is_leaf(t, box) || return false
    for direction in 1:(2N)
        for nb in find_neighbor(t, box, direction)
            if has_children(t, nb)
                for ch in children(t, nb)
                    has_children(t, ch) && return true
                end
            end
        end
    end
    return false
end

"""
    balance_octree!(tree, criterion::SubdivisionCriterion; redistribute! = nothing)

Enforce the 2:1 balance constraint across the tree (dimension-agnostic).
Uses `can_subdivide` (physical limits only), not `should_subdivide`.

`subdivide!` does not move a leaf's `element_lists` entries into the new
children — queries only scan leaves, so elements of a balance-subdivided box
would vanish from the queryable tree. Callers whose queries read element
lists (e.g. `TriangleOctree`'s nearest-triangle search) must pass
`redistribute!(tree, box_idx)`, invoked right after each forced subdivision
to push the parent's elements into the intersecting children.
"""
function balance_octree!(t::SpatialTree, criterion::SubdivisionCriterion; redistribute! = nothing)
    max_iterations = 100
    iteration = 0
    finest_level = maximum(@view t.level[1:t.num_boxes[]])
    while iteration < max_iterations
        iteration += 1
        n = t.num_boxes[]
        subdivided_any = false
        for box in 1:n
            is_leaf(t, box) || continue
            4 * t.level[box] <= finest_level || continue   # no neighbour can be 2 levels finer
            if needs_balancing(t, box) && can_subdivide(criterion, t, box)
                subdivide!(t, box)
                subdivided_any = true
                redistribute! !== nothing && redistribute!(t, box)
            end
        end
        subdivided_any || break
    end
    if iteration >= max_iterations
        @warn "balance_octree! hit iteration limit - tree may not be fully balanced"
    end
    return nothing
end

#=============================================================================
LEAF CLASSIFICATION (GENERIC over a geometry query closure)
=============================================================================#

const LEAF_UNKNOWN::Int8 = -1
const LEAF_EXTERIOR::Int8 = 0
const LEAF_BOUNDARY::Int8 = 1
const LEAF_INTERIOR::Int8 = 2

"""
    _leaf_class_from_signed_distance(sd, tol) -> Int8
"""
@inline function _leaf_class_from_signed_distance(sd, tol)
    if abs(sd) <= tol
        return LEAF_BOUNDARY
    end
    return sd < 0 ? LEAF_INTERIOR : LEAF_EXTERIOR
end

"""
    classify_leaves!(tree, classify_leaf) -> Vector{Int8}

Store `classify_leaf(leaf)` (one of the `LEAF_*` classes) for every leaf of `tree`.
"""
function classify_leaves!(t::SpatialTree, classify_leaf::Function)
    classification = resize!(t.leaf_classification, t.num_boxes[])
    fill!(classification, LEAF_UNKNOWN)
    leaves = all_leaves(t)
    classification[leaves] = tmap(classify_leaf, leaves)
    return classification
end

"""
    _classify_geometry_leaves!(tree, signed_distance) -> Vector{Int8}

Classify the leaves of a geometry tree: a leaf that holds elements is boundary; an
empty one lies entirely on one side of the surface, so its center decides.
"""
function _classify_geometry_leaves!(t::SpatialTree{N, Int, T}, signed_distance) where {N, T}
    classify_leaf(leaf) = isempty(t.element_lists[leaf]) ?
        _leaf_class_from_signed_distance(signed_distance(box_center(t, leaf)), zero(T)) : LEAF_BOUNDARY
    return classify_leaves!(t, classify_leaf)
end
