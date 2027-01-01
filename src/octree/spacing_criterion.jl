# Spacing-driven tree subdivision criterion and node tree construction
#
# This file provides infrastructure for building node trees (octree in 3D,
# quadtree in 2D) that subdivide based on a prescribed spacing function,
# enabling spacing-aware point generation.

"""
    SpacingCriterion{T<:Real, S} <: SubdivisionCriterion

Tree subdivision criterion based on local spacing requirements.

Subdivides boxes where `h_box > alpha * h_spacing(center)`, ensuring the tree
resolution is fine enough to properly represent the spacing function.

# Fields
- `spacing::S`: Spacing function object
- `alpha::T`: Subdivision aggressiveness factor
- `absolute_min::T`: Absolute minimum box size (prevents infinite subdivision)

# Algorithm
For each box:
1. Query `h_local = spacing(box_center)`
2. If `h_box > alpha * h_local`, subdivide
3. Stop if `h_box ≤ absolute_min`

Smaller `alpha` values create finer trees (more aggressive subdivision).
"""
struct SpacingCriterion{T <: Real, S} <: SubdivisionCriterion
    spacing::S
    alpha::T
    absolute_min::T
end

function SpacingCriterion(spacing, diagonal::Real; alpha = 2, min_ratio = 1.0e-6)
    T = typeof(float(diagonal))
    return SpacingCriterion{T, typeof(spacing)}(spacing, T(alpha), T(diagonal) * T(min_ratio))
end

@inline function _spacing_value(::Type{T}, spacing, p::SVector{N, T}) where {N, T}
    return T(ustrip(spacing(Point(p...))))
end

function should_subdivide(c::SpacingCriterion{T}, tree, box_idx) where {T}
    h_box = box_size(tree, box_idx)
    h_box <= c.absolute_min && return false

    center = box_center(tree, box_idx)
    h_local = _spacing_value(T, c.spacing, center)
    h_local <= eps(T) && return false

    return h_box > c.alpha * h_local
end

can_subdivide(c::SpacingCriterion, tree, idx) = box_size(tree, idx) > c.absolute_min

# ============================================================================
# Node tree construction
# ============================================================================

"""
    build_node_octree(geometry, spacing, alpha, node_min_ratio; node_tree)

Build a spacing-driven node tree from an existing geometry index.

Creates a new `SpatialTree` that subdivides based on a spacing function,
enabling spacing-aware point distribution. The node tree is:
1. Recursively subdivided using `SpacingCriterion`
2. Balanced to maintain 2:1 refinement ratio
3. Independent of the geometry-index resolution

# Arguments
- `geometry`: Geometry index (`TriangleOctree` in 3D, `SegmentQuadtree` in 2D)
- `spacing`: Spacing function (e.g., `ConstantSpacing`, `BoundaryLayerSpacing`)
- `alpha`: Subdivision aggressiveness (`h_box ≤ alpha * h_spacing`)
- `node_min_ratio`: Minimum box size ratio relative to domain
- `node_tree`: empty tree to subdivide; by default its root is that of the geometry tree

# Returns
`SpatialTree{N, Int, T}` with spacing-driven subdivision, where `T` is the
geometry index's coordinate type (the source CRS machine type)

# Example
```julia
tri_octree = TriangleOctree(mesh; classify_leaves=true)
spacing = BoundaryLayerSpacing(points; at_wall=0.5m, bulk=5m, layer_thickness=2m)
node_tree = build_node_octree(tri_octree, spacing, 1.0, 1e-6)
```
"""
function build_node_octree(
        geometry::AbstractGeometryIndex, spacing, alpha, node_min_ratio;
        node_tree = _node_tree_like(geometry_tree(geometry)),
    )
    geo_tree = geometry_tree(geometry)
    bbox_min, bbox_max = bounding_box(geo_tree)

    diagonal = norm(bbox_max - bbox_min)
    criterion = SpacingCriterion(spacing, diagonal; alpha, min_ratio = node_min_ratio)

    _subdivide_node_octree!(node_tree, 1, criterion, geometry)
    balance_octree!(node_tree, criterion)

    return node_tree
end

"Empty node tree spanning the same root box as the geometry tree."
_node_tree_like(t::SpatialTree{N, <:Any, T}) where {N, T} =
    SpatialTree{N, Int, T}(t.origin, t.root_size; initial_capacity = 1000)

"Does the surface touch this box? Tests only the elements of the geometry leaves around it."
function _surface_touches_box(geometry, bbox_min, bbox_max)
    geo_tree = geometry_tree(geometry)
    return any_leaf_overlapping(geo_tree, bbox_min, bbox_max, geo_leaf ->
        any(el -> _element_touches_box(geometry.index, el, bbox_min, bbox_max), geo_tree.element_lists[geo_leaf])
    )
end

"""
Class of a whole node-tree box: boundary if the surface touches it, otherwise it lies
entirely on one side of the surface and its center decides.
"""
function _classify_box(node_tree, box_idx, geometry)
    _surface_touches_box(geometry, box_bounds(node_tree, box_idx)...) && return LEAF_BOUNDARY
    return classify_point(geometry, box_center(node_tree, box_idx), 0)
end

_box_may_contain_interior(node_tree, box_idx, geometry) =
    _classify_box(node_tree, box_idx, geometry) != LEAF_EXTERIOR

function _subdivide_node_octree!(node_tree, box_idx, criterion, geometry)
    should_subdivide(criterion, node_tree, box_idx) || return
    _box_may_contain_interior(node_tree, box_idx, geometry) || return

    subdivide!(node_tree, box_idx)
    for child_idx in children(node_tree, box_idx)
        _subdivide_node_octree!(node_tree, child_idx, criterion, geometry)
    end
    return
end

"""
    classify_node_octree(node_tree, geometry)

Classify node tree leaves as interior, boundary, or exterior with `_classify_box`.
Every leaf the surface touches is boundary, so downstream sampling can skip `isinside`
on `LEAF_INTERIOR` leaves.

# Returns
Vector of `Int8` classifications indexed by node-tree box index.
"""
function classify_node_octree(node_tree, geometry)
    return classify_leaves!(node_tree, leaf -> _classify_box(node_tree, leaf, geometry))
end
