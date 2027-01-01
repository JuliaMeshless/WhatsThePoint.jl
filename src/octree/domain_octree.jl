# The domain of the weak form: leaves, pieces of surface and nodes, all in the same order.

"""
    struct Leaf

One leaf of a [`DomainOctree`](@ref). It holds no data, only where to find it.

# Fields
- `box`: its box in the tree
- `class`: `LEAF_BOUNDARY` if the surface cuts it, otherwise `LEAF_INTERIOR`
- `surface_pieces`: positions of its pieces in the `surface_pieces` of the octree
- `nodes`: positions of its nodes in the `nodes` of the octree, boundary nodes last
"""
struct Leaf
    box::Int
    class::Int8
    surface_pieces::UnitRange{Int}
    nodes::UnitRange{Int}
end

"""
    struct DomainOctree{T}

A domain divided into the leaves of an octree sized by the spacing, and filled with nodes.

Leaves close in space are close in memory, and so are their pieces and nodes.

# Fields
- `boundary`: the [`DiscretizedBoundary`](@ref) enclosing the domain
- `tree`: the boxes
- `leaves`: the leaves inside the domain or cut by the surface
- `surface_pieces`: the surface triangles, cut by the leaves
- `nodes`: interior and boundary nodes, in the length unit of the surface
- `boundary_point`: for each node, its row in `boundary.points`, or 0 if it is interior
"""
struct DomainOctree{T <: Real, B <: DiscretizedBoundary}
    boundary::B
    tree::SpatialOctree{Int, T}
    leaves::Vector{Leaf}
    surface_pieces::Vector{SurfacePiece{T}}
    nodes::Vector{SVector{3, T}}
    boundary_point::Vector{Int}
end

"""
    DomainOctree(boundary, spacing; leaf_size = 0.75)

Divide the domain enclosed by `boundary` into leaves and fill it with nodes about `spacing` apart.

Leaves are at most `leaf_size` times the spacing. Too large a `leaf_size` leaves fewer hats than
nodes, which makes the system singular: with linear hats this happens at about 0.9.

```julia
boundary = discretize_boundary("model.stl", mm, ConstantSpacing(1mm))
domain = DomainOctree(boundary, ConstantSpacing(1mm))
```
"""
function DomainOctree(boundary::DiscretizedBoundary, spacing::AbstractSpacing; leaf_size = 0.75)
    triangle_octree = boundary.triangle_octree
    _check_length_unit(spacing, triangle_octree)

    root = _domain_root(triangle_octree, _extract_min_spacing(spacing), leaf_size)
    tree = build_node_octree(triangle_octree, spacing, leaf_size, 1.0e-6; node_tree = root)
    pieces = cut_surface!(tree, triangle_octree)
    classify_leaves!(tree, box -> _class_after_cutting(tree, box, triangle_octree))
    nodes, boundary_point = _place_nodes(tree, boundary, spacing)

    # Put everything in the order of the leaves
    boxes = filter(box -> tree.leaf_classification[box] != LEAF_EXTERIOR, _leaves_in_order(tree))
    pieces_in_leaf = tree.element_lists[boxes]
    nodes_in_leaf = _nodes_in_box(tree, nodes, boundary_point)[boxes]
    leaves = Leaf.(
        boxes, tree.leaf_classification[boxes],
        _consecutive_ranges(pieces_in_leaf), _consecutive_ranges(nodes_in_leaf),
    )
    piece_order = reduce(vcat, pieces_in_leaf)
    node_order = reduce(vcat, nodes_in_leaf)
    foreach(empty!, tree.element_lists)   # they refer to the pieces before ordering

    return DomainOctree(
        boundary, tree, leaves, pieces[piece_order], nodes[node_order], boundary_point[node_order]
    )
end

function _check_length_unit(spacing, triangle_octree)
    (; bbox_min, len_unit) = triangle_octree.index
    spacing_unit = unit(spacing(Point(bbox_min...)))
    spacing_unit == len_unit ||
        throw(ArgumentError("spacing is in $spacing_unit, the surface in $len_unit"))
    return
end

"Root box that halves exactly down to the largest leaf allowed by `finest_spacing`."
function _domain_root(triangle_octree::TriangleOctree{T}, finest_spacing, leaf_size) where {T}
    bbox_min, bbox_max = domain_bounds(triangle_octree)
    size_needed = maximum(bbox_max - bbox_min) * T(_BBOX_EXPANSION)
    finest_leaf = T(leaf_size) * T(finest_spacing)
    n_halvings = max(0, ceil(Int, log2(size_needed / finest_leaf)))
    root_size = finest_leaf * 2^n_halvings
    origin = (bbox_min + bbox_max) / 2 .- root_size / 2
    return SpatialOctree{Int, T}(origin, root_size)
end

# The finest spacing is unknown: keep the root of the triangle octree
_domain_root(triangle_octree::TriangleOctree, ::Nothing, leaf_size) =
    _node_tree_like(geometry_tree(triangle_octree))

"A leaf with pieces is boundary. Without, it lies on one side of the surface and its center decides."
_class_after_cutting(tree, box, triangle_octree) =
    isempty(tree.element_lists[box]) ? classify_point(triangle_octree, box_center(tree, box), 0) : LEAF_BOUNDARY

"Interior nodes, then the points of `boundary`, with the row of each node in `boundary.points` (or 0)."
function _place_nodes(tree::SpatialOctree{Int, T}, boundary, spacing) where {T}
    class = tree.leaf_classification
    boundary_nodes = [_extract_vertex(T, point) for point in boundary.points.geometry]
    max_nodes = _estimate_volume_points(tree, class, spacing)
    interior_nodes = _generate_bridson(
        tree, class, boundary.triangle_octree, spacing, boundary_nodes, max_nodes
    )
    boundary_point = [zeros(Int, length(interior_nodes)); eachindex(boundary_nodes)]
    return [interior_nodes; boundary_nodes], boundary_point
end

"Numbers of the nodes in each box, keeping their order."
function _nodes_in_box(tree, nodes, boundary_point)
    nodes_in_box = [Int[] for _ in 1:tree.num_boxes[]]
    for (number, node) in enumerate(nodes)
        box = boundary_point[number] == 0 ? find_leaf(tree, node) : _find_cut_leaf(tree, node)
        push!(nodes_in_box[box], number)
    end
    return nodes_in_box
end

"""
Leaf cut by the surface that holds `boundary_node`. A node on the face between two leaves can be
found in the one that is not cut, so the leaves just around it are tried too.
"""
function _find_cut_leaf(tree, boundary_node)
    is_cut(box) = tree.leaf_classification[box] == LEAF_BOUNDARY
    box = find_leaf(tree, boundary_node)
    is_cut(box) && return box

    step = box_size(tree, box) / 1000
    boxes_around = [
        find_leaf(tree, boundary_node + step * SVector(x, y, z)) for x in (-1, 1), y in (-1, 1), z in (-1, 1)
    ]
    return boxes_around[findfirst(is_cut, boxes_around)]
end

"Leaves under `box`. Visiting the children in order keeps neighbours close."
_leaves_in_order(tree, box = 1) =
    is_leaf(tree, box) ? [box] : mapreduce(child -> _leaves_in_order(tree, child), vcat, children(tree, box))

"Position of each list after joining them one after the other."
function _consecutive_ranges(lists)
    last_position = cumsum(length.(lists))
    return [(last - length(list) + 1):last for (list, last) in zip(lists, last_position)]
end

function Base.show(io::IO, ::MIME"text/plain", domain::DomainOctree)
    n_cut = count(leaf -> leaf.class == LEAF_BOUNDARY, domain.leaves)
    n_interior_nodes = count(==(0), domain.boundary_point)
    println(io, "DomainOctree")
    println(io, "  leaves: $(length(domain.leaves) - n_cut) interior, $n_cut boundary")
    println(io, "  nodes: $n_interior_nodes interior, $(length(domain.nodes) - n_interior_nodes) boundary")
    println(io, "  surface_pieces: $(length(domain.surface_pieces))")
    print(io, "  regions: $(join(domain.boundary.names, ", "))")
    return nothing
end

Base.show(io::IO, ::DomainOctree) = print(io, "DomainOctree")
