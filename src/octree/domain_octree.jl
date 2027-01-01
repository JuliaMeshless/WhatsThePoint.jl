# The leaves over which the weak form is integrated.

"""
    struct Leaf

One leaf of a [`DomainOctree`](@ref). It holds no data, only where to find it.

# Fields
- `box`: its box in the tree
- `class`: `LEAF_BOUNDARY` if the surface cuts it, otherwise `LEAF_INTERIOR`
- `surface_pieces`: positions of its pieces in the `surface_pieces` of the octree
"""
struct Leaf
    box::Int
    class::Int8
    surface_pieces::UnitRange{Int}
end

"""
    struct DomainOctree{T}

An octree sized by the spacing, with the surface cut by its leaves.

# Fields
- `tree`: the boxes
- `leaves`: the leaves inside the domain or cut by the surface, ordered so that leaves
  close in space are close in memory
- `surface_pieces`: the pieces of the surface triangles, in the order of the leaves
"""
struct DomainOctree{T <: Real}
    tree::SpatialOctree{Int, T}
    leaves::Vector{Leaf}
    surface_pieces::Vector{SurfacePiece{T}}
end

"""
    DomainOctree(triangle_octree, spacing; leaf_size = 0.75)

Build the octree of the domain enclosed by `triangle_octree`. Leaves are at most `leaf_size`
times the spacing. Too large a `leaf_size` leaves fewer hats than nodes, which makes the system
singular: with linear hats this happens at about 0.9.
"""
function DomainOctree(triangle_octree::TriangleOctree{T}, spacing; leaf_size = 0.75) where {T}
    spacing_unit = unit(spacing(Point(triangle_octree.index.bbox_min...)))
    spacing_unit == triangle_octree.index.len_unit ||
        throw(ArgumentError("spacing is in $spacing_unit, the surface in $(triangle_octree.index.len_unit)"))

    root = _domain_root(triangle_octree, _extract_min_spacing(spacing), leaf_size)
    tree = build_node_octree(triangle_octree, spacing, leaf_size, 1.0e-6; node_tree = root)
    unordered_pieces = cut_surface!(tree, triangle_octree)

    domain_octree = DomainOctree{T}(tree, Leaf[], SurfacePiece{T}[])
    root_box = 1
    add_leaves!(domain_octree, root_box, unordered_pieces, triangle_octree)
    foreach(empty!, tree.element_lists)   # they refer to the unordered pieces
    return domain_octree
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

"Add the leaves under `box`, with their pieces. Visiting children in order keeps neighbours close."
function add_leaves!(domain_octree, box, unordered_pieces, triangle_octree)
    (; tree, leaves, surface_pieces) = domain_octree
    if has_children(tree, box)
        for child_box in children(tree, box)
            add_leaves!(domain_octree, child_box, unordered_pieces, triangle_octree)
        end
        return
    end

    piece_numbers = tree.element_lists[box]
    # Without pieces the leaf lies on one side of the surface, so its center decides
    class = isempty(piece_numbers) ? classify_point(triangle_octree, box_center(tree, box), 0) : LEAF_BOUNDARY
    class == LEAF_EXTERIOR && return

    first_piece = length(surface_pieces) + 1
    append!(surface_pieces, @view unordered_pieces[piece_numbers])
    push!(leaves, Leaf(box, class, first_piece:length(surface_pieces)))
    return
end

function Base.show(io::IO, ::MIME"text/plain", domain_octree::DomainOctree)
    n_boundary = count(leaf -> leaf.class == LEAF_BOUNDARY, domain_octree.leaves)
    println(io, "DomainOctree")
    println(io, "  leaves: $(length(domain_octree.leaves) - n_boundary) interior, $n_boundary boundary")
    print(io, "  surface_pieces: $(length(domain_octree.surface_pieces))")
    return nothing
end

Base.show(io::IO, ::DomainOctree) = print(io, "DomainOctree")
