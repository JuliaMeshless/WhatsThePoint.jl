# Cutting the surface triangles with the leaves of a SpatialOctree.
#
#   cut_surface!                all triangles
#   └─ cut_down_to_leaves!      one triangle, from the root to the leaves (recursive)
#      ├─ add_piece!            store the polygon in its leaf
#      └─ cut_among_children    one box
#         └─ cut_along_axis     one axis
#            └─ cut_polygon     one polygon, one plane
#
# box: any node of the octree. leaf: a box without children.
# piece: a finished polygon, stored in a leaf.

"""
    struct SurfacePieces{T}

The surface triangles cut into convex polygons, each lying in a single leaf of an octree.

# Fields
- `polygon`: vertices of each piece, in the same order around the normal as its triangle
- `triangle`: number of the triangle each piece comes from
"""
struct SurfacePieces{T <: Real}
    polygon::Vector{Vector{SVector{3, T}}}
    triangle::Vector{Int}
end

"""
    cut_surface!(spatial_octree, triangle_octree) -> SurfacePieces

Cut the triangles of `triangle_octree` with the leaves of `spatial_octree`.

Afterwards `spatial_octree.element_lists[leaf]` holds the numbers of the pieces in `leaf`
(in a `TriangleOctree` the same field holds triangle numbers). A piece lying exactly between two
leaves belongs to the one on the inner side of the surface.

The octree must contain the whole surface and must not be subdivided afterwards.
"""
function cut_surface!(spatial_octree::SpatialOctree{Int, T}, triangle_octree::TriangleOctree{T}) where {T}
    num_elements(spatial_octree) == 0 ||
        throw(ArgumentError("the element lists of `spatial_octree` are already in use"))

    surface_pieces = SurfacePieces{T}([], [])
    root_box = 1
    for triangle_number in 1:num_triangles(triangle_octree)
        triangle_vertices = collect(_get_triangle_vertices(triangle_octree.index, triangle_number))
        triangle_normal = triangle_octree.index.face[triangle_number]
        cut_down_to_leaves!(
            surface_pieces, spatial_octree, root_box, triangle_vertices, triangle_number, triangle_normal
        )
    end
    return surface_pieces
end

"Cut `polygon`, which lies in `box`, until every part of it lies in a single leaf."
function cut_down_to_leaves!(surface_pieces, spatial_octree, box, polygon, triangle_number, triangle_normal)
    if is_leaf(spatial_octree, box)
        add_piece!(surface_pieces, spatial_octree, box, polygon, triangle_number)
        return
    end

    for (child_box, child_polygon) in cut_among_children(spatial_octree, box, polygon, triangle_normal)
        cut_down_to_leaves!(
            surface_pieces, spatial_octree, child_box, child_polygon, triangle_number, triangle_normal
        )
    end
    return
end

"Store `polygon` as a new piece and record its number in `leaf`."
function add_piece!(surface_pieces, spatial_octree, leaf, polygon, triangle_number)
    push!(surface_pieces.polygon, polygon)
    push!(surface_pieces.triangle, triangle_number)
    piece_number = length(surface_pieces.polygon)
    push!(spatial_octree.element_lists[leaf], piece_number)
    return
end

"Cut the polygon of `parent_box` into `(child_box, polygon)` pairs, one per child it enters."
function cut_among_children(spatial_octree, parent_box, parent_polygon, triangle_normal)
    x_middle, y_middle, z_middle = box_center(spatial_octree, parent_box)
    first_child = spatial_octree.first_child[parent_box]

    child_polygons = [(first_child, parent_polygon)]
    child_polygons = cut_along_axis(child_polygons, 1, x_middle, triangle_normal)
    child_polygons = cut_along_axis(child_polygons, 2, y_middle, triangle_normal)
    child_polygons = cut_along_axis(child_polygons, 3, z_middle, triangle_normal)
    return child_polygons
end

"Cut every polygon with the same plane; the part above it moves to the next child along `axis`."
function cut_along_axis(child_polygons, axis, plane_position, triangle_normal)
    polygons_after_cut = empty(child_polygons)
    for (child_box, polygon) in child_polygons
        polygon_below, polygon_above = cut_polygon(polygon, axis, plane_position, triangle_normal)

        child_box_above = child_box + 2^(axis - 1)     # +1 for x, +2 for y, +4 for z
        isempty(polygon_below) || push!(polygons_after_cut, (child_box, polygon_below))
        isempty(polygon_above) || push!(polygons_after_cut, (child_box_above, polygon_above))
    end
    return polygons_after_cut
end

"""
    cut_polygon(polygon, axis, plane_position, triangle_normal) -> (polygon_below, polygon_above)

Cut a convex polygon with the plane where coordinate `axis` equals `plane_position`. A side the
polygon does not enter, or only touches, is empty.
"""
function cut_polygon(polygon, axis, plane_position, triangle_normal)
    polygon_below = empty(polygon)
    polygon_above = empty(polygon)

    # the polygon lies in the plane: give it to the side where the domain is
    if all(vertex -> vertex[axis] == plane_position, polygon)
        domain_is_below = triangle_normal[axis] > 0
        return domain_is_below ? (polygon, polygon_above) : (polygon_below, polygon)
    end

    for i in eachindex(polygon)
        vertex = polygon[i]
        next_vertex = polygon[mod1(i + 1, length(polygon))]

        vertex[axis] <= plane_position && push!(polygon_below, vertex)
        vertex[axis] >= plane_position && push!(polygon_above, vertex)

        if edge_crosses_plane(vertex, next_vertex, axis, plane_position)
            crossing = crossing_point(vertex, next_vertex, axis, plane_position)
            push!(polygon_below, crossing)
            push!(polygon_above, crossing)
        end
    end

    # a side that only touches the plane gets nothing
    any(vertex -> vertex[axis] < plane_position, polygon) || empty!(polygon_below)
    any(vertex -> vertex[axis] > plane_position, polygon) || empty!(polygon_above)
    return polygon_below, polygon_above
end

"Whether the two ends of an edge lie strictly on opposite sides of the plane."
function edge_crosses_plane(vertex, next_vertex, axis, plane_position)
    return vertex[axis] < plane_position < next_vertex[axis] ||
        next_vertex[axis] < plane_position < vertex[axis]
end

"""
Point where an edge crosses the plane. Two triangles sharing the edge must get the same point to
the last digit, whatever the direction they follow it in, so that the pieces leave no gaps.
"""
function crossing_point(vertex, next_vertex, axis, plane_position)
    # order the ends by side, not by direction
    end_below, end_above = vertex[axis] < next_vertex[axis] ? (vertex, next_vertex) : (next_vertex, vertex)
    distance_below = plane_position - end_below[axis]
    distance_above = end_above[axis] - plane_position
    crossing = (distance_above * end_below + distance_below * end_above) / (distance_above + distance_below)

    # rounding must not move the point off this plane, nor off a plane the edge already lies in
    crossing = ifelse.(end_below .== end_above, end_below, crossing)
    return Base.setindex(crossing, plane_position, axis)
end
