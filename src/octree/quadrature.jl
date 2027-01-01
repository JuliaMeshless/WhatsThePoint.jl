"""
    quadrature(domain, leaf) -> (points, volumes)

Points where the fluxes of `leaf` are evaluated, and how much of the domain each one stands for.

A leaf not cut by the surface has 2×2×2 Gauss points, which integrate polynomials up to degree 3
in each direction exactly. Leaves cut by the surface are not implemented yet.
"""
function quadrature(domain::DomainOctree{T}, leaf::Leaf) where {T}
    leaf.class == LEAF_INTERIOR ||
        throw(ArgumentError("quadrature is not implemented for leaves cut by the surface"))

    size = box_size(domain.tree, leaf.box)
    center = box_center(domain.tree, leaf.box)
    offset = size / (2 * sqrt(T(3)))
    points = [center + offset * SVector{3, T}(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]
    volumes = fill(size^3 / 8, 8)
    return points, volumes
end

"""
Seven points used to integrate a function over a triangle.

The integral of a function `g` over a triangle with corners `A`, `B`, `C` is computed as

    area * Σ fraction * g(a * A + b * B + c * C)

where the sum runs over the entries `(a, b, c) => fraction` of this table. The position of each
point is written as a weighted mean of the corners, with `a + b + c = 1`, so that the same table can
be used for any triangle. The fractions add up to 1, because the integral of `g = 1` is the area.

The wall terms of the weak form integrate a trilinear hat, of degree 3, times a quadratic flux. Their
product is a polynomial of degree 5, and these seven points are enough to integrate any such polynomial
exactly. Positions and fractions were derived by Radon (1948).

The result cannot change if the corners are listed in another order, because the table is symmetric:
exchanging two corners only exchanges points that have the same fraction. This is why the points
other than the centroid come in groups of three.
"""
const TRIANGLE_RULE = let
    # In the first group two weights are small and equal, so each point is close to one corner.
    # In the second group two weights are large and equal, so each point is close to the middle of an edge.
    small = (6 - sqrt(15)) / 21        # 0.101
    large = (6 + sqrt(15)) / 21        # 0.470
    fraction_near_corner = (155 - sqrt(15)) / 1200
    fraction_near_edge = (155 + sqrt(15)) / 1200
    (
        (1 / 3, 1 / 3, 1 / 3) => 9 / 40,
        (1 - 2small, small, small) => fraction_near_corner,
        (small, 1 - 2small, small) => fraction_near_corner,
        (small, small, 1 - 2small) => fraction_near_corner,
        (1 - 2large, large, large) => fraction_near_edge,
        (large, 1 - 2large, large) => fraction_near_edge,
        (large, large, 1 - 2large) => fraction_near_edge,
    )
end

"""
    surface_quadrature(domain, piece) -> (points, areas, normal)

Points and areas that turn an integral over `piece` into a sum, and the normal of the piece.

The flux `F` leaving the domain through the piece is the integral of `F ⋅ normal`, computed as
`sum(areas .* dot.(F.(points), Ref(normal)))`. The normal points out of the domain and is the same at
all points, because a piece is a flat part of one triangle. The sum is exact when `F` is a polynomial of
degree 5 or less, which includes a quadratic flux multiplied by a trilinear hat.
"""
function surface_quadrature(domain::DomainOctree, piece::SurfacePiece)
    normal = domain.boundary.triangle_octree.index.face[piece.triangle]
    points, areas = polygon_rule(piece.polygon, normal)
    return points, areas, normal
end

"""
Points and areas to integrate over a convex polygon.

`TRIANGLE_RULE` only applies to triangles, so the polygon is first divided into triangles that share
its first vertex. They cover it without overlapping because it is convex. The areas are positive when the
vertices go counterclockwise around `normal`, as they do in every surface piece.
"""
function polygon_rule(polygon::Vector{SVector{3, T}}, normal) where {T}
    points, areas = SVector{3, T}[], T[]
    for k in 2:(length(polygon) - 1)
        A, B, C = polygon[1], polygon[k], polygon[k + 1]
        triangle_area = dot((B - A) × (C - A), normal) / 2
        for ((a, b, c), fraction) in TRIANGLE_RULE
            push!(points, a * A + b * B + c * C)
            push!(areas, fraction * triangle_area)
        end
    end
    return points, areas
end
