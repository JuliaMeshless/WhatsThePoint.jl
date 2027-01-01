# Quadrature: integrals over the leaves of a DomainOctree and over its surface pieces, as sums.
#
#   quadrature                points and volumes of one leaf
#   └─ cut_leaf_moments       what the volumes of a cut leaf are computed from
#      └─ piece_moments       part due to one surface piece
#         └─ polygon_rule
#   surface_quadrature        points and areas of one surface piece
#   └─ polygon_rule

"""
    quadrature(domain, leaf) -> (points, volumes)

Points and volumes that turn an integral over the part of `leaf` inside the domain into a sum: the
integral of a function `g` is computed as `sum(volumes .* g.(points))`.

The weak form integrates the gradient of a trilinear hat times a flux, and the sum is exact when the flux
is quadratic. In a leaf not cut by the surface, 2×2×2 Gauss points are enough for this.

In a leaf cut by the surface the shape to integrate over is different every time. The points are always the
same 4×4×4 Gauss points of the whole leaf, and only the volumes depend on the cut. Since the points do not
follow the shape, some of them lie outside the domain, and some volumes have to be negative for the sum to be
exact. The volumes still add up to the volume of the leaf inside the domain.
"""
function quadrature(domain::DomainOctree{T}, leaf::Leaf) where {T}
    corner, _ = box_bounds(domain.tree, leaf.box)
    size = box_size(domain.tree, leaf.box)
    if leaf.class == LEAF_INTERIOR
        rule = UNCUT_LEAF_RULE
        volumes = last.(rule)
    else
        rule = CUT_LEAF_RULE
        volumes = VOLUMES_FROM_MOMENTS * cut_leaf_moments(domain, leaf)
    end
    points = [SVector{3, T}(corner + size * position) for (position, _) in rule]
    return points, T.(size^3 * volumes)
end

# Gauss points on the segment from 0 to 1, as `position => fraction of the length`. With n points,
# polynomials up to degree 2n - 1 are integrated exactly.
const GAUSS_2 = ((1 - 1 / sqrt(3)) / 2, (1 + 1 / sqrt(3)) / 2) .=> (1 / 2, 1 / 2)
const GAUSS_3 = ((1 - sqrt(3 / 5)) / 2, 1 / 2, (1 + sqrt(3 / 5)) / 2) .=> (5 / 18, 8 / 18, 5 / 18)
const GAUSS_4 = let
    inner = sqrt(3 / 7 - 2 / 7 * sqrt(6 / 5))
    outer = sqrt(3 / 7 + 2 / 7 * sqrt(6 / 5))
    positions = (1 .+ (-outer, -inner, inner, outer)) ./ 2
    positions .=> (18 .+ sqrt(30) .* (-1, 1, 1, -1)) ./ 72
end

"Gauss points of the cube from 0 to 1, as `position => fraction of the volume`: one line of points per axis."
cube_rule(line) =
    vec([SVector(x, y, z) => u * v * w for (x, u) in line, (y, v) in line, (z, w) in line])

const UNCUT_LEAF_RULE = cube_rule(GAUSS_2)
const CUT_LEAF_RULE = cube_rule(GAUSS_4)

"""
Degrees in `x`, `y`, `z` of the 32 polynomials that must be integrated exactly in a cut leaf.

The derivative of a trilinear hat along `x` only contains `1`, `y`, `z` and `yz`. Multiplied by a quadratic
flux it has total degree 4 or less, and no variable appears with a power above 3, because `x²` in the flux meets
no `x` in the derivative, and `y²` meets at most one `y`. The same holds along `y` and `z`. The monomials allowed
by these two limits are 32, and any integrand of the weak form is a combination of them.
"""
const DEGREES = Tuple((a, b, c) for a in 0:3 for b in 0:3 for c in 0:3 if a + b + c <= 4)

"""
Legendre polynomials of degree 0 to 3 on the segment from 0 to 1, evaluated at `x`.

They are combinations of `1`, `x`, `x²`, `x³`, chosen so that the integral of the product of two different
ones is 0, and that of the square of each is 1. `VOLUMES_FROM_MOMENTS` relies on this property.
"""
legendre(x) =
    SVector(1, sqrt(3) * (2x - 1), sqrt(5) * (6x^2 - 6x + 1), sqrt(7) * (20x^3 - 30x^2 + 12x - 1))

"Integrals of the four polynomials of [`legendre`](@ref) from 0 to `x`."
legendre_integral(x) =
    SVector(x, sqrt(3) * (x^2 - x), sqrt(5) * (2x^3 - 3x^2 + x), sqrt(7) * (5x^4 - 10x^3 + 6x^2 - x))

"`legendre_integral(1)`, the integrals over the whole side of a leaf, without rounding errors."
const WHOLE_SIDE = SVector(1.0, 0.0, 0.0, 0.0)

"""
The 32 polynomials of `DEGREES`, each the product of a factor in `x`, one in `y` and one in `z`.

Each argument holds the four values of the factor along one axis, either from `legendre` or from
`legendre_integral`, so that the same function also gives their integrals along some of the axes.
"""
function products(along_x, along_y, along_z)
    # `map` over a tuple this long would allocate
    return SVector(
        ntuple(Val(32)) do j
            a, b, c = DEGREES[j]
            along_x[a + 1] * along_y[b + 1] * along_z[c + 1]
        end
    )
end

"""
Matrix that turns the 32 moments of a cut leaf into the volumes of the 64 points of `CUT_LEAF_RULE`.

The volumes must give `Σ_q volume_q * P_i(x_q) = moment_i` for each polynomial `P_i`. They are

    volume_q = w_q * Σ_j P_j(x_q) * moment_j

with `w_q` the Gauss volumes of the whole leaf. To see why, insert the second formula in the first: what
multiplies `moment_j` is `Σ_q w_q P_i(x_q) P_j(x_q)`. The Gauss points integrate this product exactly, and the
integral is 1 if `i = j` and 0 otherwise, so only `moment_i` remains.
"""
const VOLUMES_FROM_MOMENTS =
    stack([w * products(legendre.(position)...) for (position, w) in CUT_LEAF_RULE]; dims = 1)

"""
Moments of `leaf`: the integrals of the 32 polynomials over its part inside the domain.

They are computed in leaf coordinates, in which the leaf is the cube from 0 to 1. The first polynomial is 1,
so the first moment is the fraction of the leaf inside the domain.

Each surface piece contributes on its own (see [`piece_moments`](@ref)). Their sum leaves one question open,
whether the corner (1, 1, 1) is inside the domain: if it is, the integrals over the whole leaf are missing.
The fraction answers it, because it must lie between 0 and 1. If the sum gives a negative fraction, the whole
leaf has to be added. If it gives 0, the surface only follows the faces of the leaf, which is then entirely inside
or outside, and its center decides.
"""
function cut_leaf_moments(domain, leaf)
    low, high = box_bounds(domain.tree, leaf.box)
    center = box_center(domain.tree, leaf.box)
    triangle_octree = domain.boundary.triangle_octree
    # A vertex on an upper face must get exactly 1, because `piece_moments` tests for it
    to_leaf_coordinates(x) = ifelse.(x .== high, 1.0, (x - low) ./ (high - low))

    moments = zero(SVector{32, Float64})
    for piece in view(domain.surface_pieces, leaf.surface_pieces)
        normal = triangle_octree.index.face[piece.triangle]
        moments += piece_moments(to_leaf_coordinates.(piece.polygon), normal)
    end

    fraction = moments[1]
    tolerance = sqrt(eps(eltype(low)))
    abs(fraction) <= 1 + tolerance ||
        error("the surface is open or overlaps itself in the leaf centered at $center")
    corner_is_inside = abs(fraction) > tolerance ? fraction < 0 :
        classify_point(triangle_octree, center, 0) == LEAF_INTERIOR
    return corner_is_inside ? moments + products(WHOLE_SIDE, WHOLE_SIDE, WHOLE_SIDE) : moments
end

"""
Contribution of one surface piece to the moments of its leaf. `polygon` is in leaf coordinates.

The divergence theorem turns the integral of a polynomial over a volume into an integral over its boundary:
the polynomial is replaced by its integral along `x`, starting from the face `x = 0`, and multiplied by the `x`
component of the normal. The boundary consists of the surface pieces and of parts of the leaf faces. On the face
`x = 0` the new integrand is zero, and on the `y` and `z` faces the normal has no `x` component, so only the pieces
and the face `x = 1` remain.

The part of the face `x = 1` inside the domain is not known directly, but the edges of the pieces lying on it
are its border. The same theorem, now along `y`, turns the integral over it into one along these edges, plus one
along the line `x = y = 1`. Applied once more along `z`, it leaves only the ends of the edges on that line, and
the corner (1, 1, 1), which [`cut_leaf_moments`](@ref) deals with.
"""
function piece_moments(polygon, normal)
    moments = zero(SVector{32, Float64})

    # the piece itself
    for ((x, y, z), area) in zip(polygon_rule(polygon, normal)...)
        moments += area * normal[1] * products(legendre_integral(x), legendre(y), legendre(z))
    end

    for i in eachindex(polygon)
        edge_start, edge_end = polygon[i], polygon[mod1(i + 1, length(polygon))]
        edge_start[1] == edge_end[1] == 1 || continue

        # an edge on the face x = 1
        height = edge_end[3] - edge_start[3]
        for (position, fraction) in GAUSS_3
            _, y, z = edge_start + position * (edge_end - edge_start)
            moments -= fraction * height * products(WHOLE_SIDE, legendre_integral(y), legendre(z))
        end

        # its ends on the line x = y = 1
        if edge_end[2] == 1
            moments += products(WHOLE_SIDE, WHOLE_SIDE, legendre_integral(edge_end[3]))
        end
        if edge_start[2] == 1
            moments -= products(WHOLE_SIDE, WHOLE_SIDE, legendre_integral(edge_start[3]))
        end
    end
    return moments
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
