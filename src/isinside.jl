"""
    isinside(point, boundary::Union{PointCloud, PointBoundary}) -> Bool
    isinside(points::AbstractVector{<:Point}, boundary) -> Vector{Bool}
    isinside(point::Point{𝔼{2}}, polygon::AbstractVector{<:Point{𝔼{2}}}) -> Bool
    isinside(point, index::Union{TriangleOctree, SegmentQuadtree}) -> Bool

Test whether a point lies in the domain enclosed by a boundary. Pass all query points at once
when there are many: the setup is then shared and the queries run in parallel.

In 2D, each surface of the boundary is a closed loop of points in order around it (either
direction), or a piece of one. Loops inside other loops are holes.

In 3D, each boundary point stands for a small patch of surface with its normal and area, and
the solid angles of all patches are added up. The point must be farther from the wall than the
local patch size for this to be reliable; for coarse meshes or points near the wall, query a
[`TriangleOctree`](@ref), which is exact and much faster.
"""
function isinside(testpoint::Point{𝔼{2}}, pts::AbstractVector{<:Point{𝔼{2}, C}}) where {C}
    _validate_polygon_ordering(pts)

    # first check if point is coincident with any surf surface point and return true if so
    r = map(p -> norm(p - testpoint), pts)
    T = CoordRefSystems.mactype(C)
    unitful_eps = eps(T) * unit(lentype(C))
    any(r .< 1.0e2 * unitful_eps) && return true

    # compute sum of angles from first to last points
    @views sumangles = sum(∠.(pts[1:(end - 1)], testpoint, pts[2:end]))

    # compute last segment from last point to first to complete the loop
    sumangles += ∠(pts[end], testpoint, pts[1])

    # if point is inside, sum of angles is 2pi, if outside, sum of angles is 0.
    return abs(sumangles) < (1.0e3 * eps(T) * Unitful.rad) ? false : true
end

function _validate_polygon_ordering(pts::AbstractVector{<:Point{𝔼{2}, C}}) where {C}
    n = length(pts)
    n < 3 && throw(
        ArgumentError(
            "need at least 3 points to define a polygon, got $n"
        )
    )
    # Signed area via shoelace formula — zero area indicates self-intersecting
    # (unordered) vertices or collinear points
    T = CoordRefSystems.mactype(C)
    loop = _coordinates(pts)
    lo = reduce((a, b) -> min.(a, b), loop)
    hi = reduce((a, b) -> max.(a, b), loop)
    bbox_area = prod(hi - lo)
    if bbox_area > zero(T) && abs(_loop_signed_area(loop)) < T(1.0e-10) * bbox_area
        throw(
            ArgumentError(
                "polygon points do not appear to be ordered sequentially around the boundary; " *
                    "the 2D isinside winding number algorithm requires points ordered in a loop " *
                    "(clockwise or counter-clockwise)"
            )
        )
    end
    return nothing
end

function isinside(testpoint::Point{𝔼{2}}, x::Union{PointCloud{𝔼{2}}, PointBoundary{𝔼{2}}})
    return isodd(count(loop -> isinside(testpoint, loop), _closed_loops(boundary(x))))
end

isinside(testpoint::Point{𝔼{2}}, surf::PointSurface{𝔼{2}}) = isinside(testpoint, points(surf))

function isinside(testpoint::Point{𝔼{3}}, x::Union{PointCloud{𝔼{3}}, PointBoundary{𝔼{3}}})
    return _inside_test(boundary(x))(testpoint)
end

function isinside(
        pts::AbstractVector{<:Point{𝔼{N}}}, x::Union{PointCloud{𝔼{N}}, PointBoundary{𝔼{N}}},
    ) where {N}
    isempty(pts) && return Bool[]
    return tmap(_inside_test(boundary(x)), pts)
end

"""
    _inside_test(boundary)

Callable `point -> Bool` that answers `isinside` queries with the per-boundary setup done once.
"""
_inside_test(bnd::PointBoundary{𝔼{2}}) = let index = SegmentQuadtree(bnd)
    p -> isinside(p, index)
end

struct _SolidAngleTest{T, U}
    points::Vector{SVector{3, T}}
    weighted_normals::Vector{SVector{3, T}}
    len_unit::U
end

function _inside_test(bnd::PointBoundary{𝔼{3}, C}) where {C}
    T = CoordRefSystems.mactype(C)
    len_unit = Unitful.unit(lentype(C))
    w = map(normal(bnd), area(bnd)) do n, a
        SVector{3, T}(ustrip.(n)) * T(_strip_area(len_unit^2, a))
    end
    all(iszero, w) && throw(
        ArgumentError(
            "all boundary areas are zero, so the inside of this boundary is undefined — build " *
                "it from a mesh, from points alone (areas are then estimated), or pass areas"
        )
    )
    return _SolidAngleTest(_coordinates(points(bnd)), w, len_unit)
end

_strip_area(u, a::Unitful.Quantity) = ustrip(u, a)
_strip_area(_, a::Real) = a

function (test::_SolidAngleTest{T})(p::Point{𝔼{3}}) where {T}
    q = SVector{3, T}(_raw_point(p, test.len_unit))
    solid_angle = zero(T)
    @inbounds for i in eachindex(test.points, test.weighted_normals)
        d = test.points[i] - q
        r² = d ⋅ d
        solid_angle += (d ⋅ test.weighted_normals[i]) / (r² * sqrt(r²))
    end
    # 4π inside, 0 outside
    return solid_angle > 2 * T(π)
end

# ----------------------------------------------------------------------------
# 2D boundaries as closed loops
# ----------------------------------------------------------------------------

"""
    _closed_loops(boundary::PointBoundary{𝔼{2}}) -> Vector{Vector{Point}}

The closed loops the surfaces of a 2D boundary form. A surface that is closed in itself is one
loop. Open pieces, such as the sides `split_surface!` cuts a loop into, are joined end to end.
"""
function _closed_loops(bnd::PointBoundary{𝔼{2}})
    pieces = [collect(points(s)) for s in surfaces(bnd)]
    length(pieces) == 1 && return pieces

    loops = filter(_is_closed, pieces)
    open_pieces = filter(!_is_closed, pieces)
    while !isempty(open_pieces)
        loop = popfirst!(open_pieces)
        while !isempty(open_pieces)
            tail = last(loop)
            gap, i, reversed = minimum(enumerate(open_pieces)) do (i, piece)
                min(
                    (norm(first(piece) - tail), i, false),
                    (norm(last(piece) - tail), i, true),
                )
            end
            # The loop is complete once its own start is nearer than any other piece.
            length(loop) > 2 && norm(first(loop) - tail) < gap && break
            piece = popat!(open_pieces, i)
            append!(loop, reversed ? reverse!(piece) : piece)
        end
        push!(loops, loop)
    end
    return loops
end

"A piece is closed when the gap between its ends is no wider than its point spacing."
function _is_closed(piece)
    length(piece) > 2 || return false
    step = maximum(i -> norm(piece[i + 1] - piece[i]), 1:(length(piece) - 1))
    return norm(last(piece) - first(piece)) <= 1.5 * step
end

"""
    SegmentQuadtree(bnd::PointBoundary{𝔼{2}}; kwargs...)

Build the 2D geometry index from a `PointBoundary`: each surface is one closed
loop of points ordered around the loop (any orientation), or an open piece of
one, in which case the pieces are joined end to end. Multiple loops describe multiply-connected domains — outer boundary plus holes,
resolved automatically by nesting parity.
"""
function SegmentQuadtree(bnd::PointBoundary{𝔼{2}, C}; kwargs...) where {C}
    T = CoordRefSystems.mactype(C)
    lu = Unitful.unit(lentype(C))
    loops = [[_extract_vertex(T, p, lu) for p in loop] for loop in _closed_loops(bnd)]
    return SegmentQuadtree(loops; len_unit = lu, kwargs...)
end
