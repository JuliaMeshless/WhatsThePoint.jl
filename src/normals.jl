"""
    compute_normals(points::AbstractVector{<:Point}; k = 5)
    compute_normals(surf::PointSurface; k = 5)

Estimate unit normals of points sampled from a surface (a curve in 2D) by principal component
analysis of each point's `k` nearest points, itself included (Hoppe 1992).

PCA yields an axis, not a direction, so the signs are arbitrary: follow with
[`orient_normals!`](@ref).
"""
function compute_normals(points::AbstractVector{<:Point{𝔼{N}}}; k::Integer = 5) where {N}
    neighborhoods = _neighborhoods(points, k)
    return tmap(ids -> _compute_normal(points[ids]), neighborhoods)
end
compute_normals(surf::PointSurface{𝔼{N}}; k::Integer = 5) where {N} = compute_normals(points(surf); k)

function _compute_normal(points::AbstractVector{<:Point{𝔼{N}}}) where {N}
    v = map(x -> ustrip.(x), to.(points))
    _, Q = eigen(Symmetric(cov(v)))
    return SVector(Q[:, 1])
end

"""
    update_normals!(surf::PointSurface; k = 5) -> surf
    update_normals!(boundary::PointBoundary; k = 5) -> boundary
    update_normals!(cloud::PointCloud; k = 5) -> cloud

Recompute normals in place after the points have changed. Each new normal keeps to the side the
previous one pointed to, so an oriented surface stays oriented.
"""
function update_normals!(surf::PointSurface{𝔼{N}}; k::Integer = 5) where {N}
    normals = normal(surf)
    for (i, n) in enumerate(compute_normals(points(surf); k))
        normals[i] = n ⋅ normals[i] < zero(eltype(n)) ? -n : n
    end
    return surf
end

function update_normals!(x::Union{PointBoundary, PointCloud}; k::Integer = 5)
    foreach(surf -> update_normals!(surf; k), surfaces(x))
    return x
end

"""
    orient_normals!(normals, points; k = 5) -> normals
    orient_normals!(surf::PointSurface; k = 5) -> surf
    orient_normals!(boundary::PointBoundary; k = 5) -> boundary
    orient_normals!(cloud::PointCloud; k = 5) -> cloud

Flip normals in place so that they consistently point outward (Hoppe 1992).

The sign is propagated along a minimum spanning tree of the `k`-nearest-neighbor graph, whose
edges prefer near-parallel normals. It starts at the point with the largest last coordinate,
where the outward normal must point up. A boundary or cloud is oriented as a whole: one
surface alone, such as the bottom of a box, does not reveal which side is outside.

When the graph falls apart into separate pieces, each is oriented as an outer boundary. For a
cavity inside a solid, flip its normals afterwards.
"""
function orient_normals!(
        normals::AbstractVector{<:AbstractVector},
        points::AbstractVector{<:Point{𝔼{N}}};
        k::Integer = 5,
    ) where {N}
    length(normals) == length(points) || throw(
        DimensionMismatch("got $(length(normals)) normals for $(length(points)) points")
    )
    tree = _minimum_spanning_forest(normals, _neighborhoods(points, k))
    height = map(p -> last(to(p)), points)

    visited = falses(length(points))
    stack = Int[]
    for start in sortperm(height; rev = true)
        visited[start] && continue
        visited[start] = true
        n = normals[start]
        last(n) < zero(last(n)) && (normals[start] = -n)
        push!(stack, start)
        while !isempty(stack)
            i = pop!(stack)
            for j in Graphs.neighbors(tree, i)
                visited[j] && continue
                visited[j] = true
                d = normals[i] ⋅ normals[j]
                d < zero(d) && (normals[j] = -normals[j])
                push!(stack, j)
            end
        end
    end
    return normals
end

function orient_normals!(surf::PointSurface{𝔼{N}}; k::Integer = 5) where {N}
    orient_normals!(normal(surf), points(surf); k)
    return surf
end

function orient_normals!(boundary::PointBoundary{𝔼{N}}; k::Integer = 5) where {N}
    normals = orient_normals!(normal(boundary), points(boundary); k)
    offset = 0
    for surf in surfaces(boundary)
        ids = offset .+ (1:length(surf))
        normal(surf) .= view(normals, ids)
        offset += length(surf)
    end
    return boundary
end

function orient_normals!(cloud::PointCloud{𝔼{N}}; k::Integer = 5) where {N}
    orient_normals!(boundary(cloud); k)
    return cloud
end

"""
    _minimum_spanning_forest(normals, neighborhoods) -> SimpleGraph

Kruskal's algorithm on the neighbor graph with edge weights `1 - |nᵢ ⋅ nⱼ|`.
"""
function _minimum_spanning_forest(normals, neighborhoods)
    n = length(normals)
    unit_free = map(v -> ustrip.(v), normals)
    edges = Tuple{Int, Int}[]
    for (i, ids) in enumerate(neighborhoods), j in ids
        i == j || push!(edges, minmax(i, j))
    end
    unique!(sort!(edges))
    order = sortperm(map(((i, j),) -> 1 - abs(unit_free[i] ⋅ unit_free[j]), edges))

    parent = collect(1:n)
    function root(i)
        while parent[i] != i
            parent[i] = parent[parent[i]]
            i = parent[i]
        end
        return i
    end

    forest = SimpleGraph(n)
    for e in order
        i, j = edges[e]
        ri, rj = root(i), root(j)
        ri == rj && continue
        parent[ri] = rj
        add_edge!(forest, i, j)
    end
    return forest
end

"""
    _estimate_areas(points; k = 12) -> Vector

Surface area (length in 2D) each point stands for, from the distance `r` to its `k`th neighbor:
a disk of area `πr²` holds about `k` points.
"""
function _estimate_areas(points::AbstractVector{<:Point{𝔼{N}, C}}; k::Integer = N == 2 ? 2 : 12) where {N, C}
    len_unit = Unitful.unit(lentype(C))
    T = CoordRefSystems.mactype(C)
    k = min(k, length(points) - 1)
    k < 1 && return fill(zero(T) * len_unit^(N - 1), length(points))
    _, dists = _knn(points, k)
    ball(r) = N == 2 ? 2r : T(π) * r^2
    return map(d -> ball(last(d)) / k * len_unit^(N - 1), dists)
end
