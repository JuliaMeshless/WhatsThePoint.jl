# k-nearest-neighbor queries among a set of points, on bare coordinates.

_len_unit(points::AbstractVector{<:Point{M, C}}) where {M, C} = Unitful.unit(lentype(C))

"Bare coordinates of `points` in their own length unit."
_coordinates(points::AbstractVector{<:Point}) = map(p -> _raw_point(p, _len_unit(points)), points)

"""
    _neighborhoods(points, k)

Indices of the `k` points nearest to each point, itself included; all points when there are
fewer than `k`.
"""
function _neighborhoods(points::AbstractVector{<:Point}, k::Integer)
    x = _coordinates(points)
    ids, _ = knn(KDTree(x), x, min(k, length(x)))
    return ids
end

"""
    _knn(points, k) -> (indices, distances)

The `k` nearest neighbors of each point, itself excluded, sorted by distance. The point is
recognized by its index: with coincident points it need not be its own first hit.
"""
function _knn(points::AbstractVector{<:Point}, k::Integer)
    n = length(points)
    1 <= k < n || throw(
        ArgumentError("k must be between 1 and $(n - 1) for a set of $n points, got $k")
    )
    x = _coordinates(points)
    ids, dists = knn(KDTree(x), x, k + 1)
    neighbor_ids = [Vector{Int}(undef, k) for _ in 1:n]
    neighbor_dists = [Vector{eltype(eltype(dists))}(undef, k) for _ in 1:n]
    for i in 1:n
        j = 0
        for (id, d) in zip(ids[i], dists[i])
            (id == i || j == k) && continue
            j += 1
            neighbor_ids[i][j] = id
            neighbor_dists[i][j] = d
        end
    end
    return neighbor_ids, neighbor_dists
end

function Meshes.KNearestSearch(
        cloud::Union{PointCloud, PointBoundary, PointSurface},
        k::Int,
    )
    return KNearestSearch(points(cloud), k)
end

function Meshes.search(
        cloud::Union{PointCloud, PointBoundary, PointSurface},
        method::KNearestSearch,
    )
    return search.(points(cloud), Ref(method))
end

function Meshes.searchdists(
        cloud::Union{PointCloud, PointBoundary, PointSurface},
        method::KNearestSearch,
    )
    return searchdists.(points(cloud), Ref(method))
end
