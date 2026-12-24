"""
    metrics(cloud::PointCloud; k = 20) -> NamedTuple

Distances between the points of a cloud, boundary included:

- `avg`, `std`, `max`, `min` — mean over all points of the respective statistic of the distances
  to a point's `k` nearest neighbors (itself excluded).
- `separation` — the smallest nearest-neighbor distance anywhere in the cloud. Small values
  signal near-coincident points, the source of singular RBF-FD stencils.
- `fill` — the largest nearest-neighbor distance, a proxy for the worst covering gap.
- `mesh_ratio` — `fill / separation` (≥ 1). Closer to 1 means a more uniform cloud; large
  values indicate clusters and voids side by side.
"""
function metrics(cloud::PointCloud; k::Integer = 20)
    _, dists = _knn(points(cloud), k)
    lu = _len_unit(points(cloud))
    separation, fill = extrema(first, dists)
    return (;
        avg = mean(mean, dists) * lu,
        std = mean(std, dists) * lu,
        max = mean(last, dists) * lu,
        min = mean(first, dists) * lu,
        separation = separation * lu,
        fill = fill * lu,
        mesh_ratio = fill / separation,
        k,
    )
end

"""
    spacing_metrics(cloud::PointCloud, spacing; k = 30, coord_radius = 1.4) -> NamedTuple

How well each point's nearest-neighbor distance `d_NN` matches the prescribed spacing `h`:

- `mean_dnn_h` — mean of `d_NN / h` (≈ 0.8 for the default `Orthtree` fill, ≈ 1.0 for `SlakKosec`)
- `cv` — coefficient of variation `std / mean` of `d_NN / h` (lower = more uniform)
- `p05`, `p50`, `p95` — percentiles of `d_NN / h` (tight spread = good)
- `coordination` — mean number of neighbors within `coord_radius * h`, among the `k` nearest
- `k`, `coord_radius`

Use it before and after [`repel`](@ref) to see whether the relaxation helped.
"""
function spacing_metrics(
        cloud::PointCloud{M, C}, spacing::SpacingLike; k::Integer = 30, coord_radius::Real = 1.4,
    ) where {M, C}
    T = CoordRefSystems.mactype(C)
    pts = points(cloud)
    k = min(k, length(pts) - 1)
    _, dists = _knn(pts, k)
    s = _as_spacing(spacing)
    h = map(p -> T(ustrip(_len_unit(pts), s(p))), pts)

    dnn_h = map((d, hᵢ) -> first(d) / hᵢ, dists, h)
    coordination = mean(((d, hᵢ),) -> count(<=(coord_radius * hᵢ), d), zip(dists, h))
    μ = mean(dnn_h)
    p05, p50, p95 = quantile(dnn_h, T[0.05, 0.5, 0.95])
    return (; mean_dnn_h = μ, cv = std(dnn_h) / μ, p05, p50, p95, coordination, k, coord_radius)
end
