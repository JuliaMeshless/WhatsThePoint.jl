@testitem "metrics of a regular grid" setup = [CommonImports] begin
    using Unitful: mm

    # Unit grid with one point pulled to half a spacing from its neighbor.
    pts = [Point(i * 1.0mm, j * 1.0mm) for i in 0:9 for j in 0:9]
    cloud = PointCloud(PointBoundary(pts), PointVolume([Point(4.5mm, 4.0mm)]))

    result = metrics(cloud; k = 1)
    @test result.separation ≈ 0.5mm
    @test result.fill ≈ 1.0mm
    @test result.mesh_ratio ≈ 2
    @test result.min ≈ result.avg

    # `k` counts neighbors, not the point itself: a corner has 2 within 1 mm.
    corner_block = PointCloud(PointBoundary([Point(i * 1.0mm, j * 1.0mm) for i in 0:1 for j in 0:1]))
    @test metrics(corner_block; k = 2).max ≈ 1.0mm
    @test metrics(corner_block; k = 3).max ≈ sqrt(2) * mm
    @test_throws ArgumentError metrics(corner_block; k = 4)
end

@testitem "spacing_metrics measures d_NN against the target" setup = [CommonImports] begin
    grid = [Point(1.0 * i, 1.0 * j) for i in 0:19 for j in 0:19]
    cloud = PointCloud(PointBoundary(grid))

    exact = spacing_metrics(cloud, 1.0m)
    @test exact.mean_dnn_h ≈ 1
    @test exact.cv < 1.0e-12
    @test exact.p05 ≈ exact.p50 ≈ exact.p95 ≈ 1
    # Interior points have 4 neighbors at 1 and none before √2 > 1.4.
    @test 3.5 < exact.coordination < 4

    @test spacing_metrics(cloud, 2.0m).mean_dnn_h ≈ 0.5
    @test spacing_metrics(cloud, 1.0m; coord_radius = 1.5).coordination > 7

    # Halving the target on one side doubles the ratio there.
    split = spacing_metrics(cloud, p -> to(p)[1] < 9.5m ? 1.0m : 0.5m)
    @test split.mean_dnn_h ≈ 1.5
    @test split.cv > 0.3
end

@testitem "repel improves spacing_metrics" setup = [CommonImports, OctreeTestData] begin
    mesh = OctreeTestData.unit_cube_mesh()
    h = 0.1m
    cloud = discretize(PointBoundary(mesh, h; rng = Xoshiro(1)), h; alg = Orthtree(mesh), rng = Xoshiro(2))
    before = spacing_metrics(cloud, h)
    for after in (
            spacing_metrics(repel(cloud, h; max_iters = 50), h),
            spacing_metrics(repel(cloud, h, TriangleOctree(mesh); max_iters = 50), h),
        )
        @info "repel" before.cv after.cv before.mean_dnn_h after.mean_dnn_h
        @test after.mean_dnn_h > before.mean_dnn_h
        @test after.p05 >= 0.95 * before.p05
    end
end
