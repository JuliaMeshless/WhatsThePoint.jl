# The unit a length is written in must never change a result.

@testitem "spacing units are converted to the geometry's" setup = [CommonImports] begin
    using Unitful: mm, cm

    corners = [Point((p .* 10mm)...) for p in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))]
    bnd = PointBoundary(corners)

    counts = map((1.0mm, 0.1cm, 0.001m)) do h
        Random.seed!(1)
        length(volume(discretize(bnd, h)))
    end
    @test allequal(counts)

    # A 10 mm square at 1 mm holds on the order of 100 points.
    @test 40 < first(counts) < 200

    # A user-defined spacing is called with points in the boundary's unit.
    seen = Set()
    discretize(bnd, p -> (push!(seen, unit(to(p)[1])); 1.0mm))
    @test seen == Set([mm])
end

@testitem "distance-based spacings convert units" setup = [CommonImports] begin
    using Unitful: mm, cm

    pts = [Point(0.0mm, 0.0mm), Point(10.0mm, 0.0mm)]
    p = Point(5.0mm, 0.0mm)
    layer(δ) = BoundaryLayerSpacing(pts; at_wall = 0.1mm, bulk = 1.0mm, layer_thickness = δ)
    @test layer(10.0mm)(p) ≈ layer(1.0cm)(p)
    @test layer(10.0mm)(p) ≈ layer(10.0mm)(Point(0.5cm, 0.0cm))
end

@testitem "octree queries convert units" setup = [CommonImports, OctreeTestData] begin
    using Unitful: mm

    octree = TriangleOctree(OctreeTestData.unit_cube_mesh())
    @test isinside(Point(500.0mm, 500.0mm, 500.0mm), octree)
    @test !isinside(Point(1500.0mm, 500.0mm, 500.0mm), octree)
end

@testitem "repel does not depend on the length unit" setup = [CommonImports] begin
    using Unitful: mm

    relax(u, h) = begin
        corners = [Point((p .* u)...) for p in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))]
        bnd = PointBoundary(corners)
        Random.seed!(2)
        vol = PointVolume([Point((0.1 .+ 0.8 .* rand(2)) .* u...) for _ in 1:40])
        repel(PointCloud(bnd, vol), h; max_iters = 20)
    end
    coords_in_m(cloud) = [ustrip.(m, to(p)) for p in points(volume(cloud))]
    in_m, in_mm = coords_in_m(relax(1m, 0.1m)), coords_in_m(relax(1000mm, 100mm))
    @test length(in_m) == length(in_mm)
    @test all(a ≈ b for (a, b) in zip(in_m, in_mm))
end

@testitem "repel keeps a graded cloud separated" setup = [CommonImports, OctreeTestData] begin
    # A pair force scaled by each point's own spacing pushes the coarse point of the
    # pair harder than the fine one, and the cloud piles up in its coarse region.
    mesh = OctreeTestData.unit_cube_mesh()
    bnd = PointBoundary(mesh, 0.08m)
    spacing = BoundaryLayerSpacing(bnd; at_wall = 0.08m, bulk = 0.2m, layer_thickness = 0.4m)
    Random.seed!(1)
    cloud = discretize(bnd, spacing; alg = Orthtree(mesh; spacing, alpha = 1))

    function closest_volume_pair(c)
        pts = points(volume(c))
        return minimum(
            norm(pts[i] - pts[j]) / min(spacing(pts[i]), spacing(pts[j]))
                for i in eachindex(pts) for j in 1:(i - 1)
        )
    end
    before = closest_volume_pair(cloud)
    @info "closest pair, in units of the finer spacing" before
    for relaxed in (
            repel(cloud, spacing; max_iters = 100),
            repel(cloud, spacing, TriangleOctree(mesh); max_iters = 100),
        )
        after = closest_volume_pair(relaxed)
        @info "after repel" after
        @test after > 0.9 * before
    end
end
