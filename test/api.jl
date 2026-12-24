@testitem "the same rng gives the same cloud" setup = [CommonImports, OctreeTestData] begin
    mesh = OctreeTestData.unit_cube_mesh()
    surface(seed) = PointBoundary(mesh, 0.2m; rng = Xoshiro(seed))
    @test points(surface(1)) == points(surface(1)) != points(surface(2))

    bnd = surface(1)
    square = PointBoundary(Point.([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]))
    octree = TriangleOctree(mesh)
    for (b, alg) in (
            (bnd, Orthtree(octree)), (bnd, SlakKosec(octree)), (bnd, VanDerSandeFornberg()),
            (square, FornbergFlyer()), (square, nothing),
        )
        fill(seed) = points(discretize(b, 0.15m; alg, rng = Xoshiro(seed)))
        @test fill(1) == fill(1) != fill(2)
    end

    # Coincident points are pushed apart in random directions inside the threaded sweep.
    piled = PointCloud(bnd, PointVolume(fill(Point(0.5, 0.5, 0.5), 5)))
    relax(seed) = points(repel(piled, 0.15m, octree; max_iters = 10, kick_after = 2, rng = Xoshiro(seed)))
    @test relax(1) == relax(1) != relax(2)
end

@testitem "a new algorithm needs only fill_volume" setup = [CommonImports, OctreeTestData] begin
    struct OnePoint <: AbstractNodeGenerationAlgorithm end
    WhatsThePoint.fill_volume(
        ::PointCloud{Meshes.𝔼{3}}, ::AbstractSpacing, ::OnePoint; max_points, rng,
    ) = PointVolume([Point(0.5, 0.5, 0.5)])

    bnd = PointBoundary(OctreeTestData.unit_cube_mesh())
    @test length(volume(discretize(bnd, 0.1m; alg = OnePoint()))) == 1
    square = PointBoundary(Point.([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]))
    @test_throws r"2D boundary" discretize(square, 0.1m; alg = OnePoint())
end

@testitem "exports do not collide with Meshes or Makie" begin
    import CairoMakie, Meshes, WhatsThePoint
    function clashes(other)
        shared = intersect(names(WhatsThePoint), names(other))
        return filter(shared) do name
            isdefined(WhatsThePoint, name) && isdefined(other, name) &&
                Base.isexported(WhatsThePoint, name) && Base.isexported(other, name) &&
                getglobal(WhatsThePoint, name) !== getglobal(other, name)
        end
    end
    @test isempty(clashes(Meshes))
    @test isempty(clashes(CairoMakie))
end

@testitem "visualize" setup = [CommonImports, OctreeTestData] begin
    solid = PointCloud(PointBoundary(OctreeTestData.unit_cube_mesh(), 0.3m), PointVolume([Point(0.5, 0.5, 0.5)]))
    square = PointBoundary(Point.([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]))
    @test_throws r"Makie" visualize(1)

    import CairoMakie
    boundary_of = WhatsThePoint.boundary
    for x in (solid, boundary_of(solid), boundary_of(solid)[:surface1], PointCloud(square), square)
        @test visualize(x; markersize = 0.1) isa CairoMakie.Figure
    end
end
