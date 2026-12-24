@testitem "setindex!" setup = [TestData, CommonImports] begin
    N = 10
    points1 = rand(Point, N)
    b = PointBoundary(points1)

    points2 = rand(Point, N)
    surf2 = PointSurface(points2)
    @test_nowarn b[:newsurface] = surf2
    @test hassurface(b, :newsurface)
    @test points(b[:newsurface]) == points2

    @test_throws ArgumentError b[:newsurface] = surf2

    @test points(b[:surface1]) == points1
end

@testitem "combine_surfaces!" setup = [TestData, CommonImports] begin
    N = 10
    points1 = rand(Point, N)
    points2 = rand(Point, N)
    points3 = rand(Point, N)

    b = PointBoundary(points1)
    b[:surface2] = PointSurface(points2)
    b[:surface3] = PointSurface(points3)

    @test length(namedsurfaces(b)) == 3
    original_total = length(b)

    combine_surfaces!(b, :surface2, :surface3)

    @test length(namedsurfaces(b)) == 2
    @test hassurface(b, :surface1)
    @test hassurface(b, :surface2)
    @test !hassurface(b, :surface3)

    @test length(b) == original_total

    @test length(b[:surface2]) == 2 * N
end

@testitem "combine_surfaces! - multiple surfaces" setup = [TestData, CommonImports] begin
    N = 10
    b = PointBoundary(rand(Point, N))
    b[:surface2] = PointSurface(rand(Point, N))
    b[:surface3] = PointSurface(rand(Point, N))
    b[:surface4] = PointSurface(rand(Point, N))

    original_total = length(b)

    combine_surfaces!(b, :surface2, :surface3, :surface4)

    @test length(namedsurfaces(b)) == 2
    @test hassurface(b, :surface1)
    @test hassurface(b, :surface2)
    @test !hassurface(b, :surface3)
    @test !hassurface(b, :surface4)
    @test length(b) == original_total
end

@testitem "combine_surfaces! - nonexistent surface" setup = [TestData, CommonImports] begin
    N = 10
    b = PointBoundary(rand(Point, N))
    b[:surface2] = PointSurface(rand(Point, N))

    @test_throws ArgumentError combine_surfaces!(b, :surface1, :nonexistent)
end

@testitem "split_surface! - single surface" setup = [TestData, CommonImports] begin
    boundary = PointBoundary(TestData.BIFURCATION_PATH, u"m")
    @test length(namedsurfaces(boundary)) == 1

    split_surface!(boundary, 80°)

    @test length(namedsurfaces(boundary)) > 1

    @test length(boundary) == 24780
end

@testitem "split_surface! - by target surface name" setup = [TestData, CommonImports] begin
    boundary = PointBoundary(TestData.BIFURCATION_PATH, u"m")

    split_surface!(boundary, :surface1, 80°)

    @test length(namedsurfaces(boundary)) > 1

    @test length(boundary) == 24780
end

@testitem "split_surface! - by PointSurface object" setup = [TestData, CommonImports] begin
    boundary = PointBoundary(TestData.BIFURCATION_PATH, u"m")
    surf = boundary[:surface1]
    original_length = length(boundary)

    delete!(boundary, :surface1)

    split_surface!(boundary, surf, 80°)

    @test length(namedsurfaces(boundary)) > 1

    @test length(boundary) == original_length
end

@testitem "split_surface! - with PointCloud" setup = [TestData, CommonImports] begin
    using WhatsThePoint: boundary
    cloud = PointCloud(TestData.BIFURCATION_PATH, u"m")
    @test length(namedsurfaces(cloud)) == 1

    split_surface!(cloud, 80°)

    @test length(namedsurfaces(cloud)) > 1

    @test length(boundary(cloud)) == 24780
end

@testitem "split_surface! - multiple surfaces error" setup = [TestData, CommonImports] begin
    N = 10
    boundary = PointBoundary(rand(Point, N))
    boundary[:surface2] = PointSurface(rand(Point, N))

    @test length(namedsurfaces(boundary)) == 2
    @test_throws ArgumentError split_surface!(boundary, 80°)
end

@testitem "split_surface! - nonexistent surface error" setup = [TestData, CommonImports] begin
    N = 10
    boundary = PointBoundary(rand(Point, N))

    @test_throws ArgumentError split_surface!(boundary, :nonexistent, 80°)
end

@testitem "split_surface! - different angles" setup = [TestData, CommonImports] begin
    boundary1 = PointBoundary(TestData.BIFURCATION_PATH, u"m")
    boundary2 = PointBoundary(TestData.BIFURCATION_PATH, u"m")

    split_surface!(boundary1, 45°)
    split_surface!(boundary2, 60°)

    n_surfaces_45 = length(namedsurfaces(boundary1))
    n_surfaces_60 = length(namedsurfaces(boundary2))

    @test n_surfaces_45 >= n_surfaces_60
    @test n_surfaces_45 > 1
end

@testitem "split_surface! - custom k parameter" setup = [TestData, CommonImports] begin
    boundary = PointBoundary(TestData.BIFURCATION_PATH, u"m")

    @test_nowarn split_surface!(boundary, 80°; k = 15)
    @test length(namedsurfaces(boundary)) > 1
end

@testitem "surface operations integration" setup = [TestData, CommonImports] begin
    boundary = PointBoundary(TestData.BIFURCATION_PATH, u"m")
    original_length = length(boundary)

    split_surface!(boundary, 80°)
    num_surfaces_after_split = length(namedsurfaces(boundary))
    @test num_surfaces_after_split > 1

    surface_names = collect(names(boundary))
    @test length(surface_names) == num_surfaces_after_split

    if length(surface_names) >= 2
        combine_surfaces!(boundary, surface_names[1], surface_names[2])
        @test length(namedsurfaces(boundary)) == num_surfaces_after_split - 1
    end

    @test length(boundary) == original_length
end

@testitem "surface operations leave other clouds alone" setup = [CommonImports, OctreeTestData] begin
    bnd = PointBoundary(OctreeTestData.unit_cube_mesh(), 0.1m)
    pts = copy(points(bnd))
    first_cloud = set_topology(PointCloud(bnd), KNNTopology, 5)
    second_cloud = set_topology(first_cloud, KNNTopology, 8)
    kept_neighbors = deepcopy(neighbors(second_cloud))

    split_surface!(first_cloud, 75°)
    normal(first_cloud[:surface1]) .*= -1
    @test length(names(first_cloud)) == 6
    @test names(second_cloud) == [:surface1]
    @test points(second_cloud) == pts == points(bnd)
    @test normal(second_cloud) == normal(bnd)
    @test neighbors(second_cloud) == kept_neighbors
end

@testitem "a cloud's topology follows split and combine" setup = [CommonImports, OctreeTestData] begin
    using WhatsThePoint: topology
    cloud = set_topology(PointCloud(PointBoundary(OctreeTestData.unit_cube_mesh(), 0.1m)), KNNTopology, 6)
    current(c) = neighbors(c) == neighbors(set_topology(c, KNNTopology, 6))
    split_surface!(cloud, 75°)
    @test current(cloud)
    combine_surfaces!(cloud, :surface2, :surface5)
    @test names(cloud) == [:surface1, :surface2, :surface3, :surface4, :surface6]
    @test current(cloud)
end

@testitem "split_surface! on a surface smaller than k" setup = [CommonImports] begin
    pts = [Point(0.1 * i, 0.0, 0.0) for i in 1:5]
    bnd = PointBoundary(pts, fill(SVector(0.0, 0.0, 1.0), 5), fill(0.01m^2, 5))
    split_surface!(bnd, 75°)
    @test points(bnd) == pts
end

@testitem "a 2D loop split into sides can still be filled" setup = [CommonImports] begin
    side(a, b) = [Point((a .+ t .* (b .- a))...) for t in range(0.025, 0.975; length = 20)]
    c = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    loop = reduce(vcat, [side(c[i], c[mod1(i + 1, 4)]) for i in 1:4])
    # Start in the middle of a side, so that one piece spans the seam.
    loop = circshift(loop, 10)
    bnd = PointBoundary(
        loop, reduce(vcat, [fill(SVector(n), 20) for n in ((0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0))])[mod1.((1:80) .- 10, 80)],
        fill(0.05m, 80),
    )
    split_surface!(bnd, 45°)
    @test length(names(bnd)) == 4
    @test length(WhatsThePoint._closed_loops(bnd)) == 1
    @test isinside(Point(0.5, 0.5), bnd)
    @test length(volume(discretize(bnd, 0.1m))) > 50
end
