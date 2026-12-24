@testitem "isinside 2D Vector{Point}" setup = [TestData, CommonImports] begin
    pts = Point.([(0, 0), (1, 0), (1, 1), (0, 1)])
    @test isinside(Point(0.5, 0.5), pts)
    @test !isinside(Point(0.5, 1.5), pts)
    @test !isinside(Point(0.5, 1 + eps()), pts)
end

@testitem "isinside 2D AbstractVector{Point}" setup = [TestData, CommonImports] begin
    points = Point.([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

    @test isinside(Point(0.5, 0.5), points)
    @test !isinside(Point(1.5, 0.5), points)
    @test !isinside(Point(0.5, -0.5), points)
end

@testitem "isinside 2D PointSurface" setup = [TestData, CommonImports] begin
    points = Point.([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)])
    normals = [[0.0, -1.0] * m for _ in 1:4]
    areas = [0.5, 0.5, 0.5, 0.5] * m
    surf = PointSurface(points, normals, areas)

    @test isinside(Point(1.0, 1.0), surf)
    @test !isinside(Point(3.0, 1.0), surf)
    @test !isinside(Point(1.0, -1.0), surf)
end

@testitem "isinside 2D PointCloud" setup = [TestData, CommonImports] begin
    points = Point.([(0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (0.0, 3.0)])
    normals = [[0.0, -1.0] * m for _ in 1:4]
    areas = [0.75, 0.75, 0.75, 0.75] * m
    boundary = PointBoundary(points, normals, areas)
    cloud = PointCloud(boundary)

    @test isinside(Point(1.5, 1.5), cloud)
    @test !isinside(Point(4.0, 1.5), cloud)
    @test !isinside(Point(1.5, -1.0), cloud)
end

@testitem "isinside 2D throws on unordered points" setup = [TestData, CommonImports] begin
    pts = Point.([(0, 0), (1, 1), (1, 0), (0, 1)])
    @test_throws ArgumentError isinside(Point(0.5, 0.5), pts)
end

@testitem "isinside 2D throws on too few points" setup = [TestData, CommonImports] begin
    pts = Point.([(0, 0), (1, 0)])
    @test_throws ArgumentError isinside(Point(0.5, 0.5), pts)
end

@testitem "isinside 3D PointBoundary" setup = [TestData, CommonImports] begin
    boundary = PointBoundary(TestData.BOX_PATH, u"m")
    @test isinside(Point(0.5, 0.5, 0.5), boundary)
    @test !isinside(Point(0.5, 0.5, -0.5), boundary)
    @test !isinside(Point(0.5, 0.5, -0.001), boundary)
end

@testitem "isinside 3D PointCloud" setup = [TestData, CommonImports] begin
    boundary = PointBoundary(TestData.BOX_PATH, u"m")
    cloud = PointCloud(boundary)

    @test isinside(Point(12.5, 12.5, 12.5), cloud)
    @test !isinside(Point(12.5, 12.5, -10.0), cloud)
    @test !isinside(Point(30.0, 12.5, 12.5), cloud)
end

@testitem "isinside 3D PointSurface MethodError" setup = [TestData, CommonImports] begin
    boundary = PointBoundary(TestData.BOX_PATH, u"m")
    surf = boundary[:surface1]

    @test_throws MethodError isinside(Point(12.5, 12.5, 12.5), surf)
end

@testitem "isinside 2D PointBoundary" setup = [CommonImports] begin
    # Large enough that a 3D solid-angle kernel would call the center outside.
    circle(r, c = (0.0, 0.0); n = 100) =
        Point.([(c[1] + r * cos(θ), c[2] + r * sin(θ)) for θ in range(0, 2π; length = n + 1)[1:n]])
    @test isinside(Point(0.0, 0.0), PointBoundary(circle(10.0)))

    # A loop inside another is a hole.
    holed = PointBoundary(
        LittleDict(:outer => PointSurface(circle(1.0)), :hole => PointSurface(circle(0.3, (0.4, 0.0))))
    )
    for domain in (holed, PointCloud(holed))
        @test isinside(Point(-0.4, 0.0), domain)
        @test !isinside(Point(0.4, 0.0), domain)
        @test isinside([Point(-0.4, 0.0), Point(0.4, 0.0)], domain) == [true, false]
    end
end

@testitem "2D loop given as open pieces in any order" setup = [CommonImports] begin
    side(a, b) = [Point((a .+ t .* (b .- a))...) for t in range(0, 1; length = 11)[1:10]]
    c = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    sides = [side(c[i], c[mod1(i + 1, 4)]) for i in 1:4]
    pieces = (sides[3], reverse(sides[1]), sides[4], sides[2])
    bnd = PointBoundary(
        LittleDict((Symbol(:side, i) => PointSurface(p) for (i, p) in enumerate(pieces))...)
    )
    @test length(WhatsThePoint._closed_loops(bnd)) == 1
    @test isinside(Point(0.5, 0.5), bnd)
    @test !isinside(Point(1.5, 0.5), bnd)
    vol = points(volume(discretize(bnd, 0.1m)))
    @test length(vol) > 50
    @test all(p -> all(0 .< ustrip.(to(p)) .< 1), vol)
end

@testitem "isinside 3D from bare points" setup = [CommonImports] begin
    # Fibonacci sphere: normals and areas both have to be estimated.
    n = 1000
    pts = map(0:(n - 1)) do i
        φ, θ = acos(1 - 2 * (i + 0.5) / n), π * (1 + sqrt(5)) * i
        Point(cos(θ) * sin(φ), sin(θ) * sin(φ), cos(φ))
    end
    bnd = PointBoundary(pts)
    @test sum(area(bnd)) ≈ 4π * m^2 rtol = 0.1
    @test isinside(Point(0.0, 0.0, 0.0), bnd)
    @test !isinside(Point(0.0, 0.0, 1.5), bnd)

    no_areas = PointBoundary(pts, normal(bnd), zeros(n) * m^2)
    @test_throws ArgumentError isinside(Point(0.0, 0.0, 0.0), no_areas)
end
