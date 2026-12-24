@testitem "Normals 2D" setup = [TestData, CommonImports] begin
    circle2D = Point.([(cos(θ), sin(θ)) for θ in 0:(π / 4):(7π / 4)])
    n = SVector(0.0, 1.0)
    e = SVector(1.0, 0.0)
    s = SVector(0.0, -1.0)
    w = SVector(-1.0, 0.0)
    ne = ones(SVector{2}) * sqrt(2) / 2
    sw = -ones(SVector{2}) * sqrt(2) / 2
    nw = SVector(-sqrt(2) / 2, sqrt(2) / 2)
    se = SVector(sqrt(2) / 2, -sqrt(2) / 2)
    correct_normals = (e, ne, n, nw, w, sw, s, se)
    test_normals = [(n, -n) for n in correct_normals]

    @test any((WhatsThePoint._compute_normal(circle2D[2:4]),) .≈ (n, -n))
    @test any((WhatsThePoint._compute_normal(circle2D[1:3]),) .≈ (ne, -ne))

    k = 3
    computed_normals = compute_normals(circle2D; k)

    @test all([any((computed_normals[i],) .≈ n) for (i, n) in enumerate(test_normals)])
    orient_normals!(computed_normals, circle2D; k = k)
    @test all(computed_normals .≈ correct_normals)

    # Test compute_normals with PointSurface
    placeholder_normals = [zero(SVector{2, Float64}) for _ in circle2D]
    surf = PointSurface(circle2D, placeholder_normals)

    computed_surf = compute_normals(surf; k = k)
    @test length(computed_surf) == length(surf)
    @test all([any((computed_surf[i],) .≈ n) for (i, n) in enumerate(test_normals)])

    # Test orient_normals! with PointCloud
    cloud = PointCloud(PointBoundary(circle2D))
    orient_normals!(cloud; k = k)  # Orient first to get consistent starting state
    original_normals = copy(normal(cloud[:surface1]))

    normals_ref = normal(cloud[:surface1])
    for i in eachindex(normals_ref)
        normals_ref[i] = normalize(randn(SVector{2, Float64}))
    end
    @test !(normal(cloud[:surface1]) ≈ original_normals)

    update_normals!(cloud[:surface1]; k = k)
    orient_normals!(cloud; k = k)
    @test normal(cloud[:surface1]) ≈ original_normals
end

@testitem "Normals 3D" setup = [TestData, CommonImports] begin
    tri3d = Point.([(1, 0, 0), (0, 1, 0), (0, 0, 1)])
    n = ones(SVector{3}) * sqrt(3) / 3
    computed_normal = WhatsThePoint._compute_normal(tri3d)
    @test any(Ref(computed_normal) .≈ (n, -n))

    N = 100
    ids = 0.0:(N .+ 0.5)
    ϕ = @. acos(1 - 2 * ids / N)
    θ = @. π * (1 + sqrt(5)) * ids
    x = @. cos(θ) * sin(ϕ)
    y = @. sin(θ) * sin(ϕ)
    z = @. cos(ϕ)
    sphere3d = Point.(x, y, z)
    correct_normals = SVector.(x, y, z)
    test_normals = [[n, -n] for n in correct_normals]

    k = 5
    computed_normals = compute_normals(sphere3d; k)

    @test all(
        [
            any(WhatsThePoint._angle.((computed_normals[i],), n) .< 10 * π / 180) for
                (i, n) in enumerate(test_normals)
        ]
    )
    orient_normals!(computed_normals, sphere3d; k = 5)
    @test all(WhatsThePoint._angle.(computed_normals, correct_normals) .< 10 * π / 180)

    # Test compute_normals with PointSurface
    placeholder_normals = [zero(SVector{3, Float64}) for _ in sphere3d]
    surf = PointSurface(sphere3d, placeholder_normals)

    computed_surf = compute_normals(surf; k = k)
    @test length(computed_surf) == length(surf)
    @test all(
        [
            any(WhatsThePoint._angle.((computed_surf[i],), n) .< 10 * π / 180) for
                (i, n) in enumerate(test_normals)
        ]
    )

    # Test orient_normals! with PointCloud
    cloud = PointCloud(PointBoundary(sphere3d))
    orient_normals!(cloud; k = k)  # Orient first to get consistent starting state
    original_normals = copy(normal(cloud[:surface1]))

    normals_ref = normal(cloud[:surface1])
    for i in eachindex(normals_ref)
        normals_ref[i] = normalize(randn(SVector{3, Float64}))
    end
    @test !(normal(cloud[:surface1]) ≈ original_normals)

    update_normals!(cloud[:surface1]; k = k)
    orient_normals!(cloud; k = k)
    @test all(
        WhatsThePoint._angle.(normal(cloud[:surface1]), original_normals) .< 10 * π / 180,
    )
end

@testitem "update_normals!" setup = [TestData, CommonImports] begin
    circle2D = Point.([(cos(θ), sin(θ)) for θ in 0:(π / 4):(7π / 4)])

    k = 3
    surf = PointSurface(circle2D; k = k)

    original_normals = copy(normal(surf))

    normals_ref = normal(surf)
    for i in eachindex(normals_ref)
        normals_ref[i] = normalize(randn(SVector{2, Float64}))
    end

    @test !(normal(surf) ≈ original_normals)

    update_normals!(surf; k = k)
    orient_normals!(surf)

    @test normal(surf) ≈ original_normals
end

@testitem "normals point out of a boundary built from bare points" setup = [CommonImports] begin
    circle = Point.([(cos(θ), sin(θ)) for θ in range(0, 2π; length = 101)[1:100]])
    bnd = PointBoundary(circle)
    @test all(n ⋅ ustrip.(to(p)) > 0 for (n, p) in zip(normal(bnd), circle))
    @test sum(area(bnd)) ≈ 2π * m rtol = 0.01
end

@testitem "orient_normals! orients a split boundary as a whole" setup = [CommonImports, OctreeTestData] begin
    # The highest point of a cube's bottom face says nothing about which side is outside.
    bnd = PointBoundary(OctreeTestData.unit_cube_mesh(), 0.1m)
    split_surface!(bnd, 75°)
    @test length(names(bnd)) == 6
    outward(b) = all(n ⋅ (ustrip.(to(p)) .- 0.5) > 0 for (n, p) in zip(normal(b), points(b)))
    @test outward(bnd)
    orient_normals!(bnd)
    @test outward(bnd)
    update_normals!(bnd)
    @test outward(bnd)
end

@testitem "orient_normals! reaches every disconnected piece" setup = [CommonImports] begin
    circle(x0) = Point.([(x0 + cos(θ), sin(θ)) for θ in range(0, 2π; length = 51)[1:50]])
    pts = vcat(circle(0.0), circle(10.0))
    normals = orient_normals!(compute_normals(pts), pts)
    centers = vcat(fill(SVector(0.0, 0.0), 50), fill(SVector(10.0, 0.0), 50))
    @test all(n ⋅ (ustrip.(to(p)) - c) > 0 for (n, p, c) in zip(normals, pts, centers))
end
