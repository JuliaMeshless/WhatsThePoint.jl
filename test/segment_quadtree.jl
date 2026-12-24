# Tests for the 2D geometry index (SegmentQuadtree) and the 2D Orthtree
# discretization path.

@testitem "SegmentQuadtree construction and queries" setup = [CommonImports] begin
    # Unit square, CCW
    square = [SVector(0.0, 0.0), SVector(1.0, 0.0), SVector(1.0, 1.0), SVector(0.0, 1.0)]
    sq = SegmentQuadtree(square)

    @test sq isa SegmentQuadtree
    @test num_segments(sq) == 4
    @test num_leaves(sq) >= 1

    @test isinside(SVector(0.5, 0.5), sq)
    @test !isinside(SVector(1.5, 0.5), sq)
    @test !isinside(SVector(-0.1, -0.1), sq)

    # Point queries near the boundary classify as boundary within tolerance
    @test WhatsThePoint.classify_point(sq, SVector(0.5, 1.0e-12), 1.0e-6) ==
        WhatsThePoint.LEAF_BOUNDARY
end

@testitem "SegmentQuadtree orientation invariance" setup = [CommonImports] begin
    # The same square, clockwise — construction must normalize orientation.
    square_cw = [SVector(0.0, 0.0), SVector(0.0, 1.0), SVector(1.0, 1.0), SVector(1.0, 0.0)]
    sq = SegmentQuadtree(square_cw)
    @test isinside(SVector(0.5, 0.5), sq)
    @test !isinside(SVector(2.0, 0.5), sq)
end

@testitem "SegmentQuadtree multiply-connected domain (hole)" setup = [CommonImports] begin
    outer = [SVector(2.0 * cos(t), 2.0 * sin(t)) for t in range(0, 2pi; length = 65)[1:64]]
    hole = [SVector(0.5 * cos(t), 0.5 * sin(t)) for t in range(0, 2pi; length = 33)[1:32]]
    sq = SegmentQuadtree([outer, hole])

    @test !isinside(SVector(0.0, 0.0), sq)      # inside the hole -> outside domain
    @test isinside(SVector(1.2, 0.0), sq)       # annulus -> inside
    @test !isinside(SVector(2.5, 0.0), sq)      # beyond outer -> outside

    # Hole orientation must not matter either
    sq2 = SegmentQuadtree([outer, reverse(hole)])
    @test !isinside(SVector(0.0, 0.0), sq2)
    @test isinside(SVector(1.2, 0.0), sq2)
end

@testitem "Orthtree discretizes multiply-connected 2D domains" setup = [CommonImports] begin
    # End-to-end annulus: multi-surface PointBoundary (outer circle + hole)
    # through the documented pipeline — Orthtree construction + discretize —
    # with hole/outer orientation resolved by nesting parity.
    using Random
    Random.seed!(77)
    outer_pts = Point.([(2.0 * cos(t), 2.0 * sin(t)) for t in range(0, 2pi; length = 49)[1:48]])
    hole_pts = Point.([(0.8 * cos(t), 0.8 * sin(t)) for t in range(0, 2pi; length = 25)[1:24]])
    outer_surf = first(surfaces(PointBoundary(outer_pts)))
    hole_surf = first(surfaces(PointBoundary(hole_pts)))
    bnd = PointBoundary(LittleDict(:outer => outer_surf, :hole => hole_surf))

    spacing = ConstantSpacing(0.15m)
    alg = Orthtree(bnd)
    cloud = discretize(bnd, spacing; alg)
    vol = WhatsThePoint.volume(cloud)
    @test length(vol) > 100

    # Every volume point lies strictly in the annulus — nothing in the hole,
    # nothing beyond the outer boundary (0.79/2.001 allow for the polygonal
    # approximation of the circles).
    radii = [sqrt(ustrip(to(p)[1])^2 + ustrip(to(p)[2])^2) for p in vol]
    @test all(r -> 0.79 < r < 2.001, radii)
    # Both the inner and outer parts of the annulus actually got filled
    @test minimum(radii) < 1.2
    @test maximum(radii) > 1.6
    # And the geometry index agrees point-by-point
    @test all(isinside(p, alg.geometry) for p in vol)
end

@testitem "SegmentQuadtree degenerate input errors" setup = [CommonImports] begin
    @test_throws ArgumentError SegmentQuadtree([SVector(0.0, 0.0), SVector(1.0, 0.0)])
    collinear = [SVector(0.0, 0.0), SVector(1.0, 0.0), SVector(2.0, 0.0)]
    @test_throws ArgumentError SegmentQuadtree(collinear)
    # Collinear in Float32 too: the area threshold must clear the shoelace's
    # own round-off noise, which the Float64-flavored 1e-10 does not.
    @test_throws ArgumentError SegmentQuadtree(
        [SVector(0.0f0, 0.0f0), SVector(1.0f0, 0.0f0), SVector(2.0f0, 0.0f0)]
    )
    # A loop that collapses to < 3 distinct vertices once duplicates are dropped
    @test_throws ArgumentError SegmentQuadtree(
        [SVector(0.0, 0.0), SVector(1.0, 0.0), SVector(1.0, 0.0), SVector(0.0, 0.0)]
    )
end

@testitem "SegmentQuadtree orientation is origin-independent" setup = [CommonImports] begin
    # The shoelace sum must be centered on the loop: on absolute coordinates a
    # small Float32 loop far from the origin loses its area to cancellation and
    # the orientation — hence which side is inside — becomes round-off noise.
    for off in (0.0f0, 1.0f3, 1.0f5)
        square = [
            SVector(off, off), SVector(off + 1.0f0, off),
            SVector(off + 1.0f0, off + 1.0f0), SVector(off, off + 1.0f0),
        ]
        sq = SegmentQuadtree(square)
        @test isinside(SVector(off + 0.5f0, off + 0.5f0), sq)
        @test !isinside(SVector(off + 1.5f0, off + 0.5f0), sq)
        @test !isinside(SVector(off - 0.5f0, off + 0.5f0), sq)
    end
end

@testitem "SegmentQuadtree accepts explicitly-closed loops" setup = [CommonImports] begin
    # `[p₁, …, pₙ, p₁]` is the standard convention: the closing duplicate must
    # be dropped, not turned into a zero-length segment (which leaves the two
    # coincident seam vertices with half-built pseudonormals).
    open_sq = [SVector(0.0, 0.0), SVector(1.0, 0.0), SVector(1.0, 1.0), SVector(0.0, 1.0)]
    closed_sq = vcat(open_sq, [SVector(0.0, 0.0)])
    @test num_segments(SegmentQuadtree(closed_sq)) == 4
    @test all(!iszero, SegmentQuadtree(closed_sq).index.normal)

    # Sharp corner at the seam: a half-built pseudonormal there misclassifies an
    # angular sector of exterior points as interior. Check against the
    # independent even-odd crossing test.
    wedge = [SVector(0.0, 0.0), SVector(1.0, -0.05), SVector(1.0, 0.05)]
    sq = SegmentQuadtree(vcat(wedge, [wedge[1]]))
    probes = [
        SVector(r * cos(θ), r * sin(θ))
            for r in (0.001, 0.01, 0.05) for θ in range(0, 2pi; length = 73)[1:72]
    ]
    @test all(isinside(p, sq) == WhatsThePoint._point_in_loop(p, wedge) for p in probes)
end

@testitem "SegmentQuadtree degeneracy thresholds scale with the boundary" setup = [CommonImports] begin
    # A small-but-legitimate Float32 domain: segment lengths of 1e-5 coordinate
    # units sit under the old absolute `eps(T)*100` floor, which zeroed every
    # normal and made the whole domain classify as exterior.
    s = 1.0f-5
    sq = SegmentQuadtree(
        [SVector(0.0f0, 0.0f0), SVector(s, 0.0f0), SVector(s, s), SVector(0.0f0, s)]
    )
    @test all(n -> isapprox(norm(n), 1.0f0), sq.index.normal)
    @test isinside(SVector(s / 2, s / 2), sq)
    @test !isinside(SVector(3s, s / 2), sq)

    # Finely sampled Float32 circle: same floor, reached by segment count.
    n = 20_000
    circle = [SVector{2, Float32}(cos(t), sin(t)) for t in range(0, 2pi; length = n + 1)[1:n]]
    qc = SegmentQuadtree(circle)
    @test all(p -> isinside(p, qc), [SVector{2, Float32}(0.5f0 * cos(t), 0.5f0 * sin(t)) for t in range(0, 2pi; length = 64)])
    @test all(p -> !isinside(p, qc), [SVector{2, Float32}(1.5f0 * cos(t), 1.5f0 * sin(t)) for t in range(0, 2pi; length = 64)])
end

@testitem "SegmentQuadtree tolerances are per-loop (multi-scale domains)" setup = [
    CommonImports,
] begin
    # A finely-sampled small hole inside a much larger outer boundary: with
    # one global 8·eps·diag tolerance (Float32 outer diag 1.4e4 → tol 0.013),
    # the hole's 0.006-long segments dedup away — silently decimating the
    # hole 3× coarser, and collapsing it outright at r = 0.02. Each loop must
    # use its own bbox diagonal.
    outer = [
        SVector{2, Float32}(0.0f0, 0.0f0), SVector{2, Float32}(10000.0f0, 0.0f0),
        SVector{2, Float32}(10000.0f0, 10000.0f0), SVector{2, Float32}(0.0f0, 10000.0f0),
    ]
    for r in (0.1f0, 0.02f0)
        hole = [
            SVector{2, Float32}(5000 + r * cos(t), 5000 + r * sin(t))
                for t in range(0.0f0, 2.0f0 * pi; length = 101)[1:100]
        ]
        sq = SegmentQuadtree([outer, hole])
        @test num_segments(sq) == 104
        @test !isinside(SVector{2, Float32}(5000.0f0, 5000.0f0), sq)  # in the hole
        @test isinside(SVector{2, Float32}(5000.0f0 + 10 * r, 5000.0f0), sq)
        @test !isinside(SVector{2, Float32}(10001.0f0, 5000.0f0), sq)
    end
end

@testitem "SegmentQuadtree from PointBoundary" setup = [CommonImports] begin
    pts = Point.([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    bnd = PointBoundary(pts)
    sq = SegmentQuadtree(bnd)
    @test num_segments(sq) == 4
    @test isinside(Point(0.5, 0.5), sq)
    @test !isinside(Point(1.5, 0.5), sq)
end

@testitem "Orthtree discretization in 2D (bridson)" setup = [CommonImports] begin
    using Random
    Random.seed!(42)

    # Star-shaped domain exercises non-convexity
    pts = Point.(
        [
            (cos(t) * (1 + 0.3 * cos(5t)), sin(t) * (1 + 0.3 * cos(5t)))
                for t in range(0, 2pi; length = 121)[1:120]
        ]
    )
    bnd = PointBoundary(pts)
    spacing = ConstantSpacing(0.08m)

    alg = Orthtree(bnd)
    cloud = discretize(bnd, spacing; alg)

    vol = WhatsThePoint.volume(cloud)
    @test length(vol) > 100

    # Every volume point must lie inside the boundary polygon
    sq = alg.geometry
    @test all(isinside(p, sq) for p in vol)

    # Poisson-disk separation: min pairwise distance ≥ bridson_factor · h
    # between volume points (guaranteed by construction; small numerical slack)
    coords = [SVector(ustrip(to(p)[1]), ustrip(to(p)[2])) for p in vol]
    dmin = minimum(
        sqrt(sum(abs2, coords[i] - coords[j]))
            for i in eachindex(coords) for j in (i + 1):length(coords)
    )
    @test dmin >= 0.75 * 0.08 * (1 - 1.0e-9)
end

@testitem "Orthtree 2D respects max_points cap" setup = [CommonImports] begin
    using Random
    Random.seed!(7)
    pts = Point.([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    bnd = PointBoundary(pts)
    spacing = ConstantSpacing(0.05m)
    alg = Orthtree(bnd)
    cloud = @test_logs (:warn, r"truncated") match_mode = :any discretize(
        bnd, spacing; alg, max_points = 20,
    )
    @test length(WhatsThePoint.volume(cloud)) <= 20
end

@testitem "auto min_ratio scales with dimension" setup = [CommonImports] begin
    # 2D boundaries use the n^(1/2) analog of the 3D n^(1/3) heuristic — the
    # cbrt floor on a many-segment loop stops subdivision far too early.
    @test WhatsThePoint._auto_min_ratio(Float64, 10_000, 2) ≈ 1 / 400
    @test WhatsThePoint._auto_min_ratio(Float64, 1_000, 3) ≈ 1 / 40
    @test WhatsThePoint._auto_min_ratio(Float32, 100, 2) isa Float32
end

@testitem "Orthtree 2D preserves the boundary length unit" setup = [CommonImports] begin
    using Random
    Random.seed!(11)
    # `Point(pt...)` on unit-stripped magnitudes attaches metres unconditionally,
    # so a non-metre boundary used to exit with metre-typed, mm-valued points —
    # a CRS mismatch at PointCloud assembly (or a silent 1000× mix).
    pts = Point.([(0.0u"mm", 0.0u"mm"), (10.0u"mm", 0.0u"mm"), (10.0u"mm", 10.0u"mm"), (0.0u"mm", 10.0u"mm")])
    bnd = PointBoundary(pts)
    spacing = ConstantSpacing(1.0u"mm")

    alg = Orthtree(bnd)
    vol = volume(discretize(bnd, spacing; alg, max_points = 60))
    @test length(vol) > 0
    @test all(Unitful.unit(to(p)[1]) == u"mm" for p in vol)
    @test all(p -> isinside(p, alg.geometry), vol)
end

@testitem "2D discretize defaults to Orthtree" setup = [CommonImports] begin
    using Random
    Random.seed!(19)
    circle = Point.([(cos(t), sin(t)) for t in range(0, 2pi; length = 121)[1:120]])
    bnd = PointBoundary(circle)

    # No `alg`: the Poisson-disk Orthtree fill, not the FornbergFlyer height field.
    cloud = discretize(bnd, ConstantSpacing(0.1m))
    vol = volume(cloud)
    @test length(vol) > 100
    coords = [SVector(ustrip(to(p)[1]), ustrip(to(p)[2])) for p in vol]
    dmin = minimum(
        norm(coords[i] - coords[j])
            for i in eachindex(coords) for j in (i + 1):length(coords)
    )
    @test dmin >= 0.75 * 0.1 * (1 - 1.0e-9)

    # A graded spacing through the default path — the combination FornbergFlyer
    # has no method for, so it used to die in a raw MethodError.
    graded = BoundaryLayerSpacing(
        points(bnd); at_wall = 0.03m, bulk = 0.12m, layer_thickness = 0.3m
    )
    @test length(volume(discretize(bnd, graded))) > 0

    # The PointCloud entry point takes the same default (it used to hardcode
    # SlakKosec, so refining a 2D cloud was a MethodError).
    @test length(volume(discretize(PointCloud(bnd), ConstantSpacing(0.1m)))) > 100

    # FornbergFlyer stays available, explicitly
    @test length(volume(discretize(bnd, ConstantSpacing(0.1m); alg = FornbergFlyer(), max_points = 50))) > 0
end

@testitem "2D discretize rejects unusable algorithm/spacing combinations" setup = [
    CommonImports, TestData,
] begin
    pts = Point.([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    bnd = PointBoundary(pts)
    spacing = ConstantSpacing(0.2m)

    @test_throws ArgumentError discretize(bnd, spacing; alg = SlakKosec())
    @test_throws ArgumentError discretize(PointCloud(bnd), spacing; alg = SlakKosec())

    # An Orthtree built from 3D geometry cannot fill a 2D boundary: instructive
    # ArgumentError, not a raw MethodError out of _discretize_volume.
    mesh = import_mesh(TestData.BOX_PATH, m)
    @test_throws ArgumentError discretize(bnd, spacing; alg = Orthtree(mesh))

    # FornbergFlyer has only a ConstantSpacing method
    graded = BoundaryLayerSpacing(
        points(bnd); at_wall = 0.05m, bulk = 0.2m, layer_thickness = 0.3m
    )
    @test_throws ArgumentError discretize(bnd, graded; alg = FornbergFlyer())
end

@testitem "2D fill leaves small holes empty" setup = [CommonImports] begin
    # The hole fits between the corners and center of a node-tree leaf.
    side(a, b) = [Point((a .+ t .* (b .- a))...) for t in range(0, 1; length = 21)[1:20]]
    c = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    square = reduce(vcat, [side(c[i], c[mod1(i + 1, 4)]) for i in 1:4])
    r = 0.04
    for x in (0.5, 0.5 + 0.1275 / 2, 0.3725), seed in 1:10
        hole = [Point(x + r * cos(t), 0.5 + r * sin(t)) for t in range(0, 2π; length = 25)[1:24]]
        bnd = PointBoundary(LittleDict(:outer => PointSurface(square), :hole => PointSurface(hole)))
        Random.seed!(seed)
        pts = points(volume(discretize(bnd, 0.1m)))
        @test all(p -> norm(to(p) - to(Point(x, 0.5))) > 0.99 * r * cos(π / 24) * m, pts)
    end
end
