# Tests for TriangleOctree construction

@testitem "TriangleOctree basic construction" setup = [CommonImports, OctreeTestData] begin
    mesh = OctreeTestData.simple_square_mesh()
    octree = TriangleOctree(mesh)

    @test octree isa TriangleOctree
    @test num_triangles(octree.index) == 2
    @test num_triangles(octree) == 2
    @test num_leaves(octree) > 0
end

@testitem "TriangleOctree classification" setup = [CommonImports, OctreeTestData] begin
    using WhatsThePoint: all_leaves

    mesh = OctreeTestData.unit_cube_mesh()

    # Without classification
    octree1 = TriangleOctree(mesh; classify_leaves = false)
    @test octree1.leaf_classification === nothing

    # With classification
    octree2 = TriangleOctree(mesh; classify_leaves = true)
    @test octree2.leaf_classification !== nothing

    # Classification values are valid (0=exterior, 1=boundary, 2=interior)
    for leaf_idx in all_leaves(octree2.tree)
        @test octree2.leaf_classification[leaf_idx] in (0, 1, 2)
    end
end

@testitem "TriangleOctree orientation verification" setup = [CommonImports] begin
    # Mesh with inconsistent normals (flipped faces)
    pts = [
        Point(0.0, 0.0, 0.0), Point(1.0, 0.0, 0.0),
        Point(1.0, 1.0, 0.0), Point(0.0, 1.0, 0.0),
    ]
    connec = [
        connect((1, 2, 3), Meshes.Triangle),  # CCW: +z normal
        connect((1, 4, 3), Meshes.Triangle),   # CW: -z normal (flipped)
    ]
    mesh = SimpleMesh(pts, connec)

    # Should error by default
    @test_throws ArgumentError TriangleOctree(mesh)

    # Can disable check
    octree = TriangleOctree(mesh; verify_orientation = false)
    @test octree isa TriangleOctree
    @test !has_consistent_normals(mesh)
end

@testitem "TriangleOctree from file" setup = [CommonImports, TestData] begin
    if isfile(TestData.BOX_PATH)
        octree = TriangleOctree(import_mesh(TestData.BOX_PATH, u"m"))
        @test octree isa TriangleOctree
        @test num_triangles(octree) == 46786
    else
        @test_skip "box.stl not available"
    end
end

@testitem "TriangleOctree length" setup = [CommonImports, OctreeTestData] begin
    mesh = OctreeTestData.unit_cube_mesh()
    octree = TriangleOctree(mesh)
    @test length(octree) == 12
end

@testitem "isinside with Meshes.jl Point types" setup = [CommonImports, OctreeTestData] begin
    mesh = OctreeTestData.unit_cube_mesh()
    octree = TriangleOctree(mesh; classify_leaves = true)

    # Single Point
    @test isinside(Point(0.5, 0.5, 0.5), octree) == true
    @test isinside(Point(-0.5, 0.5, 0.5), octree) == false

    # Vector of Points
    results = isinside([Point(0.5, 0.5, 0.5), Point(-0.5, 0.5, 0.5)], octree)
    @test results == [true, false]
end

@testitem "TriangleOctree is independent of scale and position" setup = [CommonImports, OctreeTestData] begin
    # A finely tessellated box, so that single triangles are tiny.
    function box(::Type{T}, size, offset) where {T}
        n = 20
        verts, tris = Point[], NTuple{3, Int}[]
        for axis in 1:3, side in (0, n)
            base = length(verts)
            for j in 0:n, i in 0:n
                g = ntuple(d -> d == axis ? side : d == mod1(axis + 1, 3) ? i : j, 3)
                push!(verts, Point((T.(offset .+ size .* g ./ n))...))
            end
            for j in 0:(n - 1), i in 0:(n - 1)
                a = base + j * (n + 1) + i + 1
                b, c, d = a + 1, a + n + 2, a + n + 1
                quad = side == n ? ((a, b, c), (a, c, d)) : ((a, c, b), (a, d, c))
                append!(tris, quad)
            end
        end
        return SimpleMesh([v for v in verts], connect.(tris, Meshes.Triangle))
    end
    for (T, size, offset) in ((Float32, 0.05, 0), (Float64, 1.0e-6, 0), (Float32, 1, 100))
        octree = TriangleOctree(box(T, size, offset))
        at(t) = Point(T.((offset + t * size) .* (1, 1, 1))...)
        @test isinside(at(0.5), octree)
        @test !isinside(at(1.1), octree)
    end
    volume_at(offset) = WhatsThePoint._signed_volume(WhatsThePoint.TriangleIndex(Float32, box(Float32, 1, offset)))
    @test volume_at(1000) ≈ 1 rtol = 1.0e-3
end

@testitem "TriangleOctree treats -0.0 and 0.0 as one coordinate" setup = [CommonImports] begin
    pts = Point.(
        [
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            (-0.0, -0.0, 0.0), (1.0, -0.0, 0.0), (0.0, -0.0, 1.0),
        ]
    )
    tetrahedron = SimpleMesh(
        pts, connect.([(1, 3, 2), (5, 6, 7), (1, 4, 3), (2, 3, 4)], Meshes.Triangle)
    )
    octree = TriangleOctree(tetrahedron)
    Random.seed!(1)
    queries = [1.4 .* rand(3) .- 0.2 for _ in 1:5000]
    @test all(q -> isinside(Point(q...), octree) == (all(q .> 0) && sum(q) < 1), queries)
end
