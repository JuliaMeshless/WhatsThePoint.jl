# Tests for Orthtree discretization algorithm helpers

@testitem "Orthtree invalid alpha throws" setup = [CommonImports, OctreeTestData] begin
    mesh = OctreeTestData.unit_cube_mesh()

    @test_throws ArgumentError Orthtree(mesh; alpha = -1.0)
    @test_throws ArgumentError Orthtree(mesh; alpha = 0.0)
end

@testitem "minimum_spacing methods" setup = [CommonImports, OctreeTestData] begin
    using WhatsThePoint: minimum_spacing, AbstractSpacing

    # ConstantSpacing
    @test minimum_spacing(ConstantSpacing(2.5m)) ≈ 2.5m

    # BoundaryLayerSpacing
    mesh = OctreeTestData.unit_cube_mesh()
    bnd = PointBoundary(mesh)
    bls = BoundaryLayerSpacing(
        WhatsThePoint.points(bnd);
        at_wall = 0.3m,
        bulk = 3.0m,
        layer_thickness = 1.5m,
    )
    @test minimum_spacing(bls) ≈ 0.3m

    # Fallback for unknown spacing type
    struct CustomSpacing <: AbstractSpacing end
    @test minimum_spacing(CustomSpacing()) === nothing
end
