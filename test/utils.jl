@testitem "_angle SVector{2}" setup = [TestData, CommonImports] begin
    u = SVector(1.0, 0.0)
    v = SVector(0.0, 1.0)
    @test WhatsThePoint._angle(u, v) ≈ 90° atol = 1.0e-10

    u = SVector(1.0, 0.0)
    v = SVector(-1.0, 0.0)
    @test WhatsThePoint._angle(u, v) ≈ 180° atol = 1.0e-10

    u = SVector(1.0, 0.0)
    v = SVector(1.0, 0.0)
    @test WhatsThePoint._angle(u, v) ≈ 0° atol = 1.0e-10

    u = SVector(1.0, 0.0)
    v = SVector(0.0, -1.0)
    @test WhatsThePoint._angle(u, v) ≈ -90° atol = 1.0e-10

    u = SVector(1.0, 1.0)
    v = SVector(-1.0, 1.0)
    @test WhatsThePoint._angle(u, v) ≈ 90° atol = 1.0e-10
end

@testitem "_angle SVector{3}" setup = [TestData, CommonImports] begin
    u = SVector(1.0, 0.0, 0.0)
    v = SVector(0.0, 1.0, 0.0)
    @test WhatsThePoint._angle(u, v) ≈ 90° atol = 1.0e-10

    u = SVector(1.0, 0.0, 0.0)
    v = SVector(-1.0, 0.0, 0.0)
    @test WhatsThePoint._angle(u, v) ≈ 180° atol = 1.0e-10

    u = SVector(1.0, 0.0, 0.0)
    v = SVector(1.0, 0.0, 0.0)
    @test WhatsThePoint._angle(u, v) ≈ 0° atol = 1.0e-10

    u = SVector(1.0, 1.0, 1.0)
    v = SVector(-1.0, -1.0, -1.0)
    @test WhatsThePoint._angle(u, v) ≈ 180° atol = 1.0e-10

    u = SVector(0.0, 0.0, 1.0)
    v = SVector(0.0, 1.0, 0.0)
    @test WhatsThePoint._angle(u, v) ≈ 90° atol = 1.0e-10
end

@testitem "_angle Vec" setup = [TestData, CommonImports] begin
    u = Vec(1.0, 0.0)
    v = Vec(0.0, 1.0)
    @test WhatsThePoint._angle(u, v) ≈ 90° atol = 1.0e-10

    u = Vec(1.0, 0.0)
    v = Vec(-1.0, 0.0)
    @test WhatsThePoint._angle(u, v) ≈ 180° atol = 1.0e-10

    u = Vec(1.0, 0.0, 0.0)
    v = Vec(0.0, 1.0, 0.0)
    @test WhatsThePoint._angle(u, v) ≈ 90° atol = 1.0e-10

    u = Vec(1.0, 1.0, 1.0)
    v = Vec(1.0, 1.0, 1.0)
    @test WhatsThePoint._angle(u, v) ≈ 0° atol = 1.0e-10
end
