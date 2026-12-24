using WhatsThePoint
using Unitful: m
using GLMakie
using GeoIO

mesh = import_mesh(joinpath(@__DIR__, "..", "docs", "src", "assets", "bunny.stl"), m)

# Step 2: (Optional) Preprocess mesh with Meshes.jl
# mesh = refine(mesh)
# mesh = smooth(mesh)
# etc.

# create point boundary from mesh without storing the mesh
boundary = PointBoundary(mesh)
println("Loaded boundary with $(length(boundary)) points")

# Discretize volume with the Orthtree algorithm (bunny is ~86m across, 3m gives good density)
node_gen_alg = Orthtree(mesh)
cloud = discretize(boundary, 3.0m; alg = node_gen_alg)

# Print results
println("Boundary: $(length(boundary)) | Volume: $(length(WhatsThePoint.volume(cloud))) | Total: $(length(cloud))")

visualize(cloud; markersize = 0.3)
