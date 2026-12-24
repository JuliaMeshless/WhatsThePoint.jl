<p align="center">
  <img src="docs/src/assets/logo.svg" alt="WhatsThePoint.jl logo" width="160">
</p>

<h1 align="center">WhatsThePoint.jl</h1>

<p align="center"><em>Generate, optimize, and connect point clouds for meshless PDE methods.</em></p>

<p align="center">
  <a href="https://github.com/JuliaMeshless/WhatsThePoint.jl/actions/workflows/CI.yml?query=branch%3Amain"><img src="https://github.com/JuliaMeshless/WhatsThePoint.jl/actions/workflows/CI.yml/badge.svg?branch=main" alt="Build Status"></a>
  <a href="https://JuliaMeshless.github.io/WhatsThePoint.jl/stable"><img src="https://img.shields.io/badge/docs-stable-blue.svg" alt="Stable Docs"></a>
  <a href="https://JuliaMeshless.github.io/WhatsThePoint.jl/dev"><img src="https://img.shields.io/badge/docs-dev-blue.svg" alt="Dev Docs"></a>
  <a href="https://github.com/JuliaMeshless/WhatsThePoint.jl/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT License"></a>
  <a href="https://codecov.io/gh/JuliaMeshless/WhatsThePoint.jl"><img src="https://codecov.io/gh/JuliaMeshless/WhatsThePoint.jl/graph/badge.svg?token=S3BQ5FIULZ" alt="Coverage"></a>
</p>

![Pipeline: sample the surface, fill the volume, connect meshless stencils](docs/src/assets/hero-banner.png)

Meshless methods — RBF-FD, generalized finite differences, SPH — need well-distributed point clouds with neighbor connectivity, but getting from a CAD surface to solver-ready points is tedious. WhatsThePoint.jl handles the complete pipeline: surface import, volume discretization, distribution optimization, and stencil connectivity, in a few lines of Julia. Part of the [JuliaMeshless](https://github.com/JuliaMeshless) organization.

**[Full documentation](https://JuliaMeshless.github.io/WhatsThePoint.jl/stable)**

> [!NOTE]
> WhatsThePoint.jl is under active development. The API may change before v1.0.

## Installation

```julia
] add WhatsThePoint
```

## Quick Example

```julia
using WhatsThePoint
using Unitful: mm, °

# Import a surface mesh — the unit says what the file's raw numbers mean
mesh = import_mesh("model.stl", mm)
boundary = PointBoundary(mesh)

# Split surfaces by normal angle
split_surface!(boundary, 75°)

# Generate volume points
spacing = ConstantSpacing(1mm)
cloud = discretize(boundary, spacing; alg=Orthtree(mesh))

# Optimize point distribution (optional)
cloud = repel(cloud, spacing; β=0.2, max_iters=1000)

# Add point connectivity
cloud = set_topology(cloud, KNNTopology, 21)

# Visualize
using GLMakie
visualize(cloud; markersize=0.15)
```

<p align="center">
  <img src="docs/src/assets/pipeline.gif" alt="Build-up of the meshless pipeline on the Stanford bunny: surface sampling, volume fill, node repulsion, stencil connectivity" width="480">
</p>

## Features

**Generate**

- **Spacing guidance** — `suggest_spacing` probes a geometry and recommends a baseline node spacing before you generate anything
- **Surface import** from STL and other mesh formats via [GeoIO.jl](https://github.com/JuliaEarth/GeoIO.jl) with **explicit units** (mesh files carry none — `import_mesh("part.stl", u"mm")` says what the numbers mean), plus **Poisson-disk surface sampling** (`PointBoundary(mesh, spacing)`) at a prescribed spacing
- **Volume discretization** with multiple algorithms: `SlakKosec` and `VanDerSandeFornberg` (3D), `FornbergFlyer` (2D), and `Orthtree` (2D & 3D) — spacing-driven adaptive fill with graded Poisson-disk fronts
- **Normal computation and orientation** using PCA with MST+DFS consistent orientation (Hoppe 1992)

**Optimize**

- **Node repulsion** for optimizing point distributions (Miotti 2023), with boundary-aware projection and quality-based stopping
- **Distribution quality metrics** — `metrics`, `spacing_metrics` (separation, fill, mesh ratio, d_NN/h statistics)

**Connect & Export**

- **Point connectivity** with k-nearest neighbor and radius-based topology for meshless stencils
- **Visualization** with [Makie.jl](https://github.com/MakieOrg/Makie.jl) and **ParaView export** (`export_vtk`, with solution fields)

**Fast & Correct**

- **Orthtree-accelerated spatial queries** (octree in 3D, quadtree in 2D) for fast point-in-volume testing
- **Repeatable** — every random step takes an `rng`
- **Threaded operations** throughout via [OhMyThreads.jl](https://github.com/JuliaFolds2/OhMyThreads.jl)
- **Full unit support** through [Unitful.jl](https://github.com/PainterQubits/Unitful.jl) — mix `mm` and `m` freely
