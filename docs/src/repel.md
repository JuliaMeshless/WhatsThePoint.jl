```@meta
CurrentModule = WhatsThePoint
```

# Node Repulsion

## Why Repulsion Matters

Meshless PDE methods (RBF-FD, generalized finite differences) are sensitive to point distribution quality. Irregular spacing leads to poorly conditioned interpolation matrices and reduced accuracy. Node repulsion iteratively pushes points apart to achieve a more uniform distribution while respecting the domain boundary.

With the [`Orthtree`](@ref) algorithm's Bridson front, the generated cloud already satisfies the Poisson-disk criterion, so repulsion is optional polish rather than a required pass — the default [`ClippedSpacingForce`](@ref) is built to preserve (never re-pack) such a cloud.

## Usage

There are two methods, selected by dispatch:

### Volume-only (no octree)

```julia
cloud = repel(cloud, spacing; β=0.2, max_iters=1000)
```

Only volume (interior) points move. Boundary points remain fixed. Any volume point pushed outside the domain is filtered out via `isinside`, so the total point count may decrease.

### Boundary-aware (with `TriangleOctree`, 3D only)

```julia
octree = TriangleOctree(import_mesh("model.stl", u"m"))
cloud = repel(cloud, spacing, octree; β=0.2, max_iters=1000)
```

All points (boundary and volume) participate in repulsion. Escaped points are projected back to the nearest mesh triangle, so no points are lost. Boundary points stay with their named surfaces.

### Convergence history

```julia
conv = Float64[]
cloud = repel(cloud, spacing; β=0.2, max_iters=1000, convergence=conv)
```

[`repel`](@ref) returns a new cloud with [`NoTopology`](@ref) since points have moved — call [`set_topology`](@ref) again after repulsion. Pass a `Vector{Float64}` via the `convergence` keyword to collect the convergence history.

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `force_model` | `ClippedSpacingForce(β)` | Force law, any [`RepelForceModel`](@ref) subtype |
| `β` | `0.2` | Repulsion softening — feeds the default `force_model` |
| `α` | `0.05` | Step size, as a fraction of the local spacing (dimensionless) |
| `k` | `20` | Number of nearest neighbors used in repulsion stencil |
| `max_iters` | `1000` | Maximum number of repulsion iterations |
| `tol` | `1e-6` | Convergence tolerance on the force norm (the default force's residual plateaus above it — the quality stops below are the practical criteria) |
| `cv_target` | `0` (off) | Stop once the d_NN/spacing CV reaches this quality (`≈ 0.07` matches direct generation) |
| `stall_after` | `50` | Stop after this many iterations without CV improvement (`0` disables) |
| `kick_after` | `0` (off) | Break balanced standoffs by kicking the frozen closest pair |
| `cull_ratio` | `0` (off) | Post-relaxation near-duplicate safety net; warns whenever it removes anything |
| `deposit_ratio` | `0` (off) | Octree method only: convert escaped volume points into boundary points (emergent surface sampling) |
| `rebuild_every` | `1` | Iterations between k-NN graph rebuilds (larger = cheaper, staler) |

## Force Models

The force law is abstracted through [`RepelForceModel`](@ref) so users can choose
how points interact. All models take a softening parameter `β` and
implement `compute_force(model, u)` where `u = r / s` is the ratio of neighbor
distance to local target spacing.

### ClippedSpacingForce — default

```math
F(u) = \begin{cases} \dfrac{u_0^2 - u^2}{(u^2 + \beta)^2} & u < u_0 \\ 0 & u \ge u_0 \end{cases}
```

[`ClippedSpacingForce`](@ref) is repulsion-only with compact support. Any configuration whose pairwise
distances all exceed `u0·s` is an exact equilibrium — the Poisson-disk
property — so an already-good (blue-noise) cloud is preserved or improved
rather than re-packed. This is the right default for polishing seeded clouds
and for re-relaxation inside a shape-optimization loop.

### InverseDistanceForce

```math
F(u) = \frac{1}{(u^2 + \beta)^2}
```

[`InverseDistanceForce`](@ref) is purely repulsive and monotonically decreasing. This is the original Miotti
(2023) formulation. The force has no root, so equilibrium is reached only
through damping via `α` — the point configuration never stops moving on its
own, which is why a `tol` threshold is needed.

### SpacingEquilibriumForce

```math
F(u) = \frac{1 - u^2}{(u^2 + \beta)^2}
```

[`SpacingEquilibriumForce`](@ref) is zero at `u = 1` (neighbor exactly at the target spacing), positive for `u < 1`
(push apart), negative for `u > 1` (pull together). Caution: the attractive
branch behaves like a cohesion force whose preferred bond length is
unreachable at the prescribed density, so long relaxations slowly condense
the cloud into clusters and voids (rising spacing CV and coordination). Prefer
[`ClippedSpacingForce`](@ref) unless you specifically want gap-filling
attraction.

```julia
cloud = repel(cloud, spacing, octree;
              force_model = SpacingEquilibriumForce(0.2),
              max_iters = 500)
```

### StrongSpacingForce

```math
F(u) = \frac{1 - u^2}{(u^2 + \beta)^\gamma}
```

[`StrongSpacingForce`](@ref) is like [`SpacingEquilibriumForce`](@ref) but with a configurable singularity
strength `γ` (default 3): at small `u` the repulsive core scales as `u^(-2γ)`
instead of `u^(-4)`, strong enough to break balanced standoffs where neighbor
forces cancel the weaker default core. `γ = 2` recovers
[`SpacingEquilibriumForce`](@ref).

## Tuning Guide

- **`β` (repulsion strength):** Values in the range 0.1–0.5 work well for most problems. It softens the force at close range: smaller values push close pairs apart harder, larger values are gentler.
- **`k` (neighbor count):** Should roughly match the stencil size your meshless solver will use. Too small and points only feel local pressure; too large and the computation slows without benefit.
- **`α` (step size):** The default (a point under unit force moves 5% of its local spacing) is conservative. From about 0.2 on, points start to escape the domain. Increase for faster convergence on well-behaved geometries; decrease if points escape.
- **`max_iters`:** 1000 is usually sufficient. Check the convergence vector to see if more iterations are needed.

## Algorithm Details

Each iteration:

1. Rebuild the k-nearest neighbor tree from the current positions (every
   `rebuild_every` iterations)
2. For each point, compute a force from its `k` neighbors using the chosen
   [`RepelForceModel`](@ref). See [Force Models](#Force-Models) above for the
   available laws. The distance to a neighbor is measured in the finer of the
   two points' spacings, so that graded clouds stay graded.
3. Move each point by an adaptive step `α_i = clamp(1/|F_i|, α_min, α)` scaled
   by the local spacing and capped at one spacing unit
4. Constrain points to the domain:
   - **Without octree:** points pushed outside are filtered out at the end via `isinside`
   - **With octree:** boundary points are re-projected onto the mesh; escaped volume points revert, or convert into boundary points when `deposit_ratio > 0`
5. Record the force norm `max_i |F_i|` as the convergence metric, and
   check the stopping criteria: `tol` on the force norm, `cv_target` /
   `stall_after` on the d_NN/spacing coefficient of variation

## Convergence Monitoring

The convergence vector records the force norm `max_i |F_i|` at each iteration:

```julia
conv = Float64[]
cloud = repel(cloud, spacing; β=0.2, max_iters=500, convergence=conv)

println("Final force norm: ", conv[end])
println("Iterations used: ", length(conv))
```

For the default repulsion-only force, the residual of a saturated packing plateaus at a nonzero value rather than decaying to `tol` — that is expected, and it is why the quality-based stops are the practical criteria: `stall_after` (on by default) ends the run once the d_NN/spacing CV stops improving, and `cv_target` stops at an explicit quality (`≈ 0.07` matches what direct generation delivers). A run that hits `max_iters` warns.

![Repulsion before and after](assets/repel-comparison.png)

*Left: raw discretization. Right: after node repulsion — the interior points (blue) relax into an even blue-noise distribution.*

## Verifying Distribution Quality

Use `metrics` to quantify the point distribution before and after repulsion:

```julia
# Before repulsion
metrics(cloud)

# After repulsion
cloud_repelled = repel(cloud, spacing)
metrics(cloud_repelled)
```

`metrics` returns the average, standard deviation, maximum, and minimum distances to each point's `k` nearest neighbors, plus the global separation (smallest nearest-neighbor distance), fill (largest), and their ratio. [`spacing_metrics`](@ref) compares nearest-neighbor distances with the prescribed spacing, which is the better measure of whether `repel` helped. Pass `rng = Xoshiro(1)` to `repel` for a repeatable result.

## Reference

- Miotti, M. (2023). Node repulsion for meshless discretizations.
