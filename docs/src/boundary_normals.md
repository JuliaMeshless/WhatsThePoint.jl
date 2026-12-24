```@meta
CurrentModule = WhatsThePoint
```

# Boundary & Normals

This page covers operations on boundary surfaces: normal computation and orientation, surface splitting and combining, and shadow point generation.

## Normal Computation

Normals are computed via **PCA on local neighborhoods** (Hoppe et al. 1992). For each point, a k-nearest neighbor set is found, the covariance matrix of the local neighborhood is formed, and the eigenvector corresponding to the smallest eigenvalue gives the normal direction.

```julia
normals = compute_normals(points; k=10)
```

`PointBoundary(points)` and `PointSurface(points)` do this for you, orient the result, and estimate the area each point stands for from the local point density. Boundaries built from a mesh use the faces' own normals and areas instead.

The keyword `k` (default 5) controls the neighborhood size — larger values produce smoother normals but may miss sharp features.

## Normal Orientation

After computation, normals point in arbitrary directions (PCA gives an axis, not a direction). Consistent orientation uses a **minimum spanning tree with DFS traversal**:

1. Build a k-nearest neighbor graph weighted by `1 - |nᵢ ⋅ nⱼ|` (normals pointing similarly have low weight)
2. Compute the minimum spanning tree
3. Start from the point with the highest coordinate value (guaranteed to be on the convex hull)
4. DFS through the MST, flipping each normal to agree with its parent

```julia
orient_normals!(normals, points; k=10)
orient_normals!(boundary; k=10)  # all surfaces together
```

Orient a boundary as a whole rather than surface by surface. The starting rule only works at the highest point of the *closed* boundary: the bottom face of a box, taken alone, would be flipped inward. If the neighbor graph falls apart into separate pieces, each piece is oriented as an outer boundary.

![Normal orientation before and after MST+DFS](assets/normals-orientation.png)

*Left: raw PCA normals — each sign is arbitrary, and the red arrows point the wrong way. Right: after `orient_normals!`, every normal points consistently outward.*

To recompute normals in place after the points have moved, keeping each one on the side it pointed to:

```julia
update_normals!(boundary; k=10)
```

## Surface Splitting

Identify distinct geometric faces (walls, inlets, outlets) so you can apply different boundary conditions to each.

`split_surface!` divides a surface into sub-surfaces based on normal angle discontinuities:

1. Build a k-nearest neighbor graph on the surface points
2. Remove edges where the angle between adjacent normals exceeds the threshold
3. Find connected components in the pruned graph
4. Each connected component becomes a new named surface

```julia
split_surface!(boundary, 75°)

# Check the result
names(boundary)  # e.g. [:surface1, :surface2, :surface3]
```

The pieces take the place of the original surface. In 2D they are open curves, which `isinside` and `discretize` join end to end again.

## Surface Combining

Merge multiple named surfaces back into one:

```julia
combine_surfaces!(boundary, :surface1, :surface2)
```

The first name is kept, along with that surface's place in the order, and the others are merged into it.

## Shadow Points

Shadow points are virtual points offset inward from the boundary along the normal direction. They are used in some meshless methods for enforcing boundary conditions (e.g., Hermite-type RBF-FD).

**Constant offset:**

```julia
shadow = ShadowPoints(0.5mm)
shadow_pts = generate_shadows(surf, shadow)
```

**Variable offset** (function of position):

```julia
shadow = ShadowPoints(p -> spacing(p), 1)  # order parameter
shadow_pts = generate_shadows(surf, shadow)
```

The offset is applied in the **inward** direction (opposite to the outward normal).

## References

- Hoppe, H., DeRose, T., Duchamp, T., McDonald, J., & Stuetzle, W. (1992). Surface reconstruction from unorganized points. *SIGGRAPH '92*.
