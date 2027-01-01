"""
    quadrature(domain, leaf) -> (points, volumes)

Points where the fluxes of `leaf` are evaluated, and how much of the domain each one stands for.

A leaf not cut by the surface has 2×2×2 Gauss points, which integrate polynomials up to degree 3
in each direction exactly. Leaves cut by the surface are not implemented yet.
"""
function quadrature(domain::DomainOctree{T}, leaf::Leaf) where {T}
    leaf.class == LEAF_INTERIOR ||
        throw(ArgumentError("quadrature is not implemented for leaves cut by the surface"))

    size = box_size(domain.tree, leaf.box)
    center = box_center(domain.tree, leaf.box)
    offset = size / (2 * sqrt(T(3)))
    points = [center + offset * SVector{3, T}(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]
    volumes = fill(size^3 / 8, 8)
    return points, volumes
end
