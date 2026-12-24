"""
    split_surface!(x, angle; k = 10) -> x
    split_surface!(x, name::Symbol, angle; k = 10) -> x

Split a surface of the `PointBoundary` or `PointCloud` `x` wherever the normals of neighboring
points differ by more than `angle`. The pieces are named `:surface1`, `:surface2`, … and take
the place of the original, so the other surfaces keep their order. A surface without such an
edge is left as it is.

`name` may be omitted when there is only one surface. Points are regrouped by piece, so indices
into the boundary change; a cloud's topology is rebuilt to match. Use the cloud, not
`boundary(cloud)`, or the topology will not know.
"""
function split_surface!(x::Union{PointCloud, PointBoundary}, angle::Angle; k::Integer = 10)
    length(names(x)) == 1 || throw(
        ArgumentError("there are several surfaces ($(_list_names(x))); say which one to split")
    )
    return split_surface!(x, only(names(x)), angle; k)
end

function split_surface!(
        x::Union{PointCloud, PointBoundary}, name::Symbol, angle::Angle; k::Integer = 10,
    )
    _check_has_surface(x, name)
    pieces = _split_at_edges(x[name], angle, k)
    length(pieces) == 1 && return x

    others = filter(!=(name), names(x))
    new_surfaces = Pair{Symbol, PointSurface}[]
    for (n, surf) in pairs(namedsurfaces(x))
        if n === name
            taken = copy(others)
            for piece in pieces
                push!(taken, _unused_name(taken))
                push!(new_surfaces, last(taken) => piece)
            end
        else
            push!(new_surfaces, n => surf)
        end
    end
    return _replace_surfaces!(x, new_surfaces)
end

"""
    split_surface!(x, surf::PointSurface, angle; k = 10) -> x

Split `surf`, which is not part of `x`, and add its pieces to `x`.
"""
function split_surface!(
        x::Union{PointCloud, PointBoundary}, surf::PointSurface, angle::Angle; k::Integer = 10,
    )
    taken = names(x)
    new_surfaces = Pair{Symbol, PointSurface}[n => s for (n, s) in pairs(namedsurfaces(x))]
    for piece in _split_at_edges(surf, angle, k)
        push!(taken, _unused_name(taken))
        push!(new_surfaces, last(taken) => piece)
    end
    return _replace_surfaces!(x, new_surfaces)
end

"""
    combine_surfaces!(x, names::Symbol...) -> x

Merge surfaces of the `PointBoundary` or `PointCloud` `x` into one, which gets the first name
and that surface's place. A cloud's topology is rebuilt to match.
"""
function combine_surfaces!(x::Union{PointCloud, PointBoundary}, surfs::Symbol...)
    isempty(surfs) && throw(ArgumentError("name the surfaces to combine; there are $(_list_names(x))"))
    foreach(name -> _check_has_surface(x, name), surfs)

    merged = PointSurface(
        reduce(vcat, [points(x[n]) for n in names(x) if n in surfs]),
        reduce(vcat, [normal(x[n]) for n in names(x) if n in surfs]),
        reduce(vcat, [area(x[n]) for n in names(x) if n in surfs]),
    )
    target = first(surfs)
    new_surfaces = Pair{Symbol, PointSurface}[
        n => (n === target ? merged : surf)
            for (n, surf) in pairs(namedsurfaces(x)) if n === target || n ∉ surfs
    ]
    return _replace_surfaces!(x, new_surfaces)
end

_list_names(x) = join(repr.(names(x)), ", ")

function _check_has_surface(x, name)
    hassurface(x, name) ||
        throw(ArgumentError("there is no surface $(repr(name)); the surfaces are $(_list_names(x))"))
    return nothing
end

"First of `:surface1`, `:surface2`, … that is not taken."
_unused_name(taken) =
    first(n for n in (Symbol(:surface, i) for i in Iterators.countfrom(1)) if n ∉ taken)

# Everything that can fail has happened by the time this is called, so an error
# never leaves a boundary with some of its surfaces missing.
function _replace_surfaces!(bnd::PointBoundary, new_surfaces)
    surfaces = namedsurfaces(bnd)
    empty!(surfaces)
    foreach(((name, surf),) -> surfaces[name] = surf, new_surfaces)
    return bnd
end

function _replace_surfaces!(cloud::PointCloud, new_surfaces)
    _replace_surfaces!(boundary(cloud), new_surfaces)
    rebuild_topology!(cloud)
    return cloud
end

"Pieces of a surface that remain connected once neighbors across a sharp edge are separated."
function _split_at_edges(surf::PointSurface, angle, k)
    pts, normals, areas = points(surf), normal(surf), area(surf)
    g = SimpleGraph(length(surf))
    for (i, ids) in enumerate(_neighborhoods(pts, k)), j in ids
        i != j && abs(_angle(normals[i], normals[j])) < angle && add_edge!(g, i, j)
    end
    return map(connected_components(g)) do ids
        ids = _in_loop_order(sort(ids), pts)
        PointSurface(pts[ids], normals[ids], areas[ids])
    end
end

_in_loop_order(ids, pts) = ids

# In 2D the points run in order around a loop, and a piece may span its seam: in a
# loop of 100, the indices (1, 2, 99, 100) belong in the order (99, 100, 1, 2).
function _in_loop_order(ids, pts::AbstractVector{<:Point{𝔼{2}}})
    (first(ids) == 1 && last(ids) == length(pts)) || return ids
    gap = findfirst(i -> ids[i + 1] != ids[i] + 1, 1:(length(ids) - 1))
    return isnothing(gap) ? ids : vcat(ids[(gap + 1):end], ids[1:gap])
end
