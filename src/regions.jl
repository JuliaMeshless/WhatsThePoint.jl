# Assigning the triangles of a DiscretizedBoundary to named regions.

"""
    label!(boundary::DiscretizedBoundary, name::Symbol, rule)

Put every triangle whose center satisfies `rule` in the region `name`.

```julia
label!(boundary, :inlet, center -> center[3] < 0.01mm)
```
"""
function label!(boundary::DiscretizedBoundary, name::Symbol, rule)
    selected = triangles_where(rule, boundary.triangles.geometry)
    isempty(selected) && throw(ArgumentError("no triangle satisfies the rule for :$name"))

    if !(name in boundary.names)
        push!(boundary.names, name)
    end
    boundary.triangles.region[selected] .= findfirst(==(name), boundary.names)
    return boundary
end

"""
    split_regions!(boundary::DiscretizedBoundary, angle)

Split each region along its sharp edges, where the normals of two neighboring triangles
differ by `angle` or more. The pieces of `:wall` are called `:wall1`, `:wall2`, and so on.
A region without sharp edges is left as it is.
"""
function split_regions!(boundary::DiscretizedBoundary, angle::Angle)
    region = boundary.triangles.region
    pieces = smooth_pieces(boundary.triangles.geometry, region, angle)

    new_names = Symbol[]
    new_regions = Vector{Int}[]
    for (number, name) in enumerate(boundary.names)
        own_pieces = filter(piece -> region[first(piece)] == number, pieces)
        for (i, piece) in enumerate(own_pieces)
            push!(new_names, length(own_pieces) == 1 ? name : Symbol(name, i))
            push!(new_regions, piece)
        end
    end
    allunique(new_names) || throw(ArgumentError("splitting would create duplicate names: $new_names"))

    for (number, triangles) in enumerate(new_regions)
        region[triangles] .= number
    end
    copy!(boundary.names, new_names)
    return boundary
end

"Numbers of the triangles whose center satisfies `rule`."
function triangles_where(rule, mesh)
    selected = Int[]
    for (number, triangle) in enumerate(elements(mesh))
        center = to(centroid(triangle))
        if rule(center)
            push!(selected, number)
        end
    end
    return selected
end

"Groups of triangles in the same region that connect without crossing a sharp edge."
function smooth_pieces(mesh, region, angle)
    normals = triangle_normals(mesh)
    graph = SimpleGraph(nelements(mesh))
    for (a, b) in neighboring_triangles(mesh)
        same_region = region[a] == region[b]
        smooth_edge = _angle(normals[a], normals[b]) < angle
        if same_region && smooth_edge
            add_edge!(graph, a, b)
        end
    end
    return connected_components(graph)
end

"Pairs of triangles that share an edge."
function neighboring_triangles(mesh)
    pairs = Tuple{Int, Int}[]
    triangle_at_edge = Dict{Tuple{Int, Int}, Int}()
    for (number, corners) in enumerate(elements(Meshes.topology(mesh)))
        i, j, k = Meshes.indices(corners)
        for edge in (minmax(i, j), minmax(j, k), minmax(k, i))
            if haskey(triangle_at_edge, edge)
                push!(pairs, (triangle_at_edge[edge], number))
            end
            triangle_at_edge[edge] = number
        end
    end
    return pairs
end

"Unit normal of each triangle, computed from its corners."
function triangle_normals(mesh)
    number_type = CoordRefSystems.mactype(crs(mesh))
    return TriangleIndex(number_type, mesh).face
end
