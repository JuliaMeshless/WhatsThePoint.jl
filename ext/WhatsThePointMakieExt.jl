module WhatsThePointMakieExt

using WhatsThePoint
using WhatsThePoint: boundary, volume, to
using Meshes: 𝔼
using Unitful: ustrip

using Makie: Makie, Axis, Axis3, DataAspect, Figure, Legend, meshscatter!, scatter!

"Labelled groups of points, one plot each: every surface, then the volume."
_groups(surf::PointSurface) = ["surface" => to(surf)]
_groups(bnd::PointBoundary) = [String(name) => to(surf) for (name, surf) in pairs(namedsurfaces(bnd))]
function _groups(cloud::PointCloud)
    groups = _groups(boundary(cloud))
    isempty(volume(cloud)) || push!(groups, "volume" => to(volume(cloud)))
    return groups
end

_plot_groups!(plot!, ax, groups, colors; kwargs...) = map(groups, colors) do (label, coords), color
    axes = ntuple(d -> map(x -> ustrip(x[d]), coords), length(first(coords)))
    plot!(ax, axes...; label, color, kwargs...)
end

function _add_legend!(fig, groups, colors)
    length(groups) > 1 || return nothing
    markers = [Makie.MarkerElement(; color, marker = :circle, markersize = 12) for color in colors]
    Legend(fig[1, 2], markers, first.(groups))
    return nothing
end

_colors(n) = n == 1 ? [:steelblue] : collect(Makie.cgrad(:Spectral, n; categorical = true))

const Domain3D = Union{PointCloud{𝔼{3}}, PointBoundary{𝔼{3}}, PointSurface{𝔼{3}}}
const Domain2D = Union{PointCloud{𝔼{2}}, PointBoundary{𝔼{2}}, PointSurface{𝔼{2}}}

function WhatsThePoint.visualize(
        x::Domain3D; size = (1000, 1000), azimuth = 1.275π, elevation = π / 8, kwargs...,
    )
    fig = Figure(; size)
    ax = Axis3(fig[1, 1]; azimuth, elevation, aspect = :data)
    groups = _groups(x)
    colors = _colors(length(groups))
    _plot_groups!(meshscatter!, ax, groups, colors; kwargs...)
    _add_legend!(fig, groups, colors)
    return fig
end

function WhatsThePoint.visualize(x::Domain2D; size = (1000, 1000), kwargs...)
    fig = Figure(; size)
    ax = Axis(fig[1, 1]; aspect = DataAspect())
    groups = _groups(x)
    colors = _colors(length(groups))
    _plot_groups!(scatter!, ax, groups, colors; kwargs...)
    _add_legend!(fig, groups, colors)
    return fig
end

end # module
