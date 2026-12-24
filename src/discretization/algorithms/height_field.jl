"""
    _BlockMinima(heights)

Index of the lowest entry of a vector that changes a few entries at a time. The vector is cut
into blocks of about `√n` entries whose minima are kept, so a step costs `O(√n)` instead of a
scan over everything. Ties go to the lowest index, as with `findmin`.
"""
struct _BlockMinima{T, V <: AbstractVector{T}}
    heights::V
    width::Int
    index::Vector{Int}   # position of the minimum of each block
end

function _BlockMinima(heights::AbstractVector)
    width = max(1, isqrt(length(heights)))
    index = zeros(Int, cld(length(heights), width))
    minima = _BlockMinima(heights, width, index)
    foreach(block -> _refresh!(minima, block), eachindex(index))
    return minima
end

function _refresh!(m::_BlockMinima, block)
    ids = ((block - 1) * m.width + 1):min(block * m.width, length(m.heights))
    m.index[block] = first(ids) - 1 + argmin(view(m.heights, ids))
    return nothing
end

"Call after changing `heights[ids]`; heights may only have grown."
function _update!(m::_BlockMinima, ids)
    for id in ids
        block = cld(id, m.width)
        # A block whose lowest entry did not move keeps its minimum.
        m.index[block] == id && _refresh!(m, block)
    end
    return m
end

function Base.argmin(m::_BlockMinima)
    best = first(m.index)
    for id in m.index
        m.heights[id] < m.heights[best] && (best = id)
    end
    return best
end
