"""
    _raw_point(p::Point, len_unit) -> SVector

Coordinates of `p` as bare numbers in `len_unit`, in the point's machine type.
"""
@inline _raw_point(p::Point, len_unit::Unitful.Units) = _raw_coords(to(p), len_unit)
@inline _raw_coords(v::StaticVector{N}, len_unit) where {N} =
    SVector(ntuple(d -> ustrip(len_unit, v[d]), Val(N)))

function ranges_from_permutation(permutations::AbstractVector)
    num_elems = length.(permutations)
    # use cumsum here
    ends = cumsum(num_elems)
    ranges = [(e - num_elems[i] + 1):e for (i, e) in enumerate(ends)]
    return ranges
end

function many_permute!(arr, permutations::AbstractVector, ranges::AbstractVector)
    perm_arr = similar(arr)
    for (range, perm) in zip(ranges, permutations)
        perm_arr[range] .= arr[perm]
    end
    arr .= perm_arr
    return nothing
end

function _angle(u::SVector{2}, v::SVector{2}) # preserve sign
    θ = atan(u × v, u ⋅ v) * u"rad"
    return θ == oftype(θ, -π) ? -θ : θ
end

_angle(u::SVector{3}, v::SVector{3}) = atan(norm(u × v), u ⋅ v) * u"rad" # discard sign
_angle(u::Vec, v::Vec) = ∠(u, v)
