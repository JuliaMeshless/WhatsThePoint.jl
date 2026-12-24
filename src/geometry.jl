"Mean position of a collection of points."
function _centroid(pts::AbstractVector{<:Point})
    isempty(pts) && throw(ArgumentError("an empty set of points has no centroid"))
    return Point(Tuple(mapreduce(to, +, pts) ./ length(pts)))
end

"Axis-aligned bounding box of a collection of points."
function _boundingbox(pts::AbstractVector{<:Point})
    isempty(pts) && throw(ArgumentError("an empty set of points has no bounding box"))
    lo = mapreduce(to, (a, b) -> min.(a, b), pts)
    hi = mapreduce(to, (a, b) -> max.(a, b), pts)
    return Box(Point(Tuple(lo)), Point(Tuple(hi)))
end
