import math
from typing import List, Tuple

Point = Tuple[float, float]
Rect = Tuple[float, float, float, float]  # xmin, ymin, xmax, ymax


def point_in_rect(p: Point, r: Rect) -> bool:
    x, y = p
    xmin, ymin, xmax, ymax = r
    return xmin <= x <= xmax and ymin <= y <= ymax


def _orient(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: Point, b: Point, c: Point) -> bool:
    # c on segment ab
    return (
        min(a[0], b[0]) <= c[0] <= max(a[0], b[0])
        and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])
    )


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    o1 = _orient(p1, p2, q1)
    o2 = _orient(p1, p2, q2)
    o3 = _orient(q1, q2, p1)
    o4 = _orient(q1, q2, p2)

    if o1 == 0 and _on_segment(p1, p2, q1):
        return True
    if o2 == 0 and _on_segment(p1, p2, q2):
        return True
    if o3 == 0 and _on_segment(q1, q2, p1):
        return True
    if o4 == 0 and _on_segment(q1, q2, p2):
        return True

    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


def segment_intersects_rect(p1: Point, p2: Point, r: Rect) -> bool:
    if point_in_rect(p1, r) or point_in_rect(p2, r):
        return True
    xmin, ymin, xmax, ymax = r
    edges = [
        ((xmin, ymin), (xmax, ymin)),
        ((xmax, ymin), (xmax, ymax)),
        ((xmax, ymax), (xmin, ymax)),
        ((xmin, ymax), (xmin, ymin)),
    ]
    for e1, e2 in edges:
        if segments_intersect(p1, p2, e1, e2):
            return True
    return False


def collision_free_segment(p1: Point, p2: Point, obstacles: List[Rect]) -> bool:
    for r in obstacles:
        if segment_intersects_rect(p1, p2, r):
            return False
    return True


def collision_free_point(p: Point, obstacles: List[Rect]) -> bool:
    return all(not point_in_rect(p, r) for r in obstacles)


def clamp_point(p: Point, low: float = 0.0, high: float = 1.0) -> Point:
    x = min(max(p[0], low), high)
    y = min(max(p[1], low), high)
    return x, y


def dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])
