import random
from typing import List, Tuple

from .geometry import Rect


def random_rects(
    num_rects: int,
    min_size: float = 0.08,
    max_size: float = 0.25,
    margin: float = 0.02,
) -> List[Rect]:
    rects: List[Rect] = []
    for _ in range(num_rects):
        w = random.uniform(min_size, max_size)
        h = random.uniform(min_size, max_size)
        xmin = random.uniform(margin, 1.0 - margin - w)
        ymin = random.uniform(margin, 1.0 - margin - h)
        rects.append((xmin, ymin, xmin + w, ymin + h))
    return rects


def sample_start_goal(
    obstacles: List[Rect],
    max_tries: int = 200,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    from .geometry import collision_free_point, dist

    for _ in range(max_tries):
        s = (random.random(), random.random())
        g = (random.random(), random.random())
        if collision_free_point(s, obstacles) and collision_free_point(g, obstacles):
            if dist(s, g) > 0.3:
                return s, g
    raise RuntimeError("Failed to sample valid start/goal")
