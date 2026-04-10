import random
from typing import List, Tuple

import numpy as np

from .geometry import Rect


def sample_rect_edge_points(rect: Rect, n: int) -> np.ndarray:
    xmin, ymin, xmax, ymax = rect
    pts = []
    for _ in range(n):
        t = random.random()
        edge = random.randint(0, 3)
        if edge == 0:
            pts.append((xmin + t * (xmax - xmin), ymin))
        elif edge == 1:
            pts.append((xmax, ymin + t * (ymax - ymin)))
        elif edge == 2:
            pts.append((xmax - t * (xmax - xmin), ymax))
        else:
            pts.append((xmin, ymax - t * (ymax - ymin)))
    return np.array(pts, dtype=np.float32)


def sample_point_cloud(obstacles: List[Rect], total_points: int) -> np.ndarray:
    if not obstacles:
        return np.zeros((total_points, 2), dtype=np.float32)

    per = max(1, total_points // len(obstacles))
    pts = []
    for r in obstacles:
        pts.append(sample_rect_edge_points(r, per))
    cloud = np.concatenate(pts, axis=0)

    # pad or trim
    if cloud.shape[0] < total_points:
        pad = total_points - cloud.shape[0]
        extra = np.random.rand(pad, 2).astype(np.float32)
        cloud = np.concatenate([cloud, extra], axis=0)
    if cloud.shape[0] > total_points:
        idx = np.random.choice(cloud.shape[0], total_points, replace=False)
        cloud = cloud[idx]
    return cloud
