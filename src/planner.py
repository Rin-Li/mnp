import time
from typing import List, Optional, Tuple

import numpy as np
import torch

from .geometry import Point, Rect, clamp_point, collision_free_segment, dist
from .mdn import mdn_sample
from .rrt import RRTStar


def plan_with_mnp(
    model,
    xcloud: np.ndarray,
    start: Point,
    goal: Point,
    obstacles: List[Rect],
    device: str = "cpu",
    max_steps: int = 80,
    step_reject_radius: float = 0.02,
    replanner: Optional[str] = None,
    use_mean: bool = False,
) -> Tuple[Optional[List[Point]], float]:
    t0 = time.time()
    model.eval()
    path = [start]

    ct = np.array(start, dtype=np.float32)
    cgoal = np.array(goal, dtype=np.float32)

    for _ in range(max_steps):
        if dist(tuple(ct), goal) < 0.05 and collision_free_segment(tuple(ct), goal, obstacles):
            path.append(goal)
            return path, time.time() - t0

        # model forward
        with torch.no_grad():
            x = torch.from_numpy(xcloud[None, ...]).to(device)
            ct_t = torch.from_numpy(ct[None, ...]).to(device)
            cg_t = torch.from_numpy(cgoal[None, ...]).to(device)
            alpha, mu, sigma = model(x, ct_t, cg_t)
            if use_mean:
                sample = (alpha.unsqueeze(-1) * mu).sum(dim=1).cpu().numpy()[0]
            else:
                sample = mdn_sample(alpha, mu, sigma).cpu().numpy()[0]

        next_p = clamp_point((float(sample[0]), float(sample[1])))

        # reject tiny moves
        if dist(tuple(ct), next_p) < step_reject_radius:
            continue

        if collision_free_segment(tuple(ct), next_p, obstacles):
            ct = np.array(next_p, dtype=np.float32)
            path.append(next_p)
        else:
            if replanner == "rrt":
                rrt = RRTStar(obstacles, max_iter=2000)
                rrt_path = rrt.plan(tuple(ct), goal)
                if rrt_path is not None:
                    path.extend(rrt_path[1:])
                    return path, time.time() - t0
            return None, time.time() - t0

    return None, time.time() - t0
