import math
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .geometry import Point, Rect, collision_free_point, collision_free_segment, dist


@dataclass
class Node:
    p: Point
    parent: Optional[int]
    cost: float


class RRTStar:
    def __init__(
        self,
        obstacles: List[Rect],
        step_size: float = 0.05,
        goal_sample_rate: float = 0.1,
        max_iter: int = 2000,
        neighbor_radius: float = 0.1,
    ) -> None:
        self.obstacles = obstacles
        self.step_size = step_size
        self.goal_sample_rate = goal_sample_rate
        self.max_iter = max_iter
        self.neighbor_radius = neighbor_radius
        self.nodes: List[Node] = []

    def _sample(self, goal: Point) -> Point:
        if random.random() < self.goal_sample_rate:
            return goal
        return (random.random(), random.random())

    def _nearest(self, p: Point) -> int:
        best_i = 0
        best_d = float("inf")
        for i, n in enumerate(self.nodes):
            d = dist(n.p, p)
            if d < best_d:
                best_d = d
                best_i = i
        return best_i

    def _steer(self, from_p: Point, to_p: Point) -> Point:
        d = dist(from_p, to_p)
        if d <= self.step_size:
            return to_p
        ux = (to_p[0] - from_p[0]) / d
        uy = (to_p[1] - from_p[1]) / d
        return (from_p[0] + ux * self.step_size, from_p[1] + uy * self.step_size)

    def _near(self, p: Point) -> List[int]:
        r = self.neighbor_radius
        idx = []
        for i, n in enumerate(self.nodes):
            if dist(n.p, p) <= r:
                idx.append(i)
        return idx

    def plan(self, start: Point, goal: Point) -> Optional[List[Point]]:
        if not collision_free_point(start, self.obstacles):
            return None
        if not collision_free_point(goal, self.obstacles):
            return None

        self.nodes = [Node(start, None, 0.0)]

        for _ in range(self.max_iter):
            rnd = self._sample(goal)
            nearest_i = self._nearest(rnd)
            new_p = self._steer(self.nodes[nearest_i].p, rnd)
            if not collision_free_point(new_p, self.obstacles):
                continue
            if not collision_free_segment(self.nodes[nearest_i].p, new_p, self.obstacles):
                continue

            new_cost = self.nodes[nearest_i].cost + dist(self.nodes[nearest_i].p, new_p)
            new_parent = nearest_i

            # choose best parent
            for i in self._near(new_p):
                n = self.nodes[i]
                if collision_free_segment(n.p, new_p, self.obstacles):
                    c = n.cost + dist(n.p, new_p)
                    if c < new_cost:
                        new_cost = c
                        new_parent = i

            new_index = len(self.nodes)
            self.nodes.append(Node(new_p, new_parent, new_cost))

            # rewire
            for i in self._near(new_p):
                n = self.nodes[i]
                if collision_free_segment(new_p, n.p, self.obstacles):
                    c = new_cost + dist(new_p, n.p)
                    if c < n.cost:
                        self.nodes[i] = Node(n.p, new_index, c)

            # check goal
            if dist(new_p, goal) < self.step_size:
                if collision_free_segment(new_p, goal, self.obstacles):
                    goal_idx = len(self.nodes)
                    goal_cost = new_cost + dist(new_p, goal)
                    self.nodes.append(Node(goal, new_index, goal_cost))
                    return self._extract_path(goal_idx)

        return None

    def _extract_path(self, goal_idx: int) -> List[Point]:
        path = []
        idx = goal_idx
        while idx is not None:
            node = self.nodes[idx]
            path.append(node.p)
            idx = node.parent
        path.reverse()
        return path
