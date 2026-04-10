import argparse
import os
import random
import sys
from typing import List

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import numpy as np
from tqdm import tqdm

from src.envs import random_rects, sample_start_goal
from src.pointcloud import sample_point_cloud
from src.rrt import RRTStar


def path_to_pairs(path, cgoal, xcloud):
    pairs = []
    for i in range(len(path) - 1):
        ct = np.array(path[i], dtype=np.float32)
        cnext = np.array(path[i + 1], dtype=np.float32)
        pairs.append((ct, cgoal, xcloud, cnext))
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--num-envs", type=int, default=200)
    parser.add_argument("--pairs-per-env", type=int, default=40)
    parser.add_argument("--point-cloud-size", type=int, default=128)
    parser.add_argument("--num-rects", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rrt-iters", type=int, default=2000)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    all_ct = []
    all_cgoal = []
    all_xcloud = []
    all_cnext = []

    for _ in tqdm(range(args.num_envs), desc="envs"):
        obstacles = random_rects(args.num_rects)
        xcloud = sample_point_cloud(obstacles, args.point_cloud_size)

        env_pairs = 0
        tries = 0
        while env_pairs < args.pairs_per_env and tries < args.pairs_per_env * 6:
            tries += 1
            try:
                start, goal = sample_start_goal(obstacles)
            except RuntimeError:
                continue

            rrt = RRTStar(obstacles, max_iter=args.rrt_iters)
            path = rrt.plan(start, goal)
            if path is None or len(path) < 2:
                continue

            pairs = path_to_pairs(path, np.array(goal, dtype=np.float32), xcloud)
            for ct, cgoal, xc, cnext in pairs:
                all_ct.append(ct)
                all_cgoal.append(cgoal)
                all_xcloud.append(xc)
                all_cnext.append(cnext)
                env_pairs += 1
                if env_pairs >= args.pairs_per_env:
                    break

    ct = np.stack(all_ct)
    cgoal = np.stack(all_cgoal)
    xcloud = np.stack(all_xcloud)
    cnext = np.stack(all_cnext)

    np.savez_compressed(args.out, ct=ct, cgoal=cgoal, xcloud=xcloud, cnext=cnext)
    print(f"Saved {ct.shape[0]} samples to {args.out}")


if __name__ == "__main__":
    main()
