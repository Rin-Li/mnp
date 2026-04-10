import argparse
import os
import random
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.envs import random_rects, sample_start_goal
from src.mdn import mdn_sample
from src.models import MNP
from src.planner import plan_with_mnp
from src.pointcloud import sample_point_cloud


def draw_env(ax, obstacles):
    for r in obstacles:
        xmin, ymin, xmax, ymax = r
        ax.add_patch(
            plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, color="purple", alpha=0.4)
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--plots-dir", default="plots")
    parser.add_argument("--num-envs", type=int, default=50)
    parser.add_argument("--pairs-per-env", type=int, default=10)
    parser.add_argument("--point-cloud-size", type=int, default=128)
    parser.add_argument("--num-rects", type=int, default=5)
    parser.add_argument("--dist-steps", type=int, default=6)
    parser.add_argument("--dist-samples", type=int, default=400)
    parser.add_argument("--use-mean", action="store_true", help="use GMM mean (E[x]) for next-step")
    parser.add_argument("--dump-means", action="store_true", help="dump per-step mean to CSV")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    ckpt = torch.load(args.model, map_location=args.device)
    model = MNP(latent_dim=ckpt["args"]["latent_dim"], q_mix=ckpt["args"]["q_mix"]).to(
        args.device
    )
    model.load_state_dict(ckpt["model"])
    model.eval()

    os.makedirs(args.plots_dir, exist_ok=True)

    # Evaluate success rate/time
    successes = 0
    times = []
    total = 0

    for _ in range(args.num_envs):
        obstacles = random_rects(args.num_rects)
        xcloud = sample_point_cloud(obstacles, args.point_cloud_size)

        for _ in range(args.pairs_per_env):
            try:
                start, goal = sample_start_goal(obstacles)
            except RuntimeError:
                continue

            path, t = plan_with_mnp(
                model,
                xcloud,
                start,
                goal,
                obstacles,
                device=args.device,
                replanner="rrt",
                use_mean=args.use_mean,
            )
            total += 1
            times.append(t)
            if path is not None:
                successes += 1

    if total > 0:
        print(f"Success rate: {successes/total:.3f} ({successes}/{total})")
        print(f"Mean time: {np.mean(times):.4f}s")

    # Plot one environment and path
    obstacles = random_rects(args.num_rects)
    xcloud = sample_point_cloud(obstacles, args.point_cloud_size)
    start, goal = sample_start_goal(obstacles)
    path, _ = plan_with_mnp(
        model,
        xcloud,
        start,
        goal,
        obstacles,
        device=args.device,
        replanner="rrt",
        use_mean=args.use_mean,
    )

    fig, ax = plt.subplots(figsize=(5, 5))
    draw_env(ax, obstacles)
    if path is not None:
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        ax.plot(xs, ys, "-b", linewidth=2)
    ax.scatter([start[0]], [start[1]], c="blue", s=30, label="start")
    ax.scatter([goal[0]], [goal[1]], c="red", s=30, label="goal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_title("MNP path (2D point mass)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.plots_dir, "mnp_path.png"), dpi=150)
    plt.close(fig)

    # Plot multimodal next-step distribution (single step)
    ct = np.array(start, dtype=np.float32)
    cgoal = np.array(goal, dtype=np.float32)
    with torch.no_grad():
        x = torch.from_numpy(xcloud[None, ...]).to(args.device)
        ct_t = torch.from_numpy(ct[None, ...]).to(args.device)
        cg_t = torch.from_numpy(cgoal[None, ...]).to(args.device)
        alpha, mu, sigma = model(x, ct_t, cg_t)
        samples = []
        for _ in range(args.dist_samples):
            s = mdn_sample(alpha, mu, sigma).cpu().numpy()[0]
            samples.append(s)
    samples = np.array(samples)

    fig, ax = plt.subplots(figsize=(5, 5))
    draw_env(ax, obstacles)
    ax.scatter(samples[:, 0], samples[:, 1], s=6, alpha=0.5)
    ax.scatter([start[0]], [start[1]], c="blue", s=30)
    ax.scatter([goal[0]], [goal[1]], c="red", s=30)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_title("Predicted next-step distribution")
    fig.tight_layout()
    fig.savefig(os.path.join(args.plots_dir, "mnp_next_distribution.png"), dpi=150)
    plt.close(fig)

    # Plot distributions along a planned path
    if path is not None and len(path) >= 2 and args.dist_steps > 0:
        subdir = os.path.join(args.plots_dir, "along_path")
        os.makedirs(subdir, exist_ok=True)

        step_indices = np.linspace(0, len(path) - 2, args.dist_steps).astype(int)
        mean_rows = []
        for idx, step_i in enumerate(step_indices):
            ct = np.array(path[step_i], dtype=np.float32)
            with torch.no_grad():
                x = torch.from_numpy(xcloud[None, ...]).to(args.device)
                ct_t = torch.from_numpy(ct[None, ...]).to(args.device)
                cg_t = torch.from_numpy(cgoal[None, ...]).to(args.device)
                alpha, mu, sigma = model(x, ct_t, cg_t)
                # expected value of GMM
                gmm_mean = (alpha.unsqueeze(-1) * mu).sum(dim=1).cpu().numpy()[0]
                samples = []
                for _ in range(args.dist_samples):
                    s = mdn_sample(alpha, mu, sigma).cpu().numpy()[0]
                    samples.append(s)
            samples = np.array(samples)
            mean_rows.append([step_i, float(ct[0]), float(ct[1]), float(gmm_mean[0]), float(gmm_mean[1])])

            fig, ax = plt.subplots(figsize=(5, 5))
            draw_env(ax, obstacles)
            ax.scatter(samples[:, 0], samples[:, 1], s=6, alpha=0.5)
            ax.scatter([ct[0]], [ct[1]], c="blue", s=30, label="ct")
            ax.scatter([gmm_mean[0]], [gmm_mean[1]], c="green", s=30, label="E[x]")
            ax.scatter([goal[0]], [goal[1]], c="red", s=30, label="goal")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect("equal")
            ax.set_title(f"Next-step distribution (step {step_i})")
            fig.tight_layout()
            fig.savefig(os.path.join(subdir, f"dist_step_{idx:02d}.png"), dpi=150)
            plt.close(fig)

        if args.dump_means:
            import csv

            csv_path = os.path.join(subdir, "gmm_means.csv")
            with open(csv_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["step_idx", "ct_x", "ct_y", "gmm_mean_x", "gmm_mean_y"])
                w.writerows(mean_rows)


if __name__ == "__main__":
    main()
