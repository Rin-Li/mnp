# MNP 2D Point Mass Reproduction (ICRA 2024)

Minimal, runnable PyTorch implementation to reproduce the **2D point mass** experiments from:

**Yinghan Wang, Xiaoming Duan, Jianping He**  
*Learning-Based Motion Planning with Mixture Density Networks* (ICRA 2024)

This implementation includes:
- Random 2D environments with rectangular obstacles (point-cloud representation)
- RRT* expert path generation
- MNP model (Enet + Pnet with MDN/GMM output)
- Planning with MNP (optional RRT replanner)
- Evaluation + plots (path + multimodal next-step distributions)

## Quickstart

### 1. Create environment + install deps

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Install torch appropriate for your system (CPU or CUDA)
```

### 2. Generate dataset (RRT* expert)

```bash
python scripts/gen_data.py \
  --out data/train.npz \
  --num-envs 200 \
  --pairs-per-env 40 \
  --point-cloud-size 128 \
  --num-rects 5 \
  --rrt-iters 2000
```

### 3. Train MNP

```bash
python scripts/train.py \
  --data data/train.npz \
  --out outputs/mnp_point.pth \
  --epochs 50 \
  --batch-size 256 \
  --lr 1e-3
```

### 4. Evaluate + visualize

```bash
python scripts/eval_2d.py \
  --model outputs/mnp_point.pth \
  --plots-dir plots \
  --num-envs 50 \
  --pairs-per-env 10 \
  --dist-steps 8 \
  --dist-samples 600 \
  --dump-means
```

Outputs:
- `plots/mnp_path.png`: planned path in a random environment
- `plots/mnp_next_distribution.png`: distribution of next step from a single state
- `plots/along_path/dist_step_*.png`: next-step distributions along a path
- `plots/along_path/gmm_means.csv`: per-step expected value `E[x]` of the GMM

## Example Result (2D Point Mass)

Obstacle field with a planned path:

![mnp path](assets/mnp_path.png)

### Deterministic mean rollout

If you want to **use the GMM mean instead of sampling** at each step:

```bash
python scripts/eval_2d.py \
  --model outputs/mnp_point.pth \
  --plots-dir plots \
  --use-mean
```

## Notes

- The paper does not provide all hyperparameters. Defaults here are reasonable and configurable.
- Architecture follows Fig.2:
  - Enet: shared MLP(64,128,1024) + maxpool + MLP(1024->28)
  - Pnet: MLP(1024,1024,512,256,32) + MDN heads
- 2D point mass configuration is `(x, y)` in `[0,1]^2`.

## Citation

If you use this code, please cite the original paper:

```
@inproceedings{wang2024mnp,
  title={Learning-Based Motion Planning with Mixture Density Networks},
  author={Wang, Yinghan and Duan, Xiaoming and He, Jianping},
  booktitle={IEEE International Conference on Robotics and Automation (ICRA)},
  year={2024}
}
```
