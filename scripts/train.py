import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import MNP2DDataset
from src.mdn import mdn_nll
from src.models import MNP


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent-dim", type=int, default=28)
    parser.add_argument("--q-mix", type=int, default=5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    dataset = MNP2DDataset(args.data)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    model = MNP(latent_dim=args.latent_dim, q_mix=args.q_mix).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for xcloud, ct, cgoal, cnext in tqdm(loader, desc=f"epoch {epoch}"):
            xcloud = xcloud.to(args.device)
            ct = ct.to(args.device)
            cgoal = cgoal.to(args.device)
            cnext = cnext.to(args.device)

            alpha, mu, sigma = model(xcloud, ct, cgoal)
            loss = mdn_nll(alpha, mu, sigma, cnext)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total += loss.item() * xcloud.size(0)

        avg = total / len(dataset)
        print(f"Epoch {epoch}: NLL={avg:.4f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"model": model.state_dict(), "args": vars(args)}, args.out)
    print(f"Saved model to {args.out}")


if __name__ == "__main__":
    main()
