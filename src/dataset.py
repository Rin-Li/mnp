from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class MNP2DDataset(Dataset):
    def __init__(self, path: str):
        data = np.load(path)
        self.ct = data["ct"].astype(np.float32)
        self.cgoal = data["cgoal"].astype(np.float32)
        self.xcloud = data["xcloud"].astype(np.float32)
        self.cnext = data["cnext"].astype(np.float32)

    def __len__(self) -> int:
        return self.ct.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        ct = torch.from_numpy(self.ct[idx])
        cgoal = torch.from_numpy(self.cgoal[idx])
        xcloud = torch.from_numpy(self.xcloud[idx])
        cnext = torch.from_numpy(self.cnext[idx])
        return xcloud, ct, cgoal, cnext
