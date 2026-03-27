"""
Multi-dataset loader for Diffusion-DexDICE.

Supports three data sources:
  - expert  (performant demonstrations)
  - safe    (safe demonstrations)
  - mixed   (unlabeled / mixed demonstrations)

Each can be provided as:
  (a) a numpy .npz file with keys: observations, actions, next_observations
  (b) a d4rl env name (string) — the dataset is loaded via d4rl.qlearning_dataset

The DataLoader will return batches with keys:
  mixed_s, mixed_a, mixed_s_
  expert_s, expert_a
  safe_s,   safe_a
  init_s    (initial states drawn from the mixed dataset)
"""

import numpy as np
import torch
from torch.utils.data import Dataset


def _load_data(source, device: str) -> dict:
    """
    Load a dataset from a d4rl env name or a numpy .npz file.

    Returns a dict with numpy arrays:
      observations, actions, next_observations
    """
    if isinstance(source, str) and source.endswith(".npz"):
        raw = np.load(source)
        return {
            "observations":      raw["observations"].astype(np.float32),
            "actions":           raw["actions"].astype(np.float32),
            "next_observations": raw["next_observations"].astype(np.float32),
        }
    else:
        # Treat as d4rl env name
        import gym, d4rl
        data = d4rl.qlearning_dataset(gym.make(source))
        return {
            "observations":      data["observations"].astype(np.float32),
            "actions":           data["actions"].astype(np.float32),
            "next_observations": data["next_observations"].astype(np.float32),
        }


class DexDICE_Dataset(Dataset):
    """
    Dataset that combines expert, safe, and mixed data for Diffusion-DexDICE.

    __getitem__ samples one item from the mixed dataset (primary) and pairs
    it with randomly-mapped items from the expert and safe datasets (using
    modulo indexing so all datasets are accessed uniformly regardless of size).

    Args
    ----
    expert_source : d4rl env name or .npz path for performant demos
    safe_source   : d4rl env name or .npz path for safe demos
    mixed_source  : d4rl env name or .npz path for unlabeled/mixed demos
    device        : torch device string
    """

    def __init__(
        self,
        expert_source,
        safe_source,
        mixed_source,
        device: str = "cuda",
    ):
        self.device = device

        print("Loading mixed (unlabeled) dataset ...")
        mixed = _load_data(mixed_source, device)
        self.mixed_s  = torch.from_numpy(mixed["observations"]).to(device)
        self.mixed_a  = torch.from_numpy(mixed["actions"]).to(device)
        self.mixed_s_ = torch.from_numpy(mixed["next_observations"]).to(device)
        self.n_mixed  = self.mixed_s.size(0)
        print(f"  mixed:  {self.n_mixed} transitions")

        print("Loading expert (performant) dataset ...")
        expert = _load_data(expert_source, device)
        self.expert_s = torch.from_numpy(expert["observations"]).to(device)
        self.expert_a = torch.from_numpy(expert["actions"]).to(device)
        self.n_expert = self.expert_s.size(0)
        print(f"  expert: {self.n_expert} transitions")

        print("Loading safe dataset ...")
        safe = _load_data(safe_source, device)
        self.safe_s = torch.from_numpy(safe["observations"]).to(device)
        self.safe_a = torch.from_numpy(safe["actions"]).to(device)
        self.n_safe = self.safe_s.size(0)
        print(f"  safe:   {self.n_safe} transitions")

    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self.n_mixed

    def __getitem__(self, idx: int) -> dict:
        # Expert and safe datasets are accessed with wrap-around so that each
        # mini-batch covers the full diversity of all three datasets.
        ei = idx % self.n_expert
        si = idx % self.n_safe

        return {
            "mixed_s":  self.mixed_s[idx],
            "mixed_a":  self.mixed_a[idx],
            "mixed_s_": self.mixed_s_[idx],
            "expert_s": self.expert_s[ei],
            "expert_a": self.expert_a[ei],
            "safe_s":   self.safe_s[si],
            "safe_a":   self.safe_a[si],
            # init_s: use the mixed observation as a proxy for initial states.
            # For a stricter treatment, filter to episode-start transitions.
            "init_s":   self.mixed_s[idx],
        }
