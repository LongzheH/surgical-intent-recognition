"""Reading recordings from disk and building leakage-free splits."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from ..constants import CSV_FEATURE_COLUMNS, CSV_LABEL_COLUMN, FOLDER_TO_LABEL, FOLDERS


@dataclass
class Recording:
    """One continuous drag trial: ``forces`` is [T, 6] (N / N·m), ``labels`` is [T]."""

    name: str
    folder: str
    forces: np.ndarray
    labels: np.ndarray
    session: str = ""

    @property
    def intent(self) -> int:
        """The commanded direction of the whole trial (folder label)."""
        return FOLDER_TO_LABEL[self.folder]

    def __len__(self) -> int:
        return len(self.labels)


def load_recording(path: str | Path, folder: str | None = None) -> Recording:
    path = Path(path)
    df = pd.read_csv(path)
    forces = df[CSV_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    labels = df[CSV_LABEL_COLUMN].to_numpy(dtype=np.int64)
    if np.isnan(forces).any():
        raise ValueError(f"NaN found in {path}")
    return Recording(name=path.stem, folder=folder or path.parent.name, forces=forces, labels=labels)


def load_session(root: str | Path, folders: Iterable[str] = FOLDERS) -> list[Recording]:
    """Load every CSV under ``root/<folder>/`` (folder name = commanded direction)."""
    root = Path(root)
    recs: list[Recording] = []
    for folder in folders:
        for f in sorted((root / folder).glob("*.csv")):
            r = load_recording(f, folder)
            r.session = root.name
            recs.append(r)
    if not recs:
        raise FileNotFoundError(f"No recordings found under {root}")
    return recs


def kfold_split(recs: list[Recording], k: int, fold: int, seed: int = 0
                ) -> tuple[list[Recording], list[Recording]]:
    """Recording-level k-fold, stratified by (session, direction).

    Returns (train_pool, test). Every recording is tested exactly once over the k folds.
    """
    rng = np.random.default_rng(seed)
    groups: dict[tuple, list[Recording]] = {}
    for r in recs:
        groups.setdefault((r.session, r.folder), []).append(r)
    train, test = [], []
    start = 0
    for key in sorted(groups):
        g = groups[key]
        order = rng.permutation(len(g))
        for j, i in enumerate(order):
            (test if (j + start) % k == fold else train).append(g[i])
        start += len(g)  # rotate so small groups don't always land in fold 0
    return train, test


def split_by_recording(
    recs: list[Recording], val_per_class: int, seed: int
) -> tuple[list[Recording], list[Recording]]:
    """Hold out whole recordings (stratified by folder) for validation.

    Splitting at the recording level (not the window level) prevents
    near-duplicate overlapping windows from leaking between train and val.
    """
    rng = np.random.default_rng(seed)
    train, val = [], []
    by_folder: dict[str, list[Recording]] = {}
    for r in recs:
        by_folder.setdefault(r.folder, []).append(r)
    for folder in sorted(by_folder):
        group = by_folder[folder]
        idx = rng.permutation(len(group))
        k = min(val_per_class, max(len(group) - 1, 0))
        val += [group[i] for i in idx[:k]]
        train += [group[i] for i in idx[k:]]
    return train, val


def describe(recs: list[Recording]) -> pd.DataFrame:
    rows = []
    for r in recs:
        active = r.labels != 0
        mag = np.linalg.norm(r.forces[:, :3], axis=1)
        rows.append(
            dict(
                folder=r.folder,
                frames=len(r),
                active_ratio=active.mean(),
                mean_active_force=float(mag[active].mean()) if active.any() else 0.0,
                peak_force=float(mag.max()),
            )
        )
    return pd.DataFrame(rows).groupby("folder").agg(
        recordings=("frames", "size"),
        frames=("frames", "sum"),
        active_ratio=("active_ratio", "mean"),
        mean_active_force=("mean_active_force", "mean"),
        peak_force=("peak_force", "max"),
    )
