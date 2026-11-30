import numpy as np
import torch

from surgintent.data.dataset import AugmentConfig, WindowDataset, augment
from surgintent.data.io import Recording, kfold_split, split_by_recording
from surgintent.data.preprocess import Preprocessor, causal_median_filter
from surgintent.engine.metrics import distance_to_change, onset_delays


def _rec(name, folder, T=200, session="s"):
    rng = np.random.default_rng(abs(hash(name)) % 2**32)
    f = rng.normal(size=(T, 6)).astype(np.float32)
    y = np.zeros(T, dtype=np.int64)
    y[50:150] = 2
    return Recording(name, folder, f, y, session)


def test_causal_median_is_causal():
    x = np.random.randn(100, 6).astype(np.float32)
    a = causal_median_filter(x, 3)
    x2 = x.copy()
    x2[60:] += 100
    b = causal_median_filter(x2, 3)
    np.testing.assert_array_equal(a[:60], b[:60])


def test_window_targets_alignment():
    r = _rec("a", "X+")
    pre = Preprocessor("fixed", median_kernel=1).fit(r.forces)
    ds = WindowDataset([r], pre, window=8, horizon=10)
    x, y_cls, y_reg, last_raw, _ = ds.gather(torch.tensor([0]))
    t = 7  # first window ends at frame W-1
    np.testing.assert_allclose(x[0, -1].numpy(), pre.normalize(r.forces[t : t + 1])[0])
    assert y_cls.item() == r.labels[t + 10]
    np.testing.assert_allclose(y_reg[0].numpy(), pre.normalize(r.forces[t + 10 : t + 11])[0])


def test_kfold_is_a_partition():
    recs = [_rec(f"{s}{f}{i}", f, session=s) for s in "ab" for f in ["X+", "Y-"] for i in range(5)]
    seen = []
    for k in range(5):
        train, test = kfold_split(recs, 5, k)
        assert not {r.name for r in train} & {r.name for r in test}
        seen += [r.name for r in test]
    assert sorted(seen) == sorted(r.name for r in recs)


def test_val_split_is_recording_level_and_stratified():
    recs = [_rec(f"{f}{i}", f) for f in ["X+", "Y-", "Z+"] for i in range(4)]
    tr, va = split_by_recording(recs, 1, seed=0)
    assert len(va) == 3 and {r.folder for r in va} == {"X+", "Y-", "Z+"}
    assert not {r.name for r in tr} & {r.name for r in va}


def test_gain_augmentation_only_on_active_windows():
    x = torch.ones(4, 5, 6)
    mask = torch.tensor([True, False, True, False])
    cfg = AugmentConfig(gain_max=6.0, gain_prob=1.0, noise_std=0, bias_std=0)
    xa, _ = augment(x, torch.ones(4, 6), mask, cfg)
    assert torch.all(xa[~mask] == 1) and torch.all(xa[mask] >= 1)


def test_distance_to_change():
    y = np.array([0, 0, 0, 1, 1, 1, 0])
    np.testing.assert_array_equal(distance_to_change(y), [3, 2, 1, 0, 1, 1, 0])


def test_onset_delay_signs():
    y = np.zeros(600, dtype=np.int64)
    y[300:500] = 2
    t = np.arange(600)
    late = np.where((t >= 310) & (t < 500), 2, 0)
    early = np.where((t >= 290) & (t < 500), 2, 0)
    assert onset_delays(t, late, y) == [10.0]
    assert onset_delays(t, early, y) == [-10.0]
