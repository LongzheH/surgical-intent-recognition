"""Tests for the round-3 additions: auxiliary future-intent targets, rule dropout, HMM decoding."""
import numpy as np
import torch

from surgintent.data.dataset import WindowDataset
from surgintent.data.io import Recording
from surgintent.data.preprocess import Preprocessor
from surgintent.models import build_model
from surgintent.models.features import FeatureLift
from surgintent.postprocess.hmm import hmm_decode, transition_matrix


def _rec(T=300):
    y = np.zeros(T, dtype=np.int64)
    y[100:200] = 2
    return Recording("r", "X+", np.random.default_rng(0).normal(size=(T, 6)).astype(np.float32), y)


def test_aux_labels_alignment_and_ignore_past_end():
    r = _rec()
    pre = Preprocessor("fixed", median_kernel=1).fit(r.forces)
    ds = WindowDataset([r], pre, window=8, horizon=0, stride=1, aux_horizons=(50, 150))
    base = WindowDataset([r], pre, window=8, horizon=0, stride=1)
    assert len(ds) == len(base)  # auxiliary targets never change the evaluated windows
    idx = torch.arange(len(ds))
    aux = ds.aux_labels(idx).numpy()
    t = ds.t.numpy()
    ok = t + 50 < len(r)
    np.testing.assert_array_equal(aux[ok, 0], r.labels[t[ok] + 50])
    assert np.all(aux[~(t + 150 < len(r)), 1] == -100)


def test_rule_dropout_only_in_training():
    lift = FeatureLift(["raw", "rule"], rule_dropout=1.0)
    x = torch.randn(4, 8, 6) * 2
    lift.eval()
    assert lift(x)[..., 6:].sum() > 0
    lift.train()
    assert lift(x)[..., 6:].abs().sum() == 0


def test_aux_heads_do_not_change_inference_interface():
    m = build_model({"name": "dualbranch_fusion", "hidden_dim": 32, "num_aux": 2,
                     "features": ["raw", "dir", "logmag", "rule"]}, 16)
    m.train()
    m(torch.randn(3, 16, 6))
    assert m.inner.aux_logits.shape == (3, 2, 7)
    reg, logits = m.eval()(torch.randn(3, 16, 6))
    assert reg.shape == (3, 6) and logits.shape == (3, 7)


def test_hmm_rows_sum_to_one_and_smooths_blips():
    A = transition_matrix(0.99)
    np.testing.assert_allclose(A.sum(1), 1.0)
    seq = [0] * 5 + [2] * 3 + [0] + [2] * 20
    p = np.eye(7)[seq] * 0.8 + 0.2 / 7
    y = hmm_decode(p, stay=0.99)
    assert np.all(y[10:] == 2)  # the single-frame STOP blip is removed
