import numpy as np
import torch

from surgintent.models import build_model, rule_predict
from surgintent.models.features import FeatureLift


def test_rule_feature_matches_rule_baseline():
    rng = np.random.default_rng(0)
    forces = rng.normal(scale=1.5, size=(500, 6)).astype(np.float32)
    x = torch.from_numpy(forces / 2.0)[None]  # fixed scaler: force / 2 N
    lift = FeatureLift(["raw", "rule"], force_scale=2.0)
    onehot = lift(x)[0, :, 6:].numpy()
    np.testing.assert_array_equal(onehot.argmax(1), rule_predict(forces))


def test_raw_channels_pass_through_and_dims():
    lift = FeatureLift(["raw", "dir", "logmag", "rule"])
    x = torch.randn(2, 8, 6)
    y = lift(x)
    assert y.shape == (2, 8, 6 + 3 + 1 + 7) and lift.out_dim == 17
    torch.testing.assert_close(y[..., :6], x)
    assert torch.all(y[..., 6:9].norm(dim=-1) <= 1.0 + 1e-6)  # smooth unit direction


def test_lifted_model_regression_is_six_dim():
    m = build_model({"name": "dualbranch_fusion", "hidden_dim": 32, "features": ["raw", "dir", "logmag", "rule"]}, 16)
    reg, logits = m.eval()(torch.randn(3, 16, 6))
    assert reg.shape == (3, 6) and logits.shape == (3, 7)
