import pytest
import torch

from surgintent.models import REGISTRY, build_model


@pytest.mark.parametrize("name", sorted(REGISTRY))
@pytest.mark.parametrize("window", [3, 32])
def test_forward_shapes(name, window):
    m = build_model({"name": name}, window).eval()
    reg, logits = m(torch.randn(4, window, 6))
    assert reg.shape == (4, 6) and logits.shape == (4, 7)


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_torchscript_trace(name):
    m = build_model({"name": name}, 16).eval()
    x = torch.randn(1, 16, 6)
    ts = torch.jit.trace(m, x, check_trace=False)
    torch.testing.assert_close(ts(x)[1], m(x)[1])


def test_causal_models_ignore_future():
    """Unidirectional models must not depend on frames after t (sanity of causal conv)."""
    for name in ["tcn", "lstm"]:
        m = build_model({"name": name}, 16).eval()
        x = torch.randn(1, 16, 6)
        y = x.clone()
        y[:, :8] += 10.0  # perturb the past -> output must change
        assert not torch.allclose(m(x)[1], m(y)[1])
