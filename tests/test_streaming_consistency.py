"""Train/serve consistency: online sample-by-sample inference == offline batched inference."""
import numpy as np
import torch

from surgintent.data.dataset import WindowDataset
from surgintent.data.io import Recording
from surgintent.data.preprocess import Preprocessor
from surgintent.engine.evaluate import predict
from surgintent.engine.trainer import save_checkpoint
from surgintent.inference import StreamingIntentPredictor
from surgintent.models import build_model


def test_streaming_equals_offline(tmp_path):
    torch.manual_seed(0)
    W = 16
    rng = np.random.default_rng(0)
    forces = np.cumsum(rng.normal(scale=0.1, size=(300, 6)), 0).astype(np.float32)
    rec = Recording("r", "X+", forces, np.zeros(300, dtype=np.int64))
    pre = Preprocessor("fixed", median_kernel=3).fit(forces)
    cfg = {"name": "dualbranch_fusion", "hidden_dim": 32}
    model = build_model(cfg, W).eval()
    save_checkpoint(tmp_path / "m.pt", model, cfg, pre, {"window": W, "horizon": 0})

    ds = WindowDataset([rec], pre, W, 0, 1)
    probs, reg = predict(model, ds)

    sp = StreamingIntentPredictor(str(tmp_path / "m.pt"), torchscript=False)
    online = [r for r in (sp.update(s) for s in forces) if r is not None]
    online_labels = np.array([r.label for r in online])[: len(probs)]
    np.testing.assert_array_equal(online_labels, probs.argmax(1))
    np.testing.assert_allclose(online[0].force_forecast, pre.denormalize(reg[0]), rtol=1e-4, atol=1e-5)
