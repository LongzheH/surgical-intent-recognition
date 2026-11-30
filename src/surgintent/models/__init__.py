"""Model registry: build any model from a config dict ``{"name": ..., **kwargs}``."""
from __future__ import annotations

import torch.nn as nn

from .baselines import LSTMNet, MLPNet, TCNNet, TransformerNet, rule_predict  # noqa: F401
from .dual_branch import DualBranchFusionNet, DualBranchNet
from .features import FeatureLift, LiftedModel

REGISTRY = {
    "mlp": MLPNet,
    "tcn": TCNNet,
    "lstm": LSTMNet,
    "bilstm": lambda **kw: LSTMNet(bidirectional=True, num_layers=1, **kw),
    "transformer": TransformerNet,
    "dualbranch": DualBranchNet,
    "dualbranch_fusion": DualBranchFusionNet,
}


def build_model(cfg: dict, window: int) -> nn.Module:
    cfg = dict(cfg)
    name = cfg.pop("name")
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(REGISTRY)}")
    features = cfg.pop("features", None)
    lift = None
    if features and list(features) != ["raw"]:
        lift = FeatureLift(features, force_scale=cfg.pop("force_scale", 2.0),
                           rule_dropout=cfg.pop("rule_dropout", 0.0))
        cfg["input_size"] = lift.out_dim
    if name == "mlp":
        cfg["window"] = window
    model = REGISTRY[name](**cfg)
    return LiftedModel(model, lift) if lift is not None else model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
