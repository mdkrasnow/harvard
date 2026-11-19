"""Protein adapter for the pinned native direct-energy EqM implementation.

canonical_eqm.zip preserves unmodified source, license, commit, and file hashes.
Load only named declarations: the image constructor/samplers require timm and
torchdiffeq, whereas this adapter needs only the existing PyTorch/NumPy stack.
The canonical head, forward, timestep/label conditioning, Gaussian linear path,
and velocity loss execute unchanged. Image backbone/initializer wiring and batch
shape adapt; other upstream training modes are not exposed by this adapter.
"""

import ast
import enum
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import torch
from torch import nn

CANONICAL_COMMIT = "45b9556b779899b0472628ba0f5a522a195a4081"
ARCHIVE_SHA256 = "f1d18c9eb2624b33e617db434cb58759ad99ed0e66fbe3a9ef6db38566a0f69d"
archive_path = Path(__file__).with_name("canonical_eqm.zip")
if hashlib.sha256(archive_path.read_bytes()).hexdigest() != ARCHIVE_SHA256:
    raise RuntimeError("Canonical EqM archive SHA-256 mismatch.")
with zipfile.ZipFile(archive_path) as archive:
    provenance = json.loads(archive.read("manifest.json"))
    if provenance["commit"] != CANONICAL_COMMIT:
        raise RuntimeError("Canonical EqM commit mismatch.")
    sources = {name: archive.read(name) for name in provenance["files"]}
for name, content in sources.items():
    if hashlib.sha256(content).hexdigest() != provenance["files"][name]:
        raise RuntimeError(f"Canonical source SHA-256 mismatch: {name}")


def _declarations(filename, names, namespace):
    tree = ast.parse(sources[filename], filename=filename)
    nodes = [node for node in tree.body if getattr(node, "name", None) in names]
    assert {node.name for node in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


_models = _declarations("models.py", ["modulate", "TimestepEmbedder", "LabelEmbedder", "FinalLayer", "ScalarEnergyHead", "EqM"],
                        dict(torch=torch, nn=nn, np=np, math=math))
_path = _declarations("transport/path.py", ["expand_t_like_x", "ICPlan", "GVPCPlan", "VPCPlan"], dict(th=torch, np=np))
_utils = _declarations("transport/utils.py", ["mean_flat"], dict(th=torch))
_transport = _declarations("transport/transport.py", ["ModelType", "PathType", "WeightType", "Transport"],
                          dict(th=torch, np=np, enum=enum, path=_path, mean_flat=_utils.mean_flat))


class _TokenMLP(nn.Sequential):
    def forward(self, x):
        return super().forward(x.flatten(1)).unsqueeze(1)


class ProteinScalarEqM(_models.EqM):
    """MLP protein backbone; unchanged native head, conditioning, and field.

    One pooled protein embedding is one token; no image positional signal,
    transformer blocks, class diversity, CFG dropout, or noise conditioning.
    Canonical initialization is retained for every component that is present.
    ebm selects the canonical parameterization: 'direct' (scalar head, -grad E),
    or the original-EqM FinalLayer modes 'none' (free field), 'l2' and 'dot'.
    """

    def __init__(self, dim=320, width=128, ebm="direct", classes=1):
        nn.Module.__init__(self)
        if ebm not in {"direct", "none", "l2", "dot"}:
            raise ValueError(ebm)
        self.ebm, self.uncond = ebm, True
        self.x_embedder = _TokenMLP(nn.Linear(dim, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        # One token of dim channels: canonical unpatchify maps [B,1,dim] -> [B,dim,1,1].
        self.x_embedder.patch_size, self.out_channels, self.learn_sigma = (1, 1), dim, False
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, width), requires_grad=False)
        self.t_embedder = _models.TimestepEmbedder(width)
        self.y_embedder = _models.LabelEmbedder(classes, width, 0.)
        self.blocks = nn.ModuleList()
        direct = ebm == "direct"
        self.energy_head = _models.ScalarEnergyHead(width) if direct else None
        self.final_layer = None if direct else _models.FinalLayer(width, 1, dim)
        # Reuse the exact nested linear initializer, not a retyped equivalent.
        model_tree = ast.parse(sources["models.py"])
        eqm = next(node for node in model_tree.body if getattr(node, "name", None) == "EqM")
        init = next(node for node in eqm.body if getattr(node, "name", None) == "initialize_weights")
        basic = next(node for node in init.body if getattr(node, "name", None) == "_basic_init")
        scope = dict(torch=torch, nn=nn)
        exec(compile(ast.Module(body=[basic], type_ignores=[]), "canonical_initializer", "exec"), scope)
        self.apply(scope["_basic_init"])
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        head = self.energy_head if direct else self.final_layer
        for layer in [head.adaLN_modulation[-1], head.linear]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, t=None, y=None, **kwargs):
        t = x.new_zeros(x.shape[0]) if t is None else t
        y = torch.zeros(x.shape[0], dtype=torch.long, device=x.device) if y is None else y
        if kwargs.get("energy_only", False):
            return super().forward(x, t, y, **kwargs)
        # Canonical callers enable grad around sampling; make that local here.
        if torch.is_inference_mode_enabled():
            raise RuntimeError("Energy fields require autograd; use no_grad, not inference_mode.")
        with torch.enable_grad():
            return super().forward(x, t, y, **kwargs)

    def energy(self, x):
        # dot/l2 reduce over canonical (C,H,W) dims; direct flattens, so [B,D,1,1] serves all.
        return self.forward(x.reshape(len(x), -1, 1, 1), energy_only=True)


class _FixedBatchTransport(_transport.Transport):
    def __init__(self, gamma, noise):
        super().__init__(model_type=_transport.ModelType.VELOCITY, path_type=_transport.PathType.LINEAR,
                         loss_type=_transport.WeightType.NONE, train_eps=0, sample_eps=0)
        self.gamma, self.noise = gamma.flatten(), noise

    def sample(self, clean):
        return self.gamma, self.noise, clean


def eqm_loss(model, clean, gamma, noise, y=None):
    """Canonical per-coordinate mean, then batch mean; fixed draws pair arms.
    y: optional class labels, passed through the canonical model_kwargs."""
    if clean.ndim != 2 or clean.shape != noise.shape or gamma.shape != (clean.shape[0], 1):
        raise ValueError("Expected clean/noise [B,D] and gamma [B,1].")
    clean4 = clean[:, :, None, None]
    transport = _FixedBatchTransport(gamma, noise[:, :, None, None])
    kwargs = {"train": True} if y is None else {"train": True, "y": y}
    return transport.training_losses(model, clean4, kwargs)["loss"].mean()


def protein_loss(model, clean, brightness, gamma, noise, objective):
    """Explicit protein adaptation; brightness is training-standardized."""
    if objective not in {"supervised", "combined", "eqm_only"}:
        raise ValueError(objective)
    supervised = (model.energy(clean) + brightness).square().mean() if objective != "eqm_only" else 0
    return supervised if objective == "supervised" else supervised + 0.1 * eqm_loss(model, clean, gamma, noise)
