"""Canonical EqM, imported unmodified from the hash-verified source archive.

`canonical_eqm.zip` holds the licensed EqM source (models.py, transport/) at a pinned
commit, including the `direct` scalar-energy head. This module only verifies and imports
it; it contains no model code. Dependencies: timm 1.0.15 (PatchEmbed, Attention, Mlp),
torchdiffeq 0.2.5 (imported by the canonical sampler).

    from eqm import EqM, EqM_models, create_transport, mean_flat

Run `python eqm.py` for the equivalence self-check.
"""
import hashlib
import importlib
import json
from pathlib import Path
import sys
import zipfile

COMMIT = "45b9556b779899b0472628ba0f5a522a195a4081"
ARCHIVE = Path(__file__).with_name("canonical_eqm.zip")
ARCHIVE_SHA256 = "f1d18c9eb2624b33e617db434cb58759ad99ed0e66fbe3a9ef6db38566a0f69d"

if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != ARCHIVE_SHA256:
    raise RuntimeError("canonical EqM archive SHA-256 mismatch")
with zipfile.ZipFile(ARCHIVE) as archive:
    manifest = json.loads(archive.read("manifest.json"))
    if manifest["commit"] != COMMIT:
        raise RuntimeError("canonical EqM commit mismatch")
    for name, digest in manifest["files"].items():
        if hashlib.sha256(archive.read(name)).hexdigest() != digest:
            raise RuntimeError(f"canonical source SHA-256 mismatch: {name}")

# Import straight from the zip (zipimport); the archive shadows nothing else of ours.
sys.path.insert(0, str(ARCHIVE))
try:
    _models = importlib.import_module("models")
    _transport = importlib.import_module("transport")
    _utils = importlib.import_module("transport.utils")
finally:
    sys.path.remove(str(ARCHIVE))
assert Path(_models.__file__).parent == ARCHIVE, "a different 'models' module shadowed the archive"

EqM, EqM_models = _models.EqM, _models.EqM_models
# Energy-parameterized EqM training differentiates a gradient (create_graph=True), which needs a
# double backward through attention. timm's fused SDPA kernel has no double-backward on CPU; its
# explicit softmax(QKᵀ/√d)V path computes the same function and is twice differentiable.
import timm.layers  # noqa: E402
timm.layers.set_fused_attn(False)
create_transport, mean_flat = _transport.create_transport, _utils.mean_flat


def _self_check():
    import torch

    torch.manual_seed(0)
    # 1. Faithful wiring: the paper's Table 14 sizes (S/2 33M, B/2 130M) at the paper's input.
    for name, millions in (("EqM-S/2", 33), ("EqM-B/2", 130)):
        m = EqM_models[name](input_size=32, num_classes=1000, ebm="none")
        count = sum(p.numel() for p in m.parameters())
        assert abs(count/1e6-millions) < 1, (name, count)  # the paper reports truncated millions
        print(f"{name}: {count:,} parameters (paper: {millions}M)")
    # 2. A 4x4 grid with 5 channels and patch_size=1 gives 16 tokens; unpatchify inverts patchify.
    grid = dict(input_size=4, patch_size=1, in_channels=5, hidden_size=64, depth=2, num_heads=4, num_classes=1)
    m = EqM(**grid, ebm="dot")
    assert m.x_embedder.num_patches == 16
    img = torch.randn(3, m.out_channels, 4, 4)
    tokens = img.permute(0, 2, 3, 1).reshape(3, 16, m.out_channels)  # (N, T, p*p*C), p = 1
    assert torch.equal(m.unpatchify(tokens), img)
    # Canonical init zeroes every head, so randomize them to make the checks non-vacuous.
    x, t, y = torch.randn(3, 5, 4, 4), torch.zeros(3), torch.zeros(3, dtype=torch.long)

    def randomized(ebm):
        model = EqM(**grid, ebm=ebm).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.05*torch.randn_like(p))
        return model

    def raw_output(model, x):
        h = model.x_embedder(x)+model.pos_embed
        c = model.t_embedder(t)+model.y_embedder(y, False)
        for block in model.blocks:
            h = block(h, c)
        return model.unpatchify(model.final_layer(h, c)).chunk(2, dim=1)[0]  # learn_sigma split

    # 3. direct: the returned field is exactly -grad_x E.
    m = randomized("direct")
    xr = x.clone().requires_grad_(True)
    grad = torch.autograd.grad(m(xr, t, y, energy_only=True).sum(), xr)[0]
    torch.testing.assert_close(m(x.clone(), t, y), -grad, rtol=1e-5, atol=1e-6)
    # 4. dot / l2 energies match their canonical formulas on the raw network output G.
    for ebm, formula in (("dot", lambda G, x: -(G*x).sum((1, 2, 3))), ("l2", lambda G, x: (G*G).sum((1, 2, 3))/2)):
        m = randomized(ebm)
        with torch.no_grad():
            torch.testing.assert_close(m(x, t, y, energy_only=True), formula(raw_output(m, x), x), rtol=1e-5, atol=1e-6)
    # 5. The explicit attention path equals timm's fused kernel (same function, different kernel).
    m = randomized("dot")
    with torch.no_grad():
        explicit = m(x, t, y, energy_only=True)
        for block in m.blocks:
            block.attn.fused_attn = True
        torch.testing.assert_close(m(x, t, y, energy_only=True), explicit, rtol=1e-5, atol=1e-6)
    print("PASS: canonical sizes; 16 cell tokens; unpatchify inverts patchify; direct field = -grad E; "
          "dot/l2 energies match; explicit attention = fused attention.")


if __name__ == "__main__":
    _self_check()
