"""T2.B2, loading the encoder and its processor (src/cxr/shared/features.py), with a very small model of random weights.

These tests need the extra "encoder" (transformers). Without it they are skipped with a warning that names what was not
compared; FEATURE_REQUIRE_PROCESSOR=1 turns the skip into a failure. Nothing is downloaded.
Fixed seeds: 6251, 6253, 6255, 6271 to 6274. More seeds: FEATURE_TEST_SEEDS="6291 6292".
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import socket
import warnings

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from cxr.shared import features as F
from tests import synthetic_features as S

ROUND_2 = [6271, 6272, 6273, 6274]
EXTRA = ROUND_2 + [int(s) for s in os.environ.get("FEATURE_TEST_SEEDS", "").replace(",", " ").split()]
FILES = ("config.json", "preprocessor_config.json", "model.safetensors")


def need_transformers() -> None:
    if importlib.util.find_spec("transformers") is None:
        text = ("transformers is not installed: loading, geometry and masks were NOT compared with the real processor "
                "(R4, R6, R8)")
        if os.environ.get("FEATURE_REQUIRE_PROCESSOR") == "1":
            pytest.fail(text)
        warnings.warn(text, stacklevel=2)
        pytest.skip(text)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any attempt to reach the network is an error."""
    def refuse(*_args, **_kwargs):
        raise AssertionError("a test tried to use the network")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """A folder with the three files of a tiny model: 28 pixels, patches of 14, 24 values. And its settings."""
    need_transformers()
    import torch
    from transformers import Dinov2Config, Dinov2Model

    folder = tmp_path_factory.mktemp("small")
    torch.manual_seed(6251)
    config = Dinov2Config(hidden_size=24, num_hidden_layers=1, num_attention_heads=2, mlp_ratio=2, image_size=28,
                          patch_size=14)
    Dinov2Model(config).save_pretrained(folder)
    changes = {"size": {"shortest_edge": 28}, "crop_size": {"height": 28, "width": 28}}
    (folder / "preprocessor_config.json").write_text(json.dumps({**S.PUBLISHED, **changes}))
    sha = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in FILES}
    return folder, {"sha256": sha, "processor": {**S.SETTINGS, **changes}, "input_size": 28, "dim": 24}


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    """The real processor with the published settings."""
    need_transformers()
    folder = tmp_path_factory.mktemp("published")
    S.write_processor_files(folder)
    return F.load_processor(S.encoder_spec(folder))


# ---------------------------------------------------------------------------------------------
# files and model (R1, R2, R18)
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", FILES)
def test_loading_changed_file_stops(small, tmp_path, name):
    folder, settings = small
    for file in FILES:
        (tmp_path / file).write_bytes((folder / file).read_bytes())
    spec = S.encoder_spec(tmp_path, **settings)
    F.check_files(spec)
    data = bytearray((tmp_path / name).read_bytes())
    data[len(data) // 2] ^= 1
    (tmp_path / name).write_bytes(data)
    for load in (F.check_files, F.load_encoder):
        with pytest.raises(ValueError, match=name):
            load(spec)
    (tmp_path / name).unlink()
    with pytest.raises(FileNotFoundError, match=name):
        F.check_files(spec)


def test_loading_refuses_main_and_short_hash():
    assert S.encoder_spec().revision == S.REVISION
    for revision in ("main", S.REVISION[:7], S.REVISION.upper(), S.REVISION + "0", ""):
        with pytest.raises(ValidationError, match="revision"):
            S.encoder_spec(revision=revision)
    good = S.encoder_spec().sha256
    for sha in ({**good, "config.json": "abc"}, {k: v for k, v in good.items() if k != "config.json"},
                {**good, "training_images.csv": "0" * 64}):
        with pytest.raises(ValidationError, match="sha256"):
            S.encoder_spec(sha256=sha)
    with pytest.raises(ValidationError):
        S.encoder_spec(input_size=520)                                               # not a whole number of patches
    with pytest.raises(ValidationError):
        S.encoder_spec(processor={**S.SETTINGS, "size": {"shortest_edge": 224}})     # does not fit input_size


def test_loading_without_network(small):
    import torch

    folder, settings = small
    spec = S.encoder_spec(folder, **settings)
    model = F.load_encoder(spec)                                                     # no_network is active
    assert not model.training and {p.dtype for p in model.parameters()} == {torch.float32}
    assert model.config._attn_implementation == "sdpa"
    pixels = np.random.default_rng(6251).normal(0, 1, (3, 28, 28)).astype(np.float32)
    cls, patches = F.embed_batch(model, [pixels], np.zeros_like(pixels), spec)
    assert cls.shape == (1, 24) and patches.shape == (1, 4, 24) and not cls.requires_grad
    with torch.inference_mode():
        full = model(pixel_values=torch.from_numpy(np.stack([pixels, *[np.zeros_like(pixels)] * 3]))).last_hidden_state
    assert torch.equal(torch.cat([cls[0][None], patches[0]]), full[0])


def test_loading_other_shape_stops(small):
    folder, settings = small
    wrong = {"dim": {"dim": 768}, "patch_size": {"patch_size": 7},
             "input_size": {"input_size": 56, "processor": {**S.SETTINGS, "size": {"shortest_edge": 56},
                                                            "crop_size": {"height": 56, "width": 56}}}}
    for name, change in wrong.items():
        with pytest.raises(ValueError, match=name):
            F.load_encoder(S.encoder_spec(folder, **{**settings, **change}))


def test_loading_no_gpu_no_fallback(small, monkeypatch):
    import torch

    folder, settings = small
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="GPU"):
        F.load_encoder(S.encoder_spec(folder, **settings, device="cuda"))


def test_loading_deterministic_mode(monkeypatch):
    import torch

    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    before = torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark
    tf32 = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
        settings = F.fix_calculation()
        assert torch.backends.cudnn.allow_tf32 is False                              # the patch embedding needs this
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert settings["cudnn_allow_tf32"] is False and settings["matmul_allow_tf32"] is False
        assert torch.are_deterministic_algorithms_enabled() and not torch.backends.cudnn.benchmark
        assert not torch.is_deterministic_algorithms_warn_only_enabled()             # an error, not only a warning
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        assert json.loads(json.dumps(settings)) == settings and settings["use_deterministic_algorithms"] is True
    finally:
        torch.use_deterministic_algorithms(before[0])
        torch.backends.cudnn.benchmark = before[1]
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = tf32


# ---------------------------------------------------------------------------------------------
# processor (R4)
# ---------------------------------------------------------------------------------------------

def test_processor_pil_is_accepted(real):
    assert real.backend == "pil"
    assert real(images=Image.new("L", (600, 700)), return_tensors="np")["pixel_values"].dtype == np.float32


def test_processor_named_torchvision_stops(tmp_path, monkeypatch):
    need_transformers()
    S.write_processor_files(tmp_path)
    if importlib.util.find_spec("torchvision") is None:                              # only a warning, and "pil" is used
        with pytest.raises(ValueError, match="backend"):
            F.load_processor(S.encoder_spec(tmp_path, backend="torchvision"))
    from transformers import AutoImageProcessor

    class Other:
        backend = "torchvision"
    monkeypatch.setattr(AutoImageProcessor, "from_pretrained", lambda *_a, **_k: Other())
    with pytest.raises(ValueError, match="backend"):
        F.load_processor(S.encoder_spec(tmp_path))


@pytest.mark.parametrize(("name", "value"), [
    ("size", {"shortest_edge": 512}), ("crop_size", {"height": 504, "width": 518}), ("resample", 2),
    ("image_mean", [0.5307, 0.5307, 0.53]), ("image_std", [0.25, 0.25, 0.25]), ("rescale_factor", 0.0039),
    ("do_resize", False), ("do_center_crop", False), ("do_rescale", False), ("do_normalize", False),
    ("do_convert_rgb", False)])
def test_processor_changed_setting_stops(tmp_path, name, value):
    need_transformers()
    assert set(S.SETTINGS) == {"size", "crop_size", "resample", "image_mean", "image_std", "rescale_factor",
                               "do_resize", "do_center_crop", "do_rescale", "do_normalize", "do_convert_rgb"}
    S.write_processor_files(tmp_path, **{name: value})
    with pytest.raises(ValueError, match=name):
        F.load_processor(S.encoder_spec(tmp_path))


# ---------------------------------------------------------------------------------------------
# our geometry and masks against the real processor (R6, R8)
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [6253, *EXTRA])
def test_real_geometry(real, seed):
    """Our crop has the same pixels as the crop of the real processor, on films of noise."""
    rng = np.random.default_rng(seed)
    sizes = [(3056, 2544), (2544, 3056), (1024, 1024), (518, 521), (525, 518), (2001, 1999), (431, 1290), (518, 518)]
    sizes += [(int(a), int(a * s)) for a, s in zip(rng.integers(450, 1500, 6), rng.uniform(1, 2, 6), strict=True)]
    for rows, cols in sizes:
        film = Image.fromarray(rng.integers(0, 256, (rows, cols), dtype=np.uint8))
        values = real(images=film, return_tensors="np")["pixel_values"][0]
        got = np.rint((values * 0.2583 + 0.5307) * 255).astype(int)
        geo = F.geometry(rows, cols, 518, 14)
        small = np.asarray(film.convert("RGB").resize((geo.new_cols, geo.new_rows), Image.Resampling.BICUBIC))
        want = small[geo.top:geo.top + 518, geo.left:geo.left + 518].transpose(2, 0, 1)
        assert np.array_equal(got, want), (rows, cols)


@pytest.mark.parametrize("seed", [6255, *EXTRA])
def test_real_masks_follow_the_image(real, tmp_path, seed):
    limits = {"same size": 0.01, "whole patches": 6, "other": 3}                      # R8, never widened
    for kind, limit in limits.items():
        found = S.follow(tmp_path, seed, kind, 6, real)
        worst, shifted = max(f.error for f in found), [v for f in found for v in f.shifted]
        print(f"seed {seed}, {kind}: at most {worst:.4f} off; shifted mask at least {min(shifted):.1f}")
        assert worst <= limit and min(shifted) > 10


def test_real_processor_is_not_skipped_silently(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    monkeypatch.delenv("FEATURE_REQUIRE_PROCESSOR", raising=False)
    with pytest.warns(UserWarning, match="NOT compared"), pytest.raises(pytest.skip.Exception):
        need_transformers()
    monkeypatch.setenv("FEATURE_REQUIRE_PROCESSOR", "1")
    with pytest.raises(pytest.fail.Exception):
        need_transformers()
