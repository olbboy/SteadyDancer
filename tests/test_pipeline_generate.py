"""End-to-end ``WanI2VDancer.generate`` with a tiny real DiT and stand-in T5 / CLIP / VAE.

The real encoders need 17 GB of weights; the logic under test here is the orchestration:
which forward passes run, what is freed when, caching, and determinism.
"""
import numpy as np
import pytest
import torch
from easydict import EasyDict
from PIL import Image

from conftest import requires_mps
from test_model_dancer_equivalence import TINY

import wan.image2video_dancer as pipeline_mod


class FakeT5:
    built = 0

    def __init__(self, text_len, dtype, device, checkpoint_path, tokenizer_path, shard_fn=None):
        FakeT5.built += 1
        self.model = torch.nn.Linear(1, 1)
        self.calls = []

    def __call__(self, texts, device):
        FakeT5.last_texts = getattr(FakeT5, "last_texts", []) + list(texts)
        g = torch.Generator().manual_seed(len(texts[0]))
        return [torch.randn(5, TINY["text_dim"], generator=g).to(device) for _ in texts]


class FakeClip:
    def __init__(self, dtype, device, checkpoint_path, tokenizer_path):
        self.model = torch.nn.Linear(1, 1)

    def visual(self, videos):
        g = torch.Generator().manual_seed(3)
        return torch.randn(1, 257, 1280, generator=g).to(videos[0].device)


class FakeVAE:
    def __init__(self, vae_pth, device):
        self.device = device

    def encode(self, videos):
        v = videos[0]
        t = (v.shape[1] - 1) // 4 + 1
        # deterministic, content-dependent latent so conditions differ from each other
        pooled = torch.nn.functional.adaptive_avg_pool3d(v[None].float().cpu(), (t, v.shape[2] // 8, v.shape[3] // 8))[0]
        return [pooled.mean(0, keepdim=True).repeat(16, 1, 1, 1).to(v.device)]

    def decode(self, zs):
        z = zs[0]
        frames = (z.shape[1] - 1) * 4 + 1
        return [torch.tanh(torch.nn.functional.interpolate(
            z[:3][None], size=(frames, z.shape[2] * 8, z.shape[3] * 8), mode="nearest")[0])]


@pytest.fixture()
def pipe(tmp_path, monkeypatch):
    from wan.modules.model_dancer import WanModel
    torch.manual_seed(5)
    model = WanModel(**TINY).eval()
    torch.nn.init.normal_(model.head.head.weight, std=0.02)
    model.save_pretrained(tmp_path / "ckpt", safe_serialization=True)

    monkeypatch.setattr(pipeline_mod, "T5EncoderModel", FakeT5)
    monkeypatch.setattr(pipeline_mod, "CLIPModel", FakeClip)
    monkeypatch.setattr(pipeline_mod, "WanVAE", FakeVAE)
    FakeT5.built, FakeT5.last_texts = 0, []

    passes = []
    real_loader = pipeline_mod.load_dancer_dit

    def counting_loader(*a, **k):
        m, report = real_loader(*a, **k)
        m.register_forward_pre_hook(lambda mod, args, kwargs: passes.append(kwargs["context"] is not None
                                                                              and kwargs["condition"] is not None),
                                    with_kwargs=True)
        return m, report

    monkeypatch.setattr(pipeline_mod, "load_dancer_dit", counting_loader)
    cfg = EasyDict(num_train_timesteps=1000, param_dtype=torch.float32, vae_stride=(4, 8, 8),
                   patch_size=(1, 2, 2), sample_neg_prompt="blurry", t5_checkpoint="t5.pth",
                   t5_tokenizer="tok", text_len=TINY["text_len"], t5_dtype=torch.float32,
                   clip_dtype=torch.float32, clip_checkpoint="clip.pth", clip_tokenizer="tok",
                   vae_checkpoint="vae.pth")

    def make(**kw):
        p = pipeline_mod.WanI2VDancer(cfg, str(tmp_path / "ckpt"), device=kw.pop("device", "cpu"),
                                      text_cache_dir=str(tmp_path / "cache"), **kw)
        p.unified_memory = True  # exercise the Apple-silicon delete-not-offload path
        return p

    return make, passes


def _frames(n, seed):
    rng = np.random.default_rng(seed)
    return [Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)) for _ in range(n)]


def _run(p, **kw):
    img = _frames(1, 0)[0]
    args = dict(img=img, img_x=img, img_c=_frames(1, 1)[0], condition=_frames(5, 2),
                condition_null=_frames(5, 3), max_area=64 * 64, frame_num=5, sampling_steps=4,
                guide_scale=5.0, condition_guide_scale=1.0, seed=42, offload_model=True)
    args.update(kw)
    return p.generate("a person dancing", **args)


def test_generate_runs_end_to_end_and_frees_components(pipe):
    make, passes = pipe
    p = make(st_cond_cfg=0.1, end_cond_cfg=0.5)
    video = _run(p)
    assert video.shape == (3, 5, 64, 64) and torch.isfinite(video).all()
    # 4 steps x (cond + text-negative) + pose-negative only at idx 1 (0.1 < 1/4 < 0.5)
    assert len(passes) == 9
    assert p.text_encoder is None and p.clip is None and p.model is None
    assert FakeT5.last_texts == ["a person dancing", "blurry"]


def test_guide_scale_one_skips_text_negative_and_its_encoding(pipe):
    make, passes = pipe
    p = make(st_cond_cfg=0.1, end_cond_cfg=0.5)
    _run(p, guide_scale=1.0)
    assert len(passes) == 4 + 1
    assert FakeT5.last_texts == ["a person dancing"]


def test_same_seed_same_video_and_prompt_cache_skips_t5(pipe):
    make, _ = pipe
    a = _run(make())
    b = _run(make())
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert FakeT5.built == 1, "second run must read embeddings from the disk cache"
    c = _run(make(), seed=43)
    assert not torch.equal(a, c)


def test_distill_solver_runs_through_generate(pipe):
    make, passes = pipe
    video = _run(make(end_cond_cfg=0.0), sample_solver="distill", guide_scale=1.0, shift=5.0)
    assert video.shape == (3, 5, 64, 64) and len(passes) == 4


@requires_mps
def test_generate_on_mps_matches_cpu(pipe):
    make, _ = pipe
    cpu = _run(make())
    mps = _run(make(device="mps")).cpu()
    assert ((mps - cpu).norm() / cpu.norm()).item() < 1e-3
