"""Pure pieces of the dancer pipeline, split out so they can be tested without 80 GB of weights."""
import numpy as np
import pytest
import torch


def original_mask_81(lat_h, lat_w):
    msk = torch.ones(1, 81, lat_h, lat_w)
    msk[:, 1:] = 0
    msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
    msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
    return msk.transpose(1, 2)[0]


def test_first_frame_mask_equals_upstream_for_81_frames():
    from wan.image2video_dancer import first_frame_mask
    torch.testing.assert_close(first_frame_mask(81, 6, 10), original_mask_81(6, 10))


@pytest.mark.parametrize("frames", [1, 5, 33, 49, 121])
def test_first_frame_mask_shape_follows_frame_count(frames):
    # Upstream hard-coded 81, so any other length crashed in torch.concat.
    from wan.image2video_dancer import first_frame_mask
    m = first_frame_mask(frames, 6, 10)
    assert m.shape == (4, (frames - 1) // 4 + 1, 6, 10)
    assert m[:, 0].eq(1).all() and m[:, 1:].eq(0).all()


def test_latent_geometry_matches_upstream_arithmetic():
    from wan.image2video_dancer import latent_geometry
    h, w, max_area = 1080, 1920, 832 * 480
    ar = h / w
    exp_lat_h = round(np.sqrt(max_area * ar) // 8 // 2 * 2)
    exp_lat_w = round(np.sqrt(max_area / ar) // 8 // 2 * 2)
    assert latent_geometry(h, w, max_area, (4, 8, 8), (1, 2, 2)) == (exp_lat_h, exp_lat_w, exp_lat_h * 8, exp_lat_w * 8)


@pytest.mark.parametrize("bad", [0, 2, 80, 82])
def test_frame_num_must_be_4n_plus_1(bad):
    from wan.image2video_dancer import validate_frame_num
    with pytest.raises(ValueError, match="4n\\+1"):
        validate_frame_num(bad)


def test_guidance_passes_skip_work_that_cannot_change_the_result():
    from wan.image2video_dancer import guidance_passes
    # classic CFG, inside the pose-guidance window: three forwards
    assert guidance_passes(10, 40, 5.0, 1.0, 0.1, 0.4) == (True, True)
    # outside the window: two forwards
    assert guidance_passes(30, 40, 5.0, 1.0, 0.1, 0.4) == (True, False)
    # step-distilled models run with guide scale 1: the text-negative pass cancels out
    assert guidance_passes(10, 40, 1.0, 1.0, 0.1, 0.4) == (False, True)
    assert guidance_passes(30, 40, 1.0, 1.0, 0.1, 0.4) == (False, False)
    # condition guidance of zero also cancels out
    assert guidance_passes(10, 40, 5.0, 0.0, 0.1, 0.4) == (True, False)


def test_window_bounds_are_strict_like_upstream():
    from wan.image2video_dancer import guidance_passes
    # upstream: idx/len > st and idx/len < end
    assert guidance_passes(4, 40, 5.0, 1.0, 0.1, 0.4)[1] is False   # 0.1 is not > 0.1
    assert guidance_passes(16, 40, 5.0, 1.0, 0.1, 0.4)[1] is False  # 0.4 is not < 0.4


def test_combine_guidance_equals_upstream_formula():
    from wan.image2video_dancer import combine_guidance
    c, u, n = torch.randn(3, 2, 3)
    torch.testing.assert_close(combine_guidance(c, u, n, 5.0, 1.5), u + 5.0 * (c - u) + 1.5 * (c - n))
    torch.testing.assert_close(combine_guidance(c, u, None, 5.0, 1.5), u + 5.0 * (c - u))
    # skipped passes: guide scale 1 means the result is the conditional prediction
    torch.testing.assert_close(combine_guidance(c, None, None, 1.0, 1.5), c)
    torch.testing.assert_close(combine_guidance(c, None, n, 1.0, 1.5), c + 1.5 * (c - n))


def test_noise_is_identical_on_every_device_for_a_seed():
    from wan.image2video_dancer import initial_noise
    a = initial_noise(42, (16, 3, 4, 5), torch.device("cpu"))
    b = initial_noise(42, (16, 3, 4, 5), torch.device("cpu"))
    torch.testing.assert_close(a, b)
    assert a.dtype == torch.float32


def test_text_embedding_cache_round_trip(tmp_path):
    from wan.utils.text_cache import TextEmbeddingCache
    cache = TextEmbeddingCache(tmp_path, model_id="umt5-test")
    calls = []

    def encode(texts):
        calls.append(texts)
        return [torch.full((len(t), 4), float(len(t))) for t in texts]

    first = cache.encode(["hello", "a longer prompt"], encode)
    second = cache.encode(["hello", "a longer prompt"], encode)
    assert calls == [["hello", "a longer prompt"]]
    for x, y in zip(first, second):
        torch.testing.assert_close(x, y)
    # a different model must never reuse these embeddings
    other = TextEmbeddingCache(tmp_path, model_id="other")
    other.encode(["hello"], encode)
    assert len(calls) == 2


# ---- step-distilled sampling (LightX2V) -------------------------------------
def lightx2v_reference_sigmas(denoising_step_list, shift):
    """Verbatim arithmetic of lightx2v WanStepDistillScheduler.set_denoising_timesteps."""
    sigmas = torch.linspace(1.0, 0.0, 1001)[:-1]
    sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
    idx = [1000 - x for x in denoising_step_list]
    return sigmas[idx]


def test_distill_scheduler_matches_lightx2v_4_step_schedule():
    from wan.utils.fm_solvers_distill import FlowStepDistillScheduler
    s = FlowStepDistillScheduler(sampling_steps=4, shift=5.0, device="cpu")
    ref = lightx2v_reference_sigmas([1000, 750, 500, 250], 5.0)
    torch.testing.assert_close(s.sigmas, ref)
    torch.testing.assert_close(s.timesteps, ref * 1000)


def test_distill_scheduler_step_is_lightx2v_euler_update():
    from wan.utils.fm_solvers_distill import FlowStepDistillScheduler
    s = FlowStepDistillScheduler(sampling_steps=4, shift=5.0, device="cpu")
    x = torch.randn(1, 16, 2, 3, 3)
    v = torch.randn(1, 16, 2, 3, 3)
    sig = s.sigmas
    out = s.step(v, s.timesteps[0], x, return_dict=False)[0]
    torch.testing.assert_close(out, x - sig[0] * v + sig[1] * v)
    for t in s.timesteps[1:-1]:
        s.step(v, t, x, return_dict=False)
    last = s.step(v, s.timesteps[-1], x, return_dict=False)[0]
    torch.testing.assert_close(last, x - sig[-1] * v)


def test_distill_scheduler_other_step_counts_are_even_in_unshifted_time():
    from wan.utils.fm_solvers_distill import FlowStepDistillScheduler
    s = FlowStepDistillScheduler(sampling_steps=8, shift=5.0, device="cpu")
    torch.testing.assert_close(s.sigmas, lightx2v_reference_sigmas([1000 - 125 * i for i in range(8)], 5.0))


# ---- review findings
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
def test_noise_on_cuda_is_upstreams_device_generator():
    from wan.image2video_dancer import initial_noise
    d = torch.device("cuda")
    g = torch.Generator(device=d).manual_seed(7)
    torch.testing.assert_close(initial_noise(7, (16, 3, 4, 5), d),
                               torch.randn(16, 3, 4, 5, dtype=torch.float32, generator=g, device=d))


def test_text_cache_key_tracks_checkpoint_file_and_dtype(tmp_path):
    import os
    from wan.image2video_dancer import text_cache_model_id
    ckpt = tmp_path / "t5.pth"
    ckpt.write_bytes(b"a" * 10)
    a = text_cache_model_id(str(ckpt), 512, torch.bfloat16)
    assert a == text_cache_model_id(str(ckpt), 512, torch.bfloat16)
    assert a != text_cache_model_id(str(ckpt), 512, torch.float32)
    assert a != text_cache_model_id(str(ckpt), 256, torch.bfloat16)
    ckpt.write_bytes(b"b" * 11)
    os.utime(ckpt, (1, 1))
    assert a != text_cache_model_id(str(ckpt), 512, torch.bfloat16)


def test_text_cache_leaves_no_temp_files(tmp_path):
    from wan.utils.text_cache import TextEmbeddingCache
    cache = TextEmbeddingCache(tmp_path, model_id="m")
    cache.encode(["a", "b"], lambda ts: [torch.zeros(2, 3) for _ in ts])
    files = [f for _, _, fs in __import__("os").walk(tmp_path) for f in fs]
    assert len(files) == 2 and all(f.endswith(".safetensors") for f in files)
