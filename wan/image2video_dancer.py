# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Device-agnostic port (CUDA, Apple MPS, CPU) of the SteadyDancer image-to-video pipeline.
import logging
import math
import os
import random
import sys
import time
import types
from contextlib import contextmanager
from functools import partial

import numpy as np
import torch
import torch.distributed as dist
import torchvision.transforms.functional as TF
from tqdm import tqdm

from .device import autocast, empty_cache, free_memory, is_unified_memory, resolve_device, synchronize
from .modules.clip import CLIPModel
from .modules.t5 import T5EncoderModel
from .modules.vae import WanVAE
from .utils.dit_loader import load_dancer_dit
from .utils.fm_solvers import FlowDPMSolverMultistepScheduler, get_sampling_sigmas, retrieve_timesteps
from .utils.fm_solvers_distill import FlowStepDistillScheduler
from .utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from .utils.text_cache import TextEmbeddingCache, default_cache_dir

__all__ = [
    "WanI2VDancer", "validate_frame_num", "latent_geometry", "first_frame_mask",
    "guidance_passes", "combine_guidance", "initial_noise", "text_cache_model_id",
]


# ---------------------------------------------------------------- pure helpers
def validate_frame_num(frame_num):
    if frame_num < 1 or (frame_num - 1) % 4 != 0:
        raise ValueError(f"frame_num must be 4n+1 (e.g. 33, 49, 81), got {frame_num}")


def latent_geometry(h, w, max_area, vae_stride, patch_size):
    """Latent height/width and the pixel size the video is generated at (upstream arithmetic)."""
    aspect_ratio = h / w
    lat_h = round(np.sqrt(max_area * aspect_ratio) // vae_stride[1] // patch_size[1] * patch_size[1])
    lat_w = round(np.sqrt(max_area / aspect_ratio) // vae_stride[2] // patch_size[2] * patch_size[2])
    return lat_h, lat_w, lat_h * vae_stride[1], lat_w * vae_stride[2]


def first_frame_mask(frame_num, lat_h, lat_w):
    """Mask channels marking the given first frame, ``[4, latent_frames, lat_h, lat_w]``.

    Upstream hard-coded 81 frames here; any other length crashed.
    """
    msk = torch.ones(1, frame_num, lat_h, lat_w)
    msk[:, 1:] = 0
    msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
    msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
    return msk.transpose(1, 2)[0]


def guidance_passes(idx, n_steps, guide_scale, condition_guide_scale, st_cond_cfg, end_cond_cfg):
    """Which extra forward passes step ``idx`` needs: (text-negative, pose-negative).

    A pass is skipped only when its guidance term is multiplied by zero, so the result is
    the same as upstream's: with guide scale 1 the text-negative prediction cancels out.
    """
    in_window = st_cond_cfg < idx / n_steps < end_cond_cfg
    return guide_scale != 1.0, bool(in_window and condition_guide_scale != 0.0)


def combine_guidance(cond, uncond_context, uncond_condition, guide_scale, condition_guide_scale):
    """Upstream: ``u + g (c - u) [+ g_pose (c - n)]``; ``u is None`` means ``g == 1``."""
    pred = cond if uncond_context is None else uncond_context + guide_scale * (cond - uncond_context)
    if uncond_condition is not None:
        pred = pred + condition_guide_scale * (cond - uncond_condition)
    return pred


def initial_noise(seed, shape, device):
    """Starting latent noise.

    On CUDA this is upstream's draw (a CUDA generator), so seeds reproduce upstream videos.
    Elsewhere it is drawn on CPU, which gives the same noise on every Mac and on CPU.
    """
    device = torch.device(device)
    if device.type == "cuda":
        g = torch.Generator(device=device).manual_seed(seed)
        return torch.randn(*shape, dtype=torch.float32, generator=g, device=device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(*shape, dtype=torch.float32, generator=g).to(device)


def text_cache_model_id(checkpoint_path, text_len, dtype):
    """Cache key for T5 embeddings: changes when the checkpoint file, length or dtype changes."""
    try:
        st = os.stat(checkpoint_path)
        fingerprint = f"{st.st_size}:{int(st.st_mtime)}"
    except OSError:
        fingerprint = "missing"
    return f"{os.path.basename(checkpoint_path)}:{fingerprint}:{text_len}:{dtype}"


def _to_model_range(pil_image):
    return TF.to_tensor(pil_image).sub_(0.5).div_(0.5)


def _resize_video(frames, h, w):
    """``frames``: list of ``[3, H, W]`` CPU tensors -> ``[3, T, h, w]`` (bicubic, like upstream)."""
    return torch.cat([
        torch.nn.functional.interpolate(f[None], size=(h, w), mode="bicubic").transpose(0, 1)
        for f in frames
    ], dim=1)


# ---------------------------------------------------------------- pipeline
class WanI2VDancer:

    def __init__(
        self,
        config,
        checkpoint_dir,
        device_id=0,
        rank=0,
        t5_fsdp=False,
        dit_fsdp=False,
        use_usp=False,
        t5_cpu=False,
        init_on_cpu=True,
        st_cond_cfg=0.1, end_cond_cfg=0.5,
        device=None,
        dit_quantize=None,
        loras=(),
        text_cache_dir=None,
    ):
        r"""
        Image-to-video pipeline for SteadyDancer.

        Large components are loaded when first needed. On unified-memory machines (Apple
        silicon) a component that is no longer needed is deleted rather than moved to CPU,
        because CPU and GPU share one memory pool.

        Args beyond upstream:
            device: "auto", "cuda", "mps", "cpu" or a torch.device. Defaults to cuda:device_id
                when CUDA exists, otherwise the best available device.
            dit_quantize: None or "int8" (weight-only, halves the DiT's 32.8 GB).
            loras: sequence of (path, strength) merged into the DiT at load time.
            text_cache_dir: where T5 prompt embeddings are cached; None for the default,
                False to disable.
        """
        if device is None:
            device = f"cuda:{device_id}" if torch.cuda.is_available() else "auto"
        self.device = resolve_device(device, index=device_id)
        self.config = config
        self.rank = rank
        self.use_usp = use_usp
        self.t5_cpu = t5_cpu
        self.t5_fsdp = t5_fsdp
        self.dit_fsdp = dit_fsdp
        self.checkpoint_dir = checkpoint_dir
        self.dit_quantize = dit_quantize
        self.loras = list(loras)
        self.unified_memory = is_unified_memory(self.device)

        self.num_train_timesteps = config.num_train_timesteps
        self.param_dtype = config.param_dtype
        self.vae_stride = config.vae_stride
        self.patch_size = config.patch_size
        self.sample_neg_prompt = config.sample_neg_prompt
        self.st_cond_cfg, self.end_cond_cfg = st_cond_cfg, end_cond_cfg

        from .distributed.fsdp import shard_model
        self._shard_fn = partial(shard_model, device_id=device_id)

        if text_cache_dir is False:
            self.text_cache = None
        else:
            self.text_cache = TextEmbeddingCache(
                text_cache_dir or default_cache_dir(),
                model_id=text_cache_model_id(os.path.join(checkpoint_dir, config.t5_checkpoint),
                                             config.text_len, config.t5_dtype))

        self.text_encoder = None
        self.clip = None
        self.model = None
        self.sp_size = 1
        if use_usp:
            from xfuser.core.distributed import get_sequence_parallel_world_size
            self.sp_size = get_sequence_parallel_world_size()

        self.vae = WanVAE(vae_pth=os.path.join(checkpoint_dir, config.vae_checkpoint), device=self.device)

    # ------------------------------------------------------------ component lifecycle
    def _release(self, attr, inner=None):
        """Free a component after use: delete it on unified memory, park it on CPU otherwise."""
        component = getattr(self, attr)
        if component is None:
            return
        if self.unified_memory:
            setattr(self, attr, None)
            del component
            free_memory(self.device)
        else:
            (getattr(component, inner) if inner else component).cpu()
            empty_cache(self.device)

    def _encode_text(self, texts, offload_model):
        def encode(missing):
            if self.text_encoder is None:
                t0 = time.perf_counter()
                self.text_encoder = T5EncoderModel(
                    text_len=self.config.text_len,
                    dtype=self.config.t5_dtype,
                    device=torch.device("cpu") if (self.t5_cpu or not self.unified_memory) else self.device,
                    checkpoint_path=os.path.join(self.checkpoint_dir, self.config.t5_checkpoint),
                    tokenizer_path=os.path.join(self.checkpoint_dir, self.config.t5_tokenizer),
                    shard_fn=self._shard_fn if self.t5_fsdp else None,
                )
                logging.info(f"Loaded T5 in {time.perf_counter() - t0:.1f}s")
            target = torch.device("cpu") if self.t5_cpu else self.device
            if not self.t5_cpu and not self.t5_fsdp:
                self.text_encoder.model.to(self.device)
            out = [self.text_encoder([t], target)[0] for t in missing]
            return out

        if self.text_cache is not None:
            embeddings = self.text_cache.encode(texts, encode)
        else:
            embeddings = encode(texts)
        if self.text_encoder is not None and offload_model:
            self._release("text_encoder", inner="model")
        return [e.to(self.device) for e in embeddings]

    def _encode_images(self, images, offload_model):
        if self.clip is None:
            self.clip = CLIPModel(
                dtype=self.config.clip_dtype,
                device=self.device,
                checkpoint_path=os.path.join(self.checkpoint_dir, self.config.clip_checkpoint),
                tokenizer_path=os.path.join(self.checkpoint_dir, self.config.clip_tokenizer))
        self.clip.model.to(self.device)
        feats = [self.clip.visual([img.to(self.device)[:, None, :, :]]) for img in images]
        if offload_model:
            self._release("clip", inner="model")
        return feats

    def _ensure_dit(self):
        if self.model is not None:
            if next(self.model.parameters()).device != self.device and not self.dit_fsdp:
                self.model.to(self.device)
            return
        t0 = time.perf_counter()
        target = "cpu" if self.dit_fsdp else self.device
        model, report = load_dancer_dit(
            self.checkpoint_dir, device=target, dtype=self.param_dtype,
            quantize=self.dit_quantize, loras=self.loras, return_report=True)
        if self.loras:
            logging.info(f"LoRA: merged into {report.lora_applied} weights")
            if report.lora_unmatched:
                logging.warning(f"LoRA: {len(report.lora_unmatched)} entries have no matching weight, "
                                f"e.g. {report.lora_unmatched[:3]}")
        if self.use_usp:
            from .distributed.xdit_context_parallel_dancer import usp_attn_forward, usp_dit_forward
            for block in model.blocks:
                block.self_attn.forward = types.MethodType(usp_attn_forward, block.self_attn)
            model.forward = types.MethodType(usp_dit_forward, model)
        if dist.is_initialized():
            dist.barrier()
        self.model = self._shard_fn(model) if self.dit_fsdp else model
        synchronize(self.device)
        logging.info(f"Loaded DiT ({self.dit_quantize or str(self.param_dtype)}) "
                     f"in {time.perf_counter() - t0:.1f}s")

    def _make_scheduler(self, sample_solver, sampling_steps, shift):
        if sample_solver == "unipc":
            s = FlowUniPCMultistepScheduler(
                num_train_timesteps=self.num_train_timesteps, shift=1, use_dynamic_shifting=False)
            s.set_timesteps(sampling_steps, device=self.device, shift=shift)
            return s, s.timesteps
        if sample_solver == "dpm++":
            s = FlowDPMSolverMultistepScheduler(
                num_train_timesteps=self.num_train_timesteps, shift=1, use_dynamic_shifting=False)
            timesteps, _ = retrieve_timesteps(
                s, device=self.device, sigmas=get_sampling_sigmas(sampling_steps, shift))
            return s, timesteps
        if sample_solver == "distill":
            s = FlowStepDistillScheduler(sampling_steps, shift, device=self.device,
                                         num_train_timesteps=self.num_train_timesteps)
            return s, s.timesteps
        raise NotImplementedError(f"Unsupported solver {sample_solver!r}.")

    # ------------------------------------------------------------ generation
    def generate(self,
                 input_prompt,
                 img,
                 img_x=None,
                 img_c=None,
                 condition=None,
                 condition_null=None,
                 max_area=720 * 1280,
                 frame_num=81,
                 shift=5.0,
                 sample_solver='unipc',
                 sampling_steps=40,
                 guide_scale=5.0,
                 condition_guide_scale=2.0,
                 n_prompt="",
                 seed=-1,
                 offload_model=True):
        r"""
        Generates video frames from the reference image, its pose and the driving poses.

        Returns ``[3, frame_num, H, W]`` in ``[-1, 1]`` on rank 0 (None on other ranks).
        See upstream for the meaning of each argument; ``sample_solver`` additionally
        accepts ``"distill"`` for step-distilled LoRAs (use ``guide_scale=1``).
        """
        validate_frame_num(frame_num)
        if condition is None or len(condition) < frame_num:
            raise ValueError(f"need {frame_num} positive pose frames, got {0 if condition is None else len(condition)}")
        F = frame_num
        n_steps = sampling_steps
        need_pose_negative = any(
            guidance_passes(i, n_steps, guide_scale, condition_guide_scale,
                            self.st_cond_cfg, self.end_cond_cfg)[1] for i in range(n_steps))
        if need_pose_negative and (condition_null is None or len(condition_null) < frame_num):
            raise ValueError(f"need {frame_num} negative pose frames for pose guidance")

        img = _to_model_range(img)
        img_x = _to_model_range(img_x)
        img_c = _to_model_range(img_c)
        h, w = img.shape[1:]
        lat_h, lat_w, h, w = latent_geometry(h, w, max_area, self.vae_stride, self.patch_size)
        max_seq_len = ((F - 1) // self.vae_stride[0] + 1) * lat_h * lat_w // (self.patch_size[1] * self.patch_size[2])
        max_seq_len = int(math.ceil(max_seq_len / self.sp_size)) * self.sp_size
        logging.info(f"Video {w}x{h}, {F} frames, latent {lat_w}x{lat_h}, {max_seq_len} tokens")

        seed = seed if seed >= 0 else random.randint(0, sys.maxsize)
        noise = initial_noise(seed, (16, (F - 1) // 4 + 1, lat_h, lat_w), self.device)
        msk = first_frame_mask(F, lat_h, lat_w).to(self.device)

        if n_prompt == "":
            n_prompt = self.sample_neg_prompt

        # ---- text and image encoders (each freed before the DiT is loaded)
        texts = [input_prompt] + ([n_prompt] if guide_scale != 1.0 else [])
        encoded = self._encode_text(texts, offload_model)
        context = [encoded[0]]
        context_null = [encoded[1]] if guide_scale != 1.0 else None
        clip_context_x, clip_context_c = self._encode_images([img_x, img_c], offload_model)

        # ---- VAE encodings
        y = self.vae.encode([torch.concat([
            torch.nn.functional.interpolate(img[None], size=(h, w), mode='bicubic').transpose(0, 1),
            torch.zeros(3, F - 1, h, w)], dim=1).to(self.device)])[0]
        y = torch.concat([msk, y])

        ref_x = self.vae.encode([_resize_video([img_x], h, w).to(self.device)])[0]
        ref_x = torch.concat([ref_x, torch.ones(4, 1, lat_h, lat_w, device=self.device), ref_x])

        ref_c = self.vae.encode([_resize_video([img_c], h, w).to(self.device)])[0]
        ref_c = torch.concat([ref_c, torch.zeros(4, 1, lat_h, lat_w, device=self.device), ref_c])

        conditions = self.vae.encode([_resize_video(
            [_to_model_range(c) for c in condition[:F]], h, w).to(self.device)])[0]
        conditions_null = None
        if need_pose_negative:
            conditions_null = self.vae.encode([_resize_video(
                [_to_model_range(c) for c in condition_null[:F]], h, w).to(self.device)])[0]
        del img, img_x, img_c

        # ---- denoising
        if offload_model:
            free_memory(self.device)  # the VAE leaves ~20 GB in the MPS allocator pool at 480p
        self._ensure_dit()
        base = dict(clip_fea_c=clip_context_c, clip_fea_x=clip_context_x, seq_len=max_seq_len,
                    y=[y], ref_c=ref_c, ref_x=ref_x)
        arg_c = dict(base, context=context, condition=conditions)
        arg_null_context = dict(base, context=context_null, condition=conditions)
        arg_null_condition = dict(base, context=context, condition=conditions_null)

        @contextmanager
        def noop_no_sync():
            yield

        no_sync = getattr(self.model, 'no_sync', noop_no_sync)
        sample_scheduler, timesteps = self._make_scheduler(sample_solver, sampling_steps, shift)
        latent = noise
        n_forward = 0
        t_start = time.perf_counter()
        with autocast(self.device, self.param_dtype), torch.no_grad(), no_sync():
            for idx, t in enumerate(tqdm(timesteps, disable=self.rank != 0)):
                timestep = torch.stack([t]).to(self.device)
                latent_model_input = [latent]
                need_neg_text, need_neg_pose = guidance_passes(
                    idx, len(timesteps), guide_scale, condition_guide_scale,
                    self.st_cond_cfg, self.end_cond_cfg)

                cond = self.model(latent_model_input, t=timestep, **arg_c)[0]
                uncond_context = uncond_condition = None
                if need_neg_text:
                    uncond_context = self.model(latent_model_input, t=timestep, **arg_null_context)[0]
                if need_neg_pose:
                    uncond_condition = self.model(latent_model_input, t=timestep, **arg_null_condition)[0]
                n_forward += 1 + need_neg_text + need_neg_pose
                noise_pred = combine_guidance(cond, uncond_context, uncond_condition,
                                              guide_scale, condition_guide_scale)
                del cond, uncond_context, uncond_condition

                latent = sample_scheduler.step(
                    noise_pred.unsqueeze(0), t, latent.unsqueeze(0), return_dict=False)[0].squeeze(0)
                del noise_pred, latent_model_input, timestep
        synchronize(self.device)
        elapsed = time.perf_counter() - t_start
        logging.info(f"Denoised in {elapsed:.0f}s ({n_forward} DiT passes, "
                     f"{elapsed / max(n_forward, 1):.1f}s each)")
        if self.device.type == "mps":
            logging.info(f"MPS memory in use by the driver: {torch.mps.driver_allocated_memory() / 2**30:.1f} GiB")

        if offload_model:
            self._release("model")
        del noise, arg_c, arg_null_context, arg_null_condition, base, sample_scheduler

        videos = None
        if self.rank == 0:
            t0 = time.perf_counter()
            videos = self.vae.decode([latent])
            synchronize(self.device)
            logging.info(f"VAE decode in {time.perf_counter() - t0:.0f}s")
        if offload_model:
            free_memory(self.device)
        if dist.is_initialized():
            dist.barrier()
        return videos[0] if self.rank == 0 else None
