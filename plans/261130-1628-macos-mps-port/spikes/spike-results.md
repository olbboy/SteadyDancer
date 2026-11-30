# Spike results — SteadyDancer on Apple M5 Pro (48 GB, MPS)

Machine: Apple M5 Pro, 48 GB unified memory, 20-core GPU, macOS 27.2.1, torch 2.15.0.
`torch.mps.recommended_max_memory()` = 37.44 GiB. All numbers below were measured in this session.

## 1. GPU kernels (spike_mps_kernels.py → spike_mps_kernels.out)

| Measurement | Result |
|---|---|
| bf16 matmul | 28–29 TFLOPS |
| int8 weight expansion inside a Linear | +3 % time (176.3 → 181.9 ms) |
| SDPA 480p (L = 35 880), query chunk 512 / 1024 / 2048 / 4096 MB | 1834 / 1528 / 1311 / 1353 ms |
| SDPA 576p (L = 52 992) | 3.0–3.2 s |
| MLX fused SDPA 480p / 576p | 1464 / 3308 ms (not faster → MLX not needed) |

Decision: attention chunk default 2048 MB (`STEADYDANCER_ATTN_CHUNK_MB`).

## 2. Wan2.1 VAE on MPS (real weights `Wan2.1_VAE.pth`)

| Case | MPS | CPU |
|---|---|---|
| 9 frames 640×480 encode + decode | 9.2 s | 174.5 s |
| latent difference MPS vs CPU (relative) | 1.9e-6 | — |
| reconstruction PSNR | 38.73 dB | 38.73 dB |
| decode 81 frames 832×480 | 51.0 s, allocator pool 20.7 GB (live 0.85 GB after) | — |
| encode 81 frames 832×480 | 32.5 s | — |

Consequence: the allocator pool must be emptied after the VAE encodes and before the DiT loads.

## 3. Pose (ONNX Runtime port of YOLOX + DWPose) vs the upstream CUDA/mmpose example

Same reference image and driving video as `preprocess/output/video00001_img00001/example`.
Metric: share of upstream skeleton pixels found within 2 px in our render ("recall"), frames 0–225 every 3rd.

| Variant | recall mean | recall median | precision mean | recall p10 |
|---|---|---|---|---|
| RGB input + flip test (mmpose config; shipped) | 0.906 | 0.949 | 0.903 | 0.734 |
| BGR input + flip test | 0.669 | 0.693 | 0.648 | 0.538 |
| RGB input, no flip test | 0.803 | 0.832 | 0.799 | 0.667 |

Residual differences come from fast-motion frames (worst frame 162: one arm read differently) and from the
detector being Megvii YOLOX-L (ONNX) rather than the mmdet YOLOX-L checkpoint. Frames 226+ of the
upstream example are empty on both sides.

Speed: 157 ms per frame with 6 detected people and flip test; `pose_align.py` on 226 frames = 25 s,
`pose_align_withdiffaug.py` = 28 s.

### ONNX Runtime execution provider (10 frames of data/videos/00001, people matched by neck position)

| Provider | ms / frame | body-joint difference vs CPU provider |
|---|---|---|
| CPU | 166 | — |
| CoreML default (fp16 accumulation) | 39 | median 1.67 px, max 2.55 px |
| CoreML MLProgram, CPU+GPU, fp32 accumulation (shipped default) | 43 | 0.00 px |
| CoreML MLProgram, CPU only | 242 | 0.00 px |

Upstream parity with the shipped provider: recall mean 0.901, median 0.945, precision 0.899, p10 0.716
(same as the fp16 run within noise; the shipped one is the one that equals the CPU provider).

## 4. End to end, real weights — fast mode (`--fast`, 81 frames, `--size 832*480`)

Bundled example `video00001_img00001/example`, seed 106060. Output 528×736 (the reference image is
portrait), 81 frames, 16 fps, 31 878 tokens per pass. Log: `outputs/fast_81f.log`.

| Stage | Time |
|---|---|
| LoRA download (first run only, 738 MB) | 90 s |
| T5 load | 9 s |
| CLIP load + image encodes + VAE encodes | 93 s (log timestamps 19:31:14 → 19:32:47) |
| DiT stream + int8 + LoRA merge (1261 weights) | 67.5 s |
| Denoising: 5 DiT passes (4 steps + 1 pose-guidance pass) | 505 s (101 s / pass) |
| VAE decode | 50 s |
| **Total** | **822 s (13.7 min); ≈ 12.2 min without the one-time download** |

Memory: macOS peak memory footprint 33.4 GB; MPS driver 29.0 GiB after denoising; 0 swaps.
Visual check: identity, clothing and background kept; hands follow the driving pose (contact sheet reviewed).

## 5. Fast vs faithful at 33 frames (same image, poses, prompt, seed 106060; 13 662 tokens per pass)

| | Fast (`--fast`) | Faithful (UniPC, 40 steps, text CFG 5, pose CFG 1) |
|---|---|---|
| DiT passes | 5 | 91 (40 + 40 text-negative + 11 pose-negative) |
| Seconds per pass | 36.6 | 39.7 |
| Denoising | 183 s | 3612 s |
| Total wall time | 313 s (5.2 min) | 3716 s (62 min) |
| T5 | skipped (prompt embedding cached by the 81-frame run) | loaded, 6.6 s (negative prompt not cached yet) |
| DiT load | 67 s (with LoRA merge) | 30 s (no LoRA) |
| Peak memory footprint | 26.2 GB | 27.0 GB |
| Frame-to-frame pixel change, median / max | 4.48 / 7.91 | 6.56 / 11.81 |
| Top band (street, trees) vs reference image, mean abs diff | 8.4 | 26.8 |

Visual check (contact sheet of frames 0/8/16/24/32 against the driving skeleton): both follow the pose and keep
identity. Faithful has stronger contrast and livelier expressions; its camera drifts more (higher top-band
difference). Fast is steadier and slightly softer. No swaps in either run.

## 6. Owner's own pair (fast mode, 81 frames, 2026-11-30 21:22)

Reference: portrait photo 1024×1536 (white dress, meadow). Driving: 1080×1920 30 fps outfit-change clip;
used seconds 3.07–8.3 (full-body part, first frame standing straight for alignment), resampled to 16 fps
so motion plays at real speed. Log: `outputs/user_ootd_meadow_81f.log`.

| Stage | Result |
|---|---|
| Pose align (83 frames) | 9.4 s |
| DiT load (int8 + LoRA) | 69.4 s |
| Denoising | 603 s (5 passes × 120.7 s) |
| VAE decode | 49 s |
| Total | 833 s (13.9 min), peak footprint 32.8 GB, 0 swaps, output 512×768 |

Visual check (frames 0/12/…/80 against the aligned skeleton, plus frames around the driving clip's hard cuts):
identity, dress and meadow kept; hands-on-hips, arms-out and swaying poses followed; the driving video's hard
cuts come out as smooth transitions, not jumps. The long dress hides most of the leg kicks; some hands close
into fists; the last frame has the head turned with hair flying.
