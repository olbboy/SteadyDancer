# Port SteadyDancer to Apple silicon (M5 Pro, 48 GB, MPS)

Status: **done, verified end to end with real weights** (2026-11-30). Nothing committed yet.
Branch `macos-mps-port`, base `866a721` (upstream). Evidence: `spikes/spike-results.md`.
Question charter: `inquiry-charter.md`. Review: `../reports/code-reviewer-261130-1730-macos-port-review.md`.

## Phases

| # | Phase | Status | Proof |
|---|---|---|---|
| 1 | Essential questions + GPU kernel spike (matmul, SDPA chunking, int8, MLX) | done | spikes/spike_mps_kernels.out |
| 2 | CUDA-free DiT: real RoPE, CPU float64 embeddings, chunked SDPA, explicit fp32 norms | done | tests/test_model_dancer_equivalence.py (vs upstream oracle) |
| 3 | Memory: streaming meta loader, weight-only int8, LoRA merge, delete-not-offload, T5/CLIP mmap | done | tests/test_dit_loader.py; 33.4 GB peak at 81 frames |
| 4 | Pipeline + CLI: lazy components, skipped zero-weight passes, any 4n+1 frames, `--fast` (LightX2V), text cache | done | tests/test_pipeline_*.py, tests/test_cli.py |
| 5 | Pose without mmcv: YOLOX + DWPose on ONNX Runtime (CoreML fp32), OpenCV frames | done | tests/test_pose_onnx.py; 0.945 median parity with upstream example |
| 6 | Red-team review and fixes (LoRA mismatch error, CUDA noise parity, spec validation, cache keys) | done | 96 tests pass, 1 CUDA-only skip |
| 7 | Real runs: fast 81 f, fast 33 f, faithful 33 f | done | outputs/*.mp4, outputs/*.log |
| 8 | Docs: README "Running on macOS", requirements-macos.txt | done | README.md |

## Key numbers (measured)

- Fast mode, 81 frames 528×736: 13.7 min total, 5 DiT passes × 101 s, peak 33.4 GB, no swap.
- Faithful mode (upstream sampler), 33 frames: 62 min, 91 passes × 40 s, peak 27.0 GB.
- VAE on MPS equals CPU to 1.9e-6 relative, 19× faster.

## Not verified

- CUDA paths after the port (single GPU and multi-GPU USP/FSDP): code read and unit-tested on CPU only; no CUDA machine.
- Faithful mode at 81 frames (estimated ≈ 2.5 h; not run).
- 720p (`--size 1280*720`) memory and time on this Mac.

## Follow-ups (not started)

- Cache the int8 + LoRA-merged DiT on disk to cut the 30–67 s load (only if repeated runs make it matter).
- `SteadyDancer-14B/.cache` holds 12 GB of partial files from the interrupted first download; safe to delete by hand.
