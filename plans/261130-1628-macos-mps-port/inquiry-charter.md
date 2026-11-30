# Inquiry Charter: porting SteadyDancer to Apple Silicon

MODE: SOLVE (with DECIDE for the route) | Type: mostly JUDGMENT over measured facts

**Master question (precise).** What is the smallest set of changes that lets SteadyDancer-14B
produce the same kind of video on this MacBook Pro (Apple M5 Pro, 48 GB unified memory,
20-core GPU, macOS 27, no CUDA) as it does on an NVIDIA GPU, covering the whole path
(pose extraction, then generation), in a wall-clock time a person will actually wait for?

**What counts as an answer.** A command that runs on this Mac from a fresh clone and writes an
`.mp4` whose first frame is the reference image and whose motion follows the driving pose; the
time and peak memory of that run, measured, not estimated; and tests that prove the
Mac-specific code paths compute the same numbers as the original CUDA paths.

## ★★★ Essential questions (answer first)

1. Which operations in the code cannot run without CUDA, and what is the exact
   replacement for each? [FACT] Settled by reading every file on the generation path and by
   running each module on `mps`.
2. Does the 16.4-billion-parameter diffusion transformer fit in 48 GB of unified memory with
   room for activations, the VAE and macOS itself? [RESEARCH] Settled by measuring
   `torch.mps.recommended_max_memory()` and the peak during a real forward pass.
3. Can self-attention over 30,000 to 53,000 tokens run on the Apple GPU without building the
   full attention matrix, and how fast? [RESEARCH] Settled by a spike timing chunked
   attention against the matrix-multiply ceiling.
4. How long does one denoising step take, and therefore one video? [RESEARCH] Settled by
   timing real steps at 480p; this decides whether a step-distillation adapter is needed for
   the result to be usable.
5. Does every replacement compute the same numbers as the code it replaces? [FACT] Settled by
   tests that run the original formulation and the port side by side in float64 on CPU.

## ★ Supporting questions

- On unified memory, does "offload to CPU" free anything? [FACT] No: CPU and GPU share one
  pool, so a stage must be deleted, not moved. Changes how stages are sequenced.
- Does MPS autocast support bfloat16 for Conv3d, Linear and MultiheadAttention? [FACT] Spike.
- Can pose extraction run without `mmcv` compiled CUDA ops? [RESEARCH] DWPose has official
  ONNX exports of the same weights; ONNX Runtime runs on macOS.
- Is `decord` installable on Apple Silicon? [FACT] Check; replace with an always-available reader.
- Can a LightX2V step-distillation adapter be merged into this DiT, and does it keep the
  pose control? [RESEARCH] Key names must match; community workflows report that it works.
- Is 8-bit weight storage worth its dequantization cost on MPS? [RESEARCH] Spike.

## ○ Peripheral (later or dropped)

- Multi-GPU paths (FSDP, xDiT USP): no meaning on a single Mac GPU; keep them untouched for CUDA.
- Prompt extension through DashScope or Qwen: optional and unrelated to the port.
- Text-to-video entry points (`generate.py`, `text2video.py`): not part of SteadyDancer.

## ⬜ Open, needs the person

- How long is acceptable for one clip, and is a faster distilled mode (some quality change)
  acceptable as the default or only as an option? [PREFERENCE]

## Assumptions to break deliberately

- "bf16 fits": 32.8 GB of weights plus activations may push past the GPU working-set limit and
  into swap. Mitigation: optional 8-bit weights.
- "MPS has an efficient attention kernel": if `scaled_dot_product_attention` builds the full
  score matrix, one call needs hundreds of gigabytes. Mitigation: query chunking.
- "The CUDA random generator matters": it does not; seeds produce different noise on every
  platform anyway, so the port draws noise on CPU, which makes a seed portable across machines.

## Opposing view (fairness)

Someone could argue "don't port, run it in ComfyUI with the GGUF weights, which already works on
Macs". That route skips SteadyDancer's own pose alignment and augmentation (the README says so),
which the paper credits for its first-frame preservation. Porting this repository keeps the
authors' full pipeline. The report should still say when ComfyUI is the better tool.

## Sequence

Q1 → Q5 (tests for each replacement) → Q2 + Q3 (spikes) → Q4 (real run) → supporting questions.
