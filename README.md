# Diffusion Forge

**Zero-Dependency From-Scratch Image Model Foundry & Streaming Checkpoint Workbench (.NET 10)**

Sibling tool to `model-studio-ide` (LLMs) and `lora-forge` (LoRA datasets & adapters), dedicated to **curating datasets at scale, training clean-room Rectified Flow DiT image models from scratch, and engineering full diffusion checkpoints** for `haven-diffusion` / `sd.cpp` / Diffusers.

## Core Capabilities

### From-Scratch Image Model Foundry
- **Scale Dataset Curator & WebDataset `.tar` Sharder (`curate`)**: Zero-dependency binary image header + EOF truncation auditor (`PNG` `IHDR`/`IEND`/`acTL`, `JPEG` `SOF`/`EXIF`/`FFD9`, `WebP` `VP8`/`VP8L`/`VP8X`, `BMP`; rejects corrupt, truncated, low-res, extreme-aspect, and animated files), parallel SHA-256 deduplication, 64px aspect-ratio bucketing, and streaming POSIX `ustar` `.tar` shard packing with `dataset_manifest.json`.
- **Local Vision Shard Auto-Captioner (`caption`)**: Speaks natively to `haven-server` (Gemma 4 / Ava 4.5 single-file SigLIP via `/health` + `/v1/models` + `/v1/chat/completions`), Ollama, and OpenAI Vision endpoints with `DenseProse` / `ShortTags` styles, refusal filtering, Gemma 4 thought-tag stripping, 1-image preview testing, and resumable batch captioning.
- **Rectified Flow Latent DiT Architect (`blueprint`, `emit-scratch`)**: Exact parameter, forward GFLOPs (`256px`/`512px`/`1024px`), and BF16/Q8/AdamW+EMA budget calculator across `Tiny` (~50M) → `XL` (~1.6B) presets. Emits a complete, self-contained training foundry:
  - `model_dit.py` — Clean-room `HavenDiT` (2D Axial RoPE, Per-Head QK-RMSNorm, Cross-Attention, SwiGLU, adaLN-Zero, and built-in Rectified Flow Euler CFG sampler) with exact 1:1 parameter parity to `DitBlueprint`.
  - `precache_latents.py` — Streams WebDataset `.tar` shards through frozen 16-ch FLUX / 4-ch SDXL VAEs + T5/CLIP text encoders into packed BF16 `.pt` latent shards (with optional `gsutil` upload).
  - `train_dit_scratch.py` — Unified CUDA (`BF16`) and Cloud TPU `v5e`/`v6e` (`torch_xla` `xmp.spawn`) Rectified Flow trainer with Logit-Normal `t`, CFG caption dropout, EMA, progressive `256 -> 512 -> 1024` resolution stage handoff, `--synthetic` zero-dataset smoke mode, and `HavenDit` EMA SafeTensors export.

### Streaming Checkpoint Workbench
- **Zero-Copy Checkpoint Inspector (`inspect`)**: Parses SafeTensors and GGUF v2/v3 headers without loading multi-GB payloads; classifies `SD 1.5`, `SD 2.1`, `SDXL`, `PonyXL`, `SD3`, `FLUX.1`, `Wan`, `LTX-2`, and `HavenDit`.
- **Streaming Checkpoint Surgeon (`forge`)**: Strips bloated `model_ema.*` weights, casts `F32`/`F16`/`BF16` with FP32 VAE/Norm precision guards, and swaps external VAE/CLIP SafeTensors cleanly.
- **Block-Weighted Merger & LoRA Baker (`merge`, `bake-lora`)**: Linear or SLERP block-weighted checkpoint merging and exact permanent LoRA baking (`W' = W + strength * (alpha / r) * (Up @ Down)`).
- **Constant-RAM 2-Pass Native GGUF v3 Exporter (`export-gguf`)**: Streams one tensor at a time directly from SafeTensors to GGML `Q8_0`/`BF16`/`F16`/`F32` with 32-byte alignment and F16 precision guards on `conv_in`/`conv_out`/`patch_embed`/`time_embed`/`t_embedder`/`final_layer`/`norm`/VAE tensors.
- **Architecture-Accurate Full Checkpoint Fine-Tuner (`emit`)**: Emits CUDA (`diffusers` + `accelerate`) and multi-chip Cloud TPU (`torch_xla` disjoint per-chip sharding) trainers for `SD 1.5`, `SDXL`/`PonyXL` (dual CLIP + `added_cond_kwargs`), and `FLUX.1` (`FluxTransformer2DModel` + Rectified Flow velocity matching).

## Quick Start

```bash
dotnet run                                                      # Launch 7-tab WPF Workbench (Windows)
dotnet run -- test                                              # Run full unit test suite (16 tests)

# From-Scratch Image Model Foundry
dotnet run -- caption ./raw_images --endpoint http://127.0.0.1:11436 --style dense
dotnet run -- curate ./raw_images ./shards --res 512 --min-side 256 --shard-size 1000
dotnet run -- blueprint --preset b --vae flux16 --te t5base
dotnet run -- emit-scratch ./my_dit_foundry --preset b --backend tpu --name haven_dit_v1

# Streaming Checkpoint Workbench
dotnet run -- inspect model.safetensors
dotnet run -- forge in.safetensors out.safetensors --precision bf16
dotnet run -- bake-lora base.safetensors lora.safetensors baked.safetensors --strength 0.85
dotnet run -- export-gguf baked.safetensors model-q8_0.gguf --quant q8_0
```
