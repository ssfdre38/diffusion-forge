# Diffusion Forge

**Zero-Bloat Diffusion Image Checkpoint Builder, Block Merger, LoRA Baker & GGUF Workbench (.NET 10)**

Sibling tool to [model-studio-ide](https://github.com/ash-forge/model-studio-ide) (LLMs) and [lora-forge](https://github.com/ash-forge/lora-forge) (LoRA datasets & adapters), dedicated to engineering full diffusion checkpoints for `haven-diffusion` / `sd.cpp` / Diffusers.

## Core Capabilities

- **Zero-Copy Checkpoint Inspector**: Inspects SafeTensors and GGUF v2/v3 headers without loading multi-GB payloads, classifies `Backbone`, `Vae`, `TextEncoder`, `Conditioner`, and dead `Ema` weights across `SD 1.5`, `SD 2.1`, `SDXL`, `PonyXL`, `SD3`, `FLUX.1`, `Wan`, and `LTX-2`.
- **Streaming Checkpoint Surgeon (`forge`)**: Strips bloated `model_ema.*` weights, casts `F32`/`F16`/`BF16` with automatic FP32 VAE/Norm precision guards, and injects swapped VAE / CLIP-L SafeTensors cleanly.
- **Block-Weighted Merger & LoRA Baker (`merge`, `bake-lora`)**: Blends Model A + Model B with Linear or SLERP interpolation across UNet/DiT block groups (`Input`, `Middle`, `Output`, `TextEncoder`, `Vae`) and bakes multiple Kohya/LoRA-Forge/PEFT LoRAs (`W' = W + strength * (alpha / r) * (Up @ Down)`) permanently into base weights.
- **Native GGUF v3 Exporter (`export-gguf`)**: Quantizes 2D+ matrices cleanly to GGML `Q8_0` (`BF16`/`F16`/`F32` also supported) with 1D/VAE float preservation and 32-byte alignment compatible with `haven-diffusion`.
- **Full Checkpoint & DreamBooth Trainer Emitter (`emit`)**: Generates CUDA `diffusers`/`accelerate` and multi-chip Cloud TPU (`torch_xla`) full-checkpoint training scripts.

## Quick Start

```bash
dotnet run                                  # Launch WPF Workbench (Windows)
dotnet run -- test                          # Run unit test suite
dotnet run -- inspect model.safetensors     # Audit architecture & components
dotnet run -- forge in.safetensors out.safetensors --precision bf16
dotnet run -- bake-lora base.safetensors lora.safetensors baked.safetensors --strength 0.85
dotnet run -- export-gguf baked.safetensors model-q8_0.gguf --quant q8_0
```
