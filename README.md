# Diffusion Forge

[![License](https://img.shields.io/badge/License-AGPLv3%20%7C%20Commercial%20%7C%20Resell-purple.svg)](#license)

**Zero-Dependency From-Scratch Image Model Studio (.NET 10)**

Build a **brand-new image generation model completely from scratch using your own training images** — without downloading someone else's pretrained checkpoint or gluing five separate tools together.

Sibling pillar alongside `model-studio-ide` (LLMs) and `lora-forge` (LoRA adapters), dedicated 100% to **from-scratch image model creation**.

## The 5-Step From-Scratch Workflow

1. **New Model & Setup (`init`, `blueprint`, `doctor`, `setup-venv`)**:
   - **100% Clean-Room Mode (Default — Zero Pretrained Weights Anywhere!)**: Trains your own **Clean-Room KL-VAE** (`model_vae.py`), **Dataset Tokenizer + Text Transformer** (`model_text.py`), and **Rectified Flow Latent DiT** (`model_dit.py`: 2D Axial RoPE, QK-RMSNorm, SwiGLU, Cross-Attention, adaLN-Zero) strictly from your training images using only `torch`, `torchvision`, `safetensors`, and `pillow`.
   - **Hybrid Open-Latent Mode**: Trains a brand-new Rectified Flow DiT generator from scratch while optionally pairing a frozen open 16-ch FLUX / 4-ch SDXL VAE + T5/CLIP encoder for faster 512px/1024px convergence on GPU or Cloud TPU `v6e`.
   - Size presets from **Micro (~27M DiT / 42.6M owned, 128px→256px single-GPU starter)** up to **XL (~1.6B DiT, 256px→512px→1024px)**.
   - Built-in **Environment Doctor** + one-click isolated project `.venv` setup.

2. **Training Images (`caption`, `curate`)**:
   - Parallel binary image header + EOF truncation auditor (`PNG` `IHDR`/`IEND`/`acTL`, `JPEG` `SOF`/EXIF/`FFD9`, `WebP`, `BMP`), SHA-256 deduplication, 64px aspect-ratio bucketing, and streaming **POSIX `ustar` `.tar` WebDataset sharding**.
   - **Instant zero-server filename/folder captioning** (`--fallback-from-filenames`) OR local Vision LLM auto-captioning via `haven-server` (Gemma 4 / Ava 4.5 SigLIP), Ollama, or OpenAI Vision.

3. **Train From Scratch (`train`)**:
   - Launches and supervises **Phase 1 (Clean-Room KL-VAE)** and **Phase 2 (Rectified Flow `HavenDiT` + `CleanRoomTextEncoder`)** directly from inside the WPF Studio or CLI.
   - Live step/loss/speed/LR KPIs, native WPF **Live Loss Curve**, and **Live Decoded Sample Preview PNGs** showing your brand-new model learning to draw images from noise in real time.

4. **Generate & Test (`generate`)**:
   - Prompt your newly trained model directly inside the app or CLI via built-in Rectified Flow Euler CFG sampling (`generate.py`) and inspect rendered PNGs immediately.

5. **Package & Export (`package`, `inspect`, `export-gguf`)**:
   - Streams your trained `HavenDiT` EMA + `CleanRoomVAE` + `CleanRoomTextEncoder` + `tokenizer.json` into a single portable **`HavenBundle` `.safetensors`** file (zero-copy inspectable) and optionally exports constant-RAM 2-pass **Native GGUF v3 (`Q8_0`/`BF16`/`F16`/`F32`)** with float precision guards.

## Quick Start

```bash
dotnet run                                                          # Launch 5-tab WPF Studio (Windows)
dotnet run -- test                                                  # Run unit test suite (11 tests)

# 1. Initialize a 100% Clean-Room Micro image model project
dotnet run -- init ./my_model --name my_model --mode clean-room --preset micro

# 2. Check local Python / PyTorch / GPU readiness (or bootstrap isolated .venv)
dotnet run -- doctor --project ./my_model
dotnet run -- setup-venv ./my_model

# 3. Caption & pack your training images into WebDataset .tar shards
dotnet run -- caption ./raw_images --fallback-from-filenames
dotnet run -- curate ./raw_images ./my_model/shards --res 128 --min-side 128

# 4. Train your brand-new VAE + Text Encoder + Rectified Flow DiT from scratch!
dotnet run -- train ./my_model --phase all

# 5. Generate new images from your brand-new model & package it cleanly
dotnet run -- generate ./my_model --prompt "your prompt here" --out ./my_model/out/sample.png
dotnet run -- package ./my_model ./my_model/out/my_model_bundle.safetensors --gguf ./my_model/out/my_model-q8_0.gguf
```

## License

**Copyright (C) 2026 Daniel Elliott / Barrer Software.**

`diffusion-forge` is **multi-licensed**:

- **Open Source — GNU Affero General Public License v3.0 (AGPLv3):** Free to use, modify, and distribute for personal, academic, research, and AGPLv3-compliant open-source projects (including full Section 13 network-interaction source disclosure). See [LICENSE](LICENSE).
- **Commercial License:** Required for closed-source embedding (`DiffusionForge.Core` / `DiffusionForge.App`), proprietary SaaS/hosted endpoints, or enterprise deployment without AGPLv3 source disclosure. See [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md).
- **Resell, Marketplace & OEM Commercial License:** Required for commercial redistribution, paid/metered AI agent skill marketplace listings, white-label SaaS portals, or commercial OEM bundles. See [RESELL_COMMERCIAL_LICENSE.md](RESELL_COMMERCIAL_LICENSE.md).

**Your trained models, datasets, captions, and generated images remain 100% yours** under any license you choose. Runtime tool notices are listed in [NOTICE](NOTICE). Contribution and CLA terms are in [CONTRIBUTING.md](CONTRIBUTING.md). Security architecture & reporting details are in [SECURITY.md](SECURITY.md).
