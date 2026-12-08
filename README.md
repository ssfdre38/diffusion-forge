# Diffusion Forge

[![License](https://img.shields.io/badge/License-AGPLv3%20%7C%20Commercial%20%7C%20Resell-purple.svg)](#license)

**Native-First, Zero-NuGet From-Scratch Image Model Studio (.NET 10)**

Build a **brand-new image generation model completely from scratch using your own training images** — without downloading someone else's pretrained checkpoint or drowning in Python glue scripts.

Sibling pillar alongside `model-studio-ide` (LLMs) and [`lora-forge`](https://github.com/ssfdre38/lora-forge) (LoRA adapters), dedicated 100% to **from-scratch image model creation**.

## 100% Zero-Python Native `.NET 10` Architecture

Every single step of the **Clean-Room From-Scratch** workflow now runs **100% natively in zero-NuGet `.NET 10` C#** with **zero Python installation required** (while retaining an optional single-file `train_kernel.py` strictly for NVIDIA CUDA GPUs, Google Cloud TPU v5e/v6e, or Hybrid Open-Latent mode):

| Stage | Engine | Python Needed? |
|---|---|---|
| Blueprint, VRAM/GFLOPs Math & Project Init | **Native `.NET 10` C#** | **No** |
| Image Header/EOF Audit, SHA-256 Dedupe & POSIX `.tar` Sharding | **Native `.NET 10` C#** | **No** |
| Zero-Hang Async NAS / UNC Drive Browser (`HKCU\Network`) | **Native `.NET 10` C#** (`NasFolderPickerWindow`) | **No** |
| Filename/Folder & Vision LLM Auto-Captioning (Ollama / Haven / OpenAI) | **Native `.NET 10` C#** (`VisionShardCaptioner`) | **No** |
| Fast Local WD14 v3 ONNX Image Tagger (`swinv2`/`vit`/`convnext`/`eva02`) | **Native `.NET 10` C# P/Invoke (`OrtApi v17`)** (`NativeOnnxWd14`) | **No** (auto-downloads ~12 MB ORT lib) |
| Clean-Room Dataset Tokenizer Training (`tokenizer.json`) | **Native `.NET 10` C#** (`CleanRoomTokenizer`) | **No** |
| Clean-Room From-Scratch Training (KL-VAE + Text Transformer + HavenDiT) | **Native `.NET 10` AVX2/FMA SIMD Autograd** (`NativeScratchTrainer`) | **No** (optional `train_kernel.py` for CUDA/TPU) |
| Clean-Room Prompt-to-Image Generation + PNG Encoding | **Native `.NET 10` SIMD C#** (`NativeImageGenerator` + `NativePngWriter`) | **No** |
| `HavenBundle` SafeTensors Packaging, Audit & GGUF v3 Q8_0 Export | **Native `.NET 10` C#** | **No** |
| OpenAI-Compatible HTTP/REST API Server (`serve`, hot-RAM weights) | **Native `.NET 10` C#** (`DiffusionForgeApiServer`) | **No** |

## The 5-Step From-Scratch Workflow

1. **New Model & Setup (`init`, `blueprint`, `doctor`, `setup-venv`)**:
   - **100% Clean-Room Mode (Default — Zero Pretrained Weights & Zero Python Required!)**: Trains your own **Clean-Room KL-VAE**, **Text Transformer**, and **Rectified Flow Latent DiT** (2D Axial RoPE, QK-RMSNorm, SwiGLU, Cross-Attention, adaLN-Zero) natively in **`.NET 10` AVX2/FMA SIMD C#** (`--engine auto` or `--engine native`) — or seamlessly switches to the single minimal `train_kernel.py` (`--engine pytorch`) when an NVIDIA CUDA GPU or Google Cloud TPU is available. Checkpoints (`.safetensors`), `metrics.jsonl`, and `tokenizer.json` are **100% interchangeable** between Native C# and PyTorch!
   - **Hybrid Open-Latent Mode**: Trains a brand-new Rectified Flow DiT generator from scratch while optionally pairing a frozen open 16-ch FLUX / 4-ch SDXL VAE + T5/CLIP encoder for faster 512px/1024px convergence on GPU or Cloud TPU `v6e`.
   - Size presets from **Micro (~27M DiT / 42.6M owned, 128px→256px single-GPU starter)** up to **XL (~1.6B DiT, 256px→512px→1024px)**.
   - Built-in **Environment Doctor** + one-click isolated project `.venv` setup.

2. **Training Images (`caption`, `curate`, `tokenize`)**:
   - **Zero-Hang NAS & Network Storage Support**: Async zero-COM dark NAS browser (`NAS...`), automatic `HKCU\Network` mapped-drive to UNC translation even in elevated sessions, and safe scanning that skips `#recycle`, `#snapshot`, `@eaDir`, and `$RECYCLE.BIN`.
   - Parallel binary image header + EOF truncation auditor (`PNG` `IHDR`/`IEND`/`acTL`, `JPEG` `SOF`/EXIF/`FFD9`, `WebP`, `BMP`), SHA-256 deduplication, 64px aspect-ratio bucketing, and streaming **POSIX `ustar` `.tar` WebDataset sharding**.
   - **Three Captioning Backends**:
     - **Local WD14 v3 ONNX Tagger (`--backend wd14`)**: SmilingWolf `swinv2`, `vit`, `convnext`, and `eva02` models executed via **direct zero-Python C# P/Invoke to Microsoft's `OrtApi v17` C API** (~400 MB RAM, zero refusals, resumable, auto-reuses cached models/DLLs or fetches them directly over HTTPS).
     - **Local Vision LLMs**: Built-in backend selector + auto-detect for **Ollama** (native `/api/chat` with `num_ctx=4096` OOM protection), **Haven / `llama-server`** (Gemma 4 / Ava 4.5 SigLIP), **LM Studio**, or any OpenAI-compatible Vision endpoint.
     - **Instant Zero-Server Filename/Folder Captions (`--fallback-from-filenames`)**.
   - **Native C# Clean-Room Tokenizer (`tokenize`)** trains `out/tokenizer.json` directly from `.tar` shards or raw `.txt` captions with zero Python.

3. **Train From Scratch (`train`)**:
   - **Choose Your Engine (`--engine auto|native|pytorch`)**: `Auto` runs **100% Zero-Python Native C# AVX2/FMA SIMD** on CPU (or when Python isn't installed) and automatically selects **PyTorch CUDA/TPU** when an NVIDIA GPU or Cloud TPU is present. Checkpoints are 100% cross-compatible — you can start in C#, resume in PyTorch CUDA, or vice versa.
   - **Unlimited Dataset Size**: Both `NativeScratchTrainer` and `train_kernel.py` index `.tar` headers in O(1) seek time (~5 MB RAM) for true global cross-shard I.I.D. shuffling across unlimited datasets, with built-in 2-scale structural + BT.601 chroma losses, procedural calibration priors (Macbeth ColorChecker, 360° HSV color wheel, 3D spheres, sharp geometry, spatial grounding), Smart Augmentations, rolling checkpoint retention, graceful stop, and auto-resume.
   - Live step/loss/speed/LR KPIs, native WPF **Live Loss Curve**, **12-Sector HSV Color Wheel + 24-Bin RGB Spectrum Scope**, and **Live Decoded Sample Preview PNGs**.

4. **Generate & Test (`generate`)**:
   - Runs **100% natively in `.NET 10` SIMD C# (`NativeImageGenerator` + `NativePngWriter`) with ZERO Python required** for Clean-Room projects AND standalone portable **`HavenBundle` `.safetensors`** files!
   - Executes `CleanRoomTokenizer` → `CleanRoomTextEncoder` → `HavenDiT` Rectified Flow Euler CFG → `CleanRoomVAE` Decoder → pure-BCL 24-bit RGB PNG directly inside the WPF Studio or CLI.

5. **Package & Export (`package`, `inspect`, `export-gguf`)**:
   - Streams your trained `HavenDiT` EMA + `CleanRoomVAE` + `CleanRoomTextEncoder` + `tokenizer.json` into a single portable **`HavenBundle` `.safetensors`** file (zero-copy inspectable, directly runnable by the Native C# generator!) and optionally exports constant-RAM 2-pass **Native GGUF v3 (`Q8_0`/`BF16`/`F16`/`F32`)** with float precision guards.

## Quick Start

```bash
dotnet run                                                          # Launch 5-tab WPF Studio (Windows)
dotnet run -- test                                                  # Run unit test suite (18 tests, incl. finite-diff grads & zero-Python E2E)

# 1. Initialize a 100% Clean-Room Micro image model project (emits ONLY 1 thin train_kernel.py)
dotnet run -- init ./my_model --name my_model --mode clean-room --preset micro

# 2. Check local Python / PyTorch / GPU readiness (or bootstrap isolated .venv for training)
dotnet run -- doctor --project ./my_model
dotnet run -- setup-venv ./my_model

# 3. Caption (WD14 ONNX, Ollama/Haven VLM, or filenames), shard & build vocabulary
dotnet run -- caption ./raw_images --backend wd14 --model swinv2    # Fast local CPU/GPU literal tagging (~0.5-1s/img)
dotnet run -- caption ./raw_images --endpoint http://127.0.0.1:11434 --model qwen2.5vl:7b
dotnet run -- caption ./raw_images --fallback-from-filenames        # Instant zero-server labels
dotnet run -- curate ./raw_images ./my_model/shards --res 256 --min-side 128
dotnet run -- tokenize ./my_model/shards ./my_model/out/tokenizer.json

# 4. Train your brand-new VAE + Text Encoder + Rectified Flow DiT (Zero-Python C# SIMD on CPU, or PyTorch on CUDA/TPU)
dotnet run -- train ./my_model --phase all --engine auto

# 5. Generate PNGs 100% natively in C# (Zero Python!) & package into portable SafeTensors/GGUF
dotnet run -- generate ./my_model --prompt "your prompt here" --out ./my_model/out/sample.png
dotnet run -- package ./my_model ./my_model/out/my_model_bundle.safetensors --gguf ./my_model/out/my_model-q8_0.gguf
dotnet run -- generate ./my_model/out/my_model_bundle.safetensors --prompt "portable single-file generation" --out ./sample2.png

# 6. Serve your trained model over an OpenAI-compatible Native HTTP API (Zero Python!)
dotnet run -- serve ./my_model/out/my_model_bundle.safetensors --port 18810 --api-key "my-secret-key"

# 7. Publish standalone Release binaries (Windows Studio + CLI, or Linux CLI)
.\publish.ps1                                                       # -> dist/win-x64/
.\publish.ps1 -Runtime linux-x64                                    # -> dist/linux-x64/
```

## Built-In Native HTTP API (`serve`)

Launch from the CLI (`diffusion-forge serve ...`) or click **Start API Server** right inside the WPF Studio (Tab 4 or Titlebar pill). Models stay hot-loaded in RAM across requests with zero Python dependencies:

- `GET /health` — liveness, active hot model, job counts, license header
- `GET /v1/models` — OpenAI-compatible model catalog
- `POST /v1/images/generations` — OpenAI-compatible prompt-to-image endpoint (`prompt`, `negative_prompt`, `model`, `n`, `size`, `steps`, `cfg_scale`, `seed`, `response_format: "b64_json" | "png" | "url"`)
- `GET /v1/forge/blueprint`, `GET /v1/forge/doctor`, `POST /v1/forge/init`, `POST /v1/forge/caption`, `POST /v1/forge/curate`, `POST /v1/forge/tokenize`, `POST /v1/forge/train`, `POST /v1/forge/package`, `GET/DELETE /v1/forge/jobs/{id}` (disable with `--inference-only`)

```bash
curl -X POST http://127.0.0.1:18810/v1/images/generations \
  -H "Authorization: Bearer my-secret-key" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"cobalt mountain sunrise","size":"128x128","steps":20,"cfg_scale":5.0,"response_format":"png"}' \
  --output generated.png
```

## License

**Copyright (C) 2026 Daniel Elliott / Barrer Software.**

`diffusion-forge` is **multi-licensed**:

- **Open Source — GNU Affero General Public License v3.0 (AGPLv3):** Free to use, modify, and distribute for personal, academic, research, and AGPLv3-compliant open-source projects (including full Section 13 network-interaction source disclosure). See [LICENSE](LICENSE).
- **Commercial License:** Required for closed-source embedding (`DiffusionForge.Core` / `DiffusionForge.App`), proprietary SaaS/hosted endpoints, or enterprise deployment without AGPLv3 source disclosure. See [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md).
- **Resell, Marketplace & OEM Commercial License:** Required for commercial redistribution, paid/metered AI agent skill marketplace listings, white-label SaaS portals, or commercial OEM bundles. See [RESELL_COMMERCIAL_LICENSE.md](RESELL_COMMERCIAL_LICENSE.md).

**Your trained models, datasets, captions, and generated images remain 100% yours** under any license you choose. Runtime tool notices are listed in [NOTICE](NOTICE). Contribution and CLA terms are in [CONTRIBUTING.md](CONTRIBUTING.md). Security architecture & reporting details are in [SECURITY.md](SECURITY.md).
