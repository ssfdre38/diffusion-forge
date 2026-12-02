# Diffusion Forge (`diffusion-forge`) Commercial License

**Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.**

Diffusion Forge (`diffusion-forge`, including `DiffusionForge.Core`, `DiffusionForge.App`, and `DiffusionForge.Launcher`) is **multi-licensed** under:

1. **GNU Affero General Public License v3.0 (AGPLv3)** — see [LICENSE](LICENSE),
2. **The Diffusion Forge Commercial License** — described below (for internal enterprise, closed-source embedding, and proprietary SaaS), and
3. **The Diffusion Forge Resell, Marketplace & OEM Commercial License** — see [RESELL_COMMERCIAL_LICENSE.md](RESELL_COMMERCIAL_LICENSE.md) (for commercial redistribution, AI agent skill marketplaces, white-label platforms, and OEM appliances).

You may choose the open-source AGPLv3 license or obtain the applicable commercial license depending on how you use, modify, embed, host, or distribute Diffusion Forge.

---

## Quick Decision Guide: Do You Need a Commercial License?

| Use Case | GNU AGPLv3 (Free) | Commercial License |
| :--- | :---: | :---: |
| Personal from-scratch image model creation, dataset curation/sharding, local captioning, research, education, or private experimentation | Permitted | Not required |
| Open-source projects & public services that release their complete corresponding source code under AGPLv3 (including network-interaction disclosures per AGPLv3 Section 13) | Permitted | Not required |
| **Proprietary SaaS / Hosted Model Training, Sharding & Generation APIs** (exposing `diffusion-forge` over HTTP, MCP, agent skills, or cloud endpoints without publishing your full service source code under AGPLv3) | Not permitted | **Required** |
| **Closed-Source Product Embedding** (linking `DiffusionForge.Core` or bundling `diffusion-forge` / `DiffusionForge` inside proprietary desktop, cloud, or creative studio applications) | Not permitted | **Required** |
| **Commercial Reselling, AI Agent Skill Marketplaces, White-Label SaaS & OEM Bundles** | Not permitted | **Resell License Required** ([RESELL_COMMERCIAL_LICENSE.md](RESELL_COMMERCIAL_LICENSE.md)) |
| **Enterprise Support, SLA, Custom DiT/VAE Architectures & Legal Indemnification** | Not included | **Included** |

---

## Commercial License Benefits

Organizations purchasing a Diffusion Forge Commercial License receive:

- **Full Proprietary Rights:** Embed or deploy `diffusion-forge` and `DiffusionForge.App` (including the zero-NuGet `.NET 10` core engine, binary image header/truncation auditor, parallel SHA-256 deduplicator, POSIX `ustar` WebDataset `.tar` sharder, local `haven-server`/Ollama/OpenAI Vision shard captioner, clean-room KL-VAE + dataset Tokenizer/Text Transformer + Rectified Flow `HavenDiT` foundry, live supervised training & generation runtime, streaming `HavenBundle` SafeTensors packager, and constant-RAM 2-pass native `GGUF v3` Q8_0 exporter) inside closed-source applications and private cloud services with **zero AGPLv3 copyleft or source-disclosure obligations**.
- **Hosted Cloud & Multi-Chip TPU Fleet Rights:** Run automated dataset sharding, latent pre-caching, progressive resolution pretraining, and inference pipelines across commercial GPU clusters and multi-chip Cloud TPU fleets.
- **Commercial Warranty, Priority Support & Custom Engineering:** Direct access to architecture guidance, custom Rectified Flow DiT / VAE designs, inference/quantization targets, performance tuning, and priority patches.
- **Clean IP Provenance:** Zero-NuGet `.NET 10` codebase authored cleanly in-house (see [NOTICE](NOTICE)).

---

## Licensing Tiers

- **Startup / Indie Commercial:** For teams embedding `diffusion-forge` or `DiffusionForge.Core` inside proprietary desktop software, internal studio pipelines, or self-hosted commercial products.
- **Cloud & Hosted Foundry API:** Per-cluster or per-deployment licensing for SaaS platforms, AI agent backends, and cloud training providers invoking `diffusion-forge` over network APIs or MCP.
- **Enterprise, OEM & Marketplace Resell:** Unlimited internal deployment, custom SLA, and authorized commercial redistribution/marketplace terms (governed jointly with [RESELL_COMMERCIAL_LICENSE.md](RESELL_COMMERCIAL_LICENSE.md)).

---

## How to Obtain a Commercial License

To request commercial pricing, evaluation terms, or an enterprise licensing agreement, contact:

- **Copyright Holder:** Daniel Elliott (Barrer Software)
- **Email:** `ssfdre38@gmail.com` (Subject: `Diffusion Forge Commercial License Inquiry`)
- **Repository:** https://github.com/ssfdre38/diffusion-forge

Please include a brief description of your deployment model (embedded desktop, internal studio pipeline, or hosted API/agent backend), expected user or compute scale, and whether you require enterprise support or custom architecture targets.

---

## User-Trained Models, Weights, Datasets & Generated Images (Always 100% Yours)

**Diffusion Forge does not claim any ownership or copyleft rights over your creative outputs or trained model weights.** Datasets and `.tar` shards you curate, captions (`.txt` / `dataset_manifest.json`) you generate, brand-new image models (`CleanRoomVAE`, `CleanRoomTokenizer`, `CleanRoomTextEncoder`, `HavenDiT`, `HavenBundle` `.safetensors`, and `.gguf` weights) you train, and images you generate by running Diffusion Forge belong **100% to you** under whatever license you choose — even when using Diffusion Forge under GNU AGPLv3.

The multi-licensing requirements in this document apply strictly to the **Diffusion Forge software itself** (`DiffusionForge.Core`, `DiffusionForge.App`, `DiffusionForge.Launcher`, source code, compiled binaries, emitted training/inference scripts and templates, and derivative services/wrappers).

---

## Scope, Anti-Circumvention & Effective Date

Effective with the AGPLv3 dual-license adoption of `diffusion-forge`, all current and future source code, binaries, dataset sharders, clean-room VAE/Text/DiT trainers, SafeTensors packagers, GGUF exporters, and releases in this repository are governed by this multi-licensing model (GNU AGPLv3, Diffusion Forge Commercial License, or Diffusion Forge Resell Commercial License).

- **Network & Subprocess Wrapper Boundary:** Wrapping or invoking `diffusion-forge` binaries, DLLs, or emitted scripts behind a proprietary web UI, REST/gRPC API, MCP server, or cloud agent backend to provide network services to users without making the complete Corresponding Source of the integrated service available under GNU AGPLv3 Section 13 requires a Commercial or Resell Commercial License.
- **No Implied Trademark or Commercial Rights:** Except as expressly granted under GNU AGPLv3 (including Section 7 legal-notice preservation) or a countersigned written Commercial License, no rights are granted to Barrer Software trademarks (`Diffusion Forge`, `Barrer Software`, `Haven Diffusion`) or proprietary redistribution.
- **Prior Snapshots:** Nothing in this document retroactively revokes permissions already granted for exact snapshots published under prior commits before the license adoption.

*(Optional external runtime tools invoked by user workflows remain subject to their respective licenses as documented in [NOTICE](NOTICE).)*
