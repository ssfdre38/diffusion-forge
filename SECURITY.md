# Security Policy — Diffusion Forge (`diffusion-forge`)

**Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.**

## Security Architecture & Trust Boundaries

Diffusion Forge is designed as a **local-first, zero-telemetry, zero-NuGet `.NET 10`** studio for building brand-new image models from scratch:

1. **Zero Hidden Network Calls / Zero Telemetry:**
   - Diffusion Forge never phones home or transmits user training images, captions, or trained weights unless the user explicitly configures a Vision LLM endpoint (`haven-server` / Ollama / OpenAI), Hybrid mode open VAE/T5 repository, or Cloud TPU/GCS staging bucket.
   - In default **100% Clean-Room Mode**, zero pretrained weights or Hugging Face Hub downloads are required.
2. **Isolated Project Virtual Environments:**
   - The built-in `setup-venv` helper creates a private `.venv` strictly inside the user's model project directory and never modifies the user's global Python environment.
3. **Dataset Immutability & Atomic Persistence:**
   - Dataset curation (`DatasetFoundry`) reads raw image folders read-only and writes POSIX `ustar` `.tar` shards atomically via temporary `.tmp` files before renaming.
   - SafeTensors inspection, `HavenBundle` streaming packaging, and constant-RAM 2-pass `GGUF v3` exports bound header sizes (`<= 256 MB`), validate lengths, and commit outputs atomically via temporary files.
4. **Live Subprocess Supervision:**
   - Local training and generation commands run via `ProcessStartInfo.ArgumentList` (preventing shell metacharacter injection) and terminate process trees cleanly on user cancellation.

## Supported Versions

Security fixes are applied to the latest commit on the `main` branch and tagged releases (`v0.1.0+`).

## Reporting a Vulnerability

Please **do not** disclose unpatched security vulnerabilities in public GitHub issues.

Report security issues privately to:

- **Security Contact:** Daniel Elliott (Barrer Software)
- **Email:** `ssfdre38@gmail.com` (Subject: `[SECURITY] Diffusion Forge Vulnerability Report`)
- **Repository:** https://github.com/ssfdre38/diffusion-forge

Include reproduction steps, affected component/commit hash, and any suggested mitigation. We aim to acknowledge reports within 72 hours.
