# Diffusion Forge (`diffusion-forge`) Resell, Marketplace & OEM Commercial License

**Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.**

This document governs **commercial redistribution, repackaging, marketplace monetization, white-labeling, and OEM bundling** of Diffusion Forge (`diffusion-forge`, `DiffusionForge.Core`, `DiffusionForge.App`, `DiffusionForge.Launcher`, and all included sharders, captioners, clean-room model emitters, packagers, and exporters).

A standard internal-use Commercial License ([COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md)) covers proprietary **internal** or single-organization product use. **Any third party intending to resell, repackage, monetize on a marketplace, white-label, or commercially distribute Diffusion Forge to external buyers or tenants MUST obtain an explicit written Resell Commercial License from Barrer Software** unless their distribution strictly satisfies every requirement of **GNU AGPLv3** ([LICENSE](LICENSE)).

---

## When a Resell Commercial License Is Required

You **must** execute a Diffusion Forge Resell Commercial License before engaging in any of the following activities without full AGPLv3 compliance:

1. **AI Agent Skill Marketplaces & Metered Tool Stores:**
   - Repackaging, wrapping, or listing `diffusion-forge` (whether as a CLI wrapper, MCP server, Docker image, or `SKILL.md` / agent-tool package) for sale, subscription, or pay-per-call / metered credit billing on any third-party marketplace or agent platform (including Claude Code, Codex, Cursor, or similar agent-skill directories).
   - Proxying or metering access to `diffusion-forge` functionality behind commercial platform API keys or per-invocation billing without releasing the entire integrated platform/service under AGPLv3 Section 13.

2. **White-Label SaaS & Managed Model-Training Portals:**
   - Operating a multi-tenant commercial web app, API, or managed workflow that exposes `diffusion-forge` dataset sharding, Vision captioning, Clean-Room VAE/Text/DiT training, prompt-to-image generation, SafeTensors bundling, or GGUF export to paying external customers without full AGPLv3 source disclosure.

3. **Commercial Software Suites, Consulting Toolkits & Hardware/Cloud Appliances:**
   - Distributing `diffusion-forge` or `DiffusionForge.Core` inside commercial creative software suites, paid developer packs, paid cloud VM/container marketplace images (AWS/GCP/Azure/RunPod/Modal), or pre-loaded workstation appliances.

---

## Strict Restrictions (Even Under Open Distribution)

Unless authorized in a signed Resell Commercial License Agreement:

- **No Proprietary Repackaging:** You may **not** take `diffusion-forge` source code, compiled binaries, or emitted scripts/templates and re-license or sell them as proprietary, closed-source, or source-restricted packages.
- **No Unlicensed Marketplace Paywalls or Proxy Metering:** Listing, selling, or metering wrappers around `diffusion-forge` (whether linked directly, invoked via CLI subprocess, containerized, or exposed via MCP / agent skills) on closed skill marketplaces or paywalled APIs without full AGPLv3 compliance (including full Corresponding Source availability for the complete combined skill, wrapper, and hosted execution harness under AGPLv3 Section 13) is prohibited.
- **No Copyright, SPDX, or Attribution Removal (AGPLv3 Section 7 Preservation):** All `Copyright (C) 2026 Daniel Elliott / Barrer Software` and `SPDX-License-Identifier` source/script headers, binary assembly metadata, `LICENSE`, `COMMERCIAL_LICENSE.md`, `RESELL_COMMERCIAL_LICENSE.md`, and `NOTICE` disclosures must remain intact in every source and binary distribution.
- **No Implied Endorsement or Trademark Hijacking:** You may not use the names `Diffusion Forge`, `Barrer Software`, or `Haven Diffusion` in product titles, domain names, or marketplace listings in a manner that implies official authorship or endorsement by Daniel Elliott without prior written consent.
- **User Output Clarity:** End users who run Diffusion Forge to curate datasets, train their own brand-new image models from scratch, or generate images own their resulting datasets, captions, trained `.safetensors`/`.gguf` weights, and generated artwork 100%; this resell license governs redistribution and commercial monetization of the Diffusion Forge software, wrappers, and services themselves.

---

## Resell & OEM Licensing Options

Authorized partners with an executed Resell Commercial License may select from:

- **Marketplace & Agent-Skill Partner License:** Authorizes commercial packaging and distribution of `diffusion-forge` skills, MCP bridges, or cloud-hosted workflow tools on approved developer/agent marketplaces under agreed revenue-share or flat annual terms.
- **White-Label & Multi-Tenant SaaS License:** Authorizes closed-source, multi-tenant commercial hosting and custom UI/API branding powered by `DiffusionForge.Core`.
- **OEM & Appliance Redistribution License:** Authorizes bundling and pre-installation of `diffusion-forge` across commercial GPU/TPU cloud images, studio workstations, and enterprise software distributions.

---

## How to Request a Resell Commercial License

To apply for commercial resale, marketplace listing, white-label hosting, or OEM redistribution rights, contact:

- **Licensor:** Daniel Elliott (Barrer Software)
- **Email:** `ssfdre38@gmail.com` (Subject: `Diffusion Forge Resell Commercial License Inquiry`)
- **Repository:** https://github.com/ssfdre38/diffusion-forge

Include your legal entity name, marketplace/platform or product URL, exact packaging/distribution mechanism (paid agent skill, metered API/MCP proxy, SaaS portal, or OEM bundle), proposed pricing model, and projected customer/invocation volume. **No resale or proprietary redistribution rights are granted until a written agreement is countersigned by Daniel Elliott.**
