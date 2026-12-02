using System.Globalization;
using System.Text.Json;

namespace DiffusionForge.Core;

/// <summary>Emitted clean-room from-scratch Rectified Flow DiT foundry pipeline bundle.</summary>
public sealed record EmittedScratchBundle
{
    public required string OutputDirectory { get; init; }
    public required ScratchDitProfile Profile { get; init; }
    public required DitArchitectureEstimate Estimate { get; init; }
    public IReadOnlyDictionary<string, string> Files { get; init; } = new Dictionary<string, string>();
}

/// <summary>
/// Emits a complete, self-contained From-Scratch Rectified Flow Latent DiT pretraining pipeline:
///   1. dit_config.json       — Architecture blueprint, progressive 256->512->1024 stages & budget metrics
///   2. model_dit.py          — Clean-room HavenDiT (2D Axial RoPE, QK-RMSNorm, SwiGLU, Cross-Attn, adaLN-Zero, Euler CFG sampler)
///   3. precache_latents.py   — Streams WebDataset POSIX .tar shards through frozen VAE + Text Encoder into BF16 .pt latent shards
///   4. train_dit_scratch.py  — Unified CUDA (BF16) + Cloud TPU v5e/v6e (torch_xla) Rectified Flow trainer with EMA & stage handoff
///   5. run_foundry.sh / provision_tpu.sh + run_tpu_foundry.sh — End-to-end 3-stage launch scripts
///   6. README_FOUNDRY.md     — Step-by-step foundry runbook
/// </summary>
public static class ScratchDitEmitter
{
    /// <summary>Generates the complete from-scratch DiT foundry bundle and optionally writes all files to disk.</summary>
    public static EmittedScratchBundle Emit(ScratchDitProfile profile, string? outputDir = null)
    {
        ArgumentNullException.ThrowIfNull(profile);
        var estimate = DitBlueprint.Estimate(profile);
        string targetDir = string.IsNullOrWhiteSpace(outputDir)
            ? Path.GetFullPath(profile.OutputDir)
            : Path.GetFullPath(outputDir);

        var files = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["dit_config.json"] = BuildConfigJson(profile, estimate),
            ["model_dit.py"] = BuildModelDitPy(profile),
            ["precache_latents.py"] = BuildPrecacheLatentsPy(profile),
            ["train_dit_scratch.py"] = BuildTrainDitScratchPy(profile),
        };

        if (profile.Backend == ComputeTarget.CloudTpuXla)
        {
            files["provision_tpu.sh"] = BuildProvisionTpuSh(profile);
            files["run_tpu_foundry.sh"] = BuildRunTpuFoundrySh(profile);
        }
        else
        {
            files["run_foundry.sh"] = BuildRunCudaFoundrySh(profile);
        }

        files["README_FOUNDRY.md"] = BuildReadmeFoundryMd(profile, estimate);

        if (!string.IsNullOrWhiteSpace(outputDir))
        {
            Directory.CreateDirectory(targetDir);
            foreach (var (name, content) in files)
            {
                File.WriteAllText(Path.Combine(targetDir, name), content);
            }
        }

        return new EmittedScratchBundle
        {
            OutputDirectory = targetDir,
            Profile = profile,
            Estimate = estimate,
            Files = files
        };
    }

    private static string BuildConfigJson(ScratchDitProfile p, DitArchitectureEstimate est)
    {
        var payload = new
        {
            model_name = p.ModelName,
            preset = p.Preset.ToString(),
            backend = p.Backend.ToString(),
            architecture = "haven_dit_rf",
            prediction_type = "flow_matching",
            vae_kind = p.VaeKind.ToString(),
            vae_repo = p.DefaultVaeRepoId,
            vae_subfolder = p.VaeKind == FoundryVaeKind.Flux16Ch ? "vae" : "",
            text_encoder_kind = p.TextEncoderKind.ToString(),
            text_encoder_repo = p.DefaultTextEncoderRepoId,
            latent_channels = p.LatentChannels,
            patch_size = p.PatchSize,
            hidden_dim = p.HiddenDim,
            depth = p.Depth,
            num_heads = p.NumHeads,
            head_dim = p.HeadDim,
            swiglu_hidden_dim = p.SwiGluHiddenDim,
            text_dim = p.TextConditionDim,
            max_text_tokens = p.MaxTextTokens,
            cfg_dropout_prob = p.CfgDropoutProb,
            ema_decay = p.EmaDecay,
            weight_decay = p.WeightDecay,
            grad_clip_norm = p.GradClipNorm,
            logit_normal_mean = p.LogitNormalMean,
            logit_normal_std = p.LogitNormalStd,
            validation_every_steps = p.ValidationEverySteps,
            checkpoint_every_steps = p.CheckpointEverySteps,
            gradient_checkpointing = p.GradientCheckpointing,
            stages = p.Stages.Select((s, idx) => new
            {
                stage = idx + 1,
                name = s.Name,
                resolution = s.Resolution,
                steps = s.Steps,
                micro_batch_size = s.MicroBatchSize,
                grad_accum = s.GradAccum,
                learning_rate = s.LearningRate
            }).ToArray(),
            budget_estimate = new
            {
                total_parameters = est.TotalParameters,
                gflops_256 = Math.Round(est.GflopsPerImageAt256, 2),
                gflops_512 = Math.Round(est.GflopsPerImageAt512, 2),
                gflops_1024 = Math.Round(est.GflopsPerImageAt1024, 2),
                inference_bf16_bytes = est.InferenceBf16Bytes,
                inference_q8_bytes = est.InferenceQ8Bytes,
                training_states_bytes = est.TrainingStatesBytes
            }
        };

        return JsonSerializer.Serialize(payload, new JsonSerializerOptions { WriteIndented = true });
    }

    private static string BuildModelDitPy(ScratchDitProfile p) =>
        $$"""
        #!/usr/bin/env python3
        '''Diffusion Forge — Clean-Room Rectified Flow Latent DiT (HavenDiT)
        Preset      : {{p.Preset}} (Depth={{p.Depth}}, Hidden={{p.HiddenDim}}, Heads={{p.NumHeads}}, SwiGLU={{p.SwiGluHiddenDim}})
        Latent / TE : {{p.LatentChannels}}-ch VAE | {{p.TextConditionDim}}-dim Text Conditioning
        Design      : 2D Axial RoPE + Per-Head QK-RMSNorm + Cross-Attention + SwiGLU + adaLN-Zero
        '''
        from __future__ import annotations

        import math
        from dataclasses import asdict, dataclass
        from typing import Optional, Tuple

        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.utils.checkpoint import checkpoint


        @dataclass
        class HavenDiTConfig:
            latent_channels: int = {{p.LatentChannels}}
            patch_size: int = {{p.PatchSize}}
            hidden_dim: int = {{p.HiddenDim}}
            depth: int = {{p.Depth}}
            num_heads: int = {{p.NumHeads}}
            swiglu_hidden_dim: int = {{p.SwiGluHiddenDim}}
            text_dim: int = {{p.TextConditionDim}}
            max_text_tokens: int = {{p.MaxTextTokens}}
            rope_theta: float = 10000.0
            gradient_checkpointing: bool = {{(p.GradientCheckpointing ? "True" : "False")}}

            def to_dict(self) -> dict:
                return asdict(self)

            @classmethod
            def from_dict(cls, data: dict) -> "HavenDiTConfig":
                allowed = set(cls.__dataclass_fields__.keys())
                return cls(**{k: v for k, v in data.items() if k in allowed})


        class RMSNorm(nn.Module):
            def __init__(self, dim: int, eps: float = 1e-6):
                super().__init__()
                self.eps = eps
                self.weight = nn.Parameter(torch.ones(dim))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                in_dtype = x.dtype
                xf = x.float()
                rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
                return (xf * rms).to(in_dtype) * self.weight


        def build_2d_rope_freqs(
            grid_h: int,
            grid_w: int,
            head_dim: int,
            device: torch.device,
            theta: float = 10000.0,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            '''Computes dynamic 2D axial rotary cos/sin tables for arbitrary (grid_h, grid_w) resolution grids.'''
            if head_dim % 4 != 0:
                raise ValueError(f"2D Axial RoPE requires head_dim divisible by 4, got {head_dim}")
            half = head_dim // 2
            freqs = 1.0 / (theta ** (torch.arange(0, half, 2, device=device, dtype=torch.float32) / half))
            yy, xx = torch.meshgrid(
                torch.arange(grid_h, device=device, dtype=torch.float32),
                torch.arange(grid_w, device=device, dtype=torch.float32),
                indexing="ij",
            )
            ang_y = yy.reshape(-1, 1) * freqs.unsqueeze(0)
            ang_x = xx.reshape(-1, 1) * freqs.unsqueeze(0)
            angles = torch.cat([ang_y, ang_x], dim=-1)  # [N, head_dim // 2]
            cos = torch.cos(angles).unsqueeze(0).unsqueeze(0)  # [1, 1, N, D/2]
            sin = torch.sin(angles).unsqueeze(0).unsqueeze(0)
            return cos, sin


        def apply_2d_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
            in_dtype = x.dtype
            b, h, n, d = x.shape
            xr = x.float().reshape(b, h, n, d // 2, 2)
            x0, x1 = xr[..., 0], xr[..., 1]
            y0 = x0 * cos - x1 * sin
            y1 = x0 * sin + x1 * cos
            return torch.stack((y0, y1), dim=-1).reshape(b, h, n, d).to(in_dtype)


        def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


        class TimestepEmbedder(nn.Module):
            def __init__(self, hidden_dim: int, freq_dim: int = 256):
                super().__init__()
                self.freq_dim = freq_dim
                self.mlp = nn.Sequential(
                    nn.Linear(freq_dim, hidden_dim, bias=True),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim, bias=True),
                )

            def sinusoidal(self, t: torch.Tensor) -> torch.Tensor:
                half = self.freq_dim // 2
                freqs = torch.exp(
                    -math.log(10000.0) * torch.arange(0, half, device=t.device, dtype=torch.float32) / half
                )
                # Scale flow-matching t in [0, 1] by 1000.0 for full spectral resolution
                args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
                emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
                if self.freq_dim % 2 == 1:
                    emb = F.pad(emb, (0, 1))
                return emb

            def forward(self, t: torch.Tensor) -> torch.Tensor:
                emb = self.sinusoidal(t).to(self.mlp[0].weight.dtype)
                return self.mlp(emb)


        class SwiGLU(nn.Module):
            def __init__(self, hidden_dim: int, ffn_dim: int):
                super().__init__()
                self.w_gate = nn.Linear(hidden_dim, ffn_dim, bias=False)
                self.w_up = nn.Linear(hidden_dim, ffn_dim, bias=False)
                self.w_down = nn.Linear(ffn_dim, hidden_dim, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


        class SelfAttention2D(nn.Module):
            def __init__(self, hidden_dim: int, num_heads: int):
                super().__init__()
                self.num_heads = num_heads
                self.head_dim = hidden_dim // num_heads
                self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
                self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
                self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
                self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
                self.q_norm = RMSNorm(self.head_dim)
                self.k_norm = RMSNorm(self.head_dim)

            def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
                b, n, d = x.shape
                q = self.q_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
                k = self.k_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
                v = self.v_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
                q = apply_2d_rope(self.q_norm(q), cos, sin)
                k = apply_2d_rope(self.k_norm(k), cos, sin)
                out = F.scaled_dot_product_attention(q, k, v)
                out = out.transpose(1, 2).contiguous().view(b, n, d)
                return self.o_proj(out)


        class CrossAttention(nn.Module):
            def __init__(self, hidden_dim: int, num_heads: int):
                super().__init__()
                self.num_heads = num_heads
                self.head_dim = hidden_dim // num_heads
                self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
                self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
                self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
                self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
                self.q_norm = RMSNorm(self.head_dim)
                self.k_norm = RMSNorm(self.head_dim)

            def forward(
                self,
                x: torch.Tensor,
                context: torch.Tensor,
                context_mask: Optional[torch.Tensor] = None,
            ) -> torch.Tensor:
                b, n, d = x.shape
                m = context.shape[1]
                q = self.q_norm(self.q_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2))
                k = self.k_norm(self.k_proj(context).view(b, m, self.num_heads, self.head_dim).transpose(1, 2))
                v = self.v_proj(context).view(b, m, self.num_heads, self.head_dim).transpose(1, 2)

                attn_mask = None
                if context_mask is not None:
                    # Guard CFG-dropped all-False rows by unmasking position 0 (whose embedding is zero)
                    safe_mask = context_mask.bool().clone()
                    all_masked = ~safe_mask.any(dim=1)
                    if all_masked.any():
                        safe_mask[all_masked, 0] = True
                    attn_mask = safe_mask[:, None, None, :]

                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
                out = out.transpose(1, 2).contiguous().view(b, n, d)
                return self.o_proj(out)


        class DiTBlock(nn.Module):
            def __init__(self, hidden_dim: int, num_heads: int, ffn_dim: int):
                super().__init__()
                self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
                self.self_attn = SelfAttention2D(hidden_dim, num_heads)
                self.norm_cross = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
                self.cross_attn = CrossAttention(hidden_dim, num_heads)
                self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
                self.ffn = SwiGLU(hidden_dim, ffn_dim)
                self.adaLN_modulation = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(hidden_dim, 6 * hidden_dim, bias=True),
                )

            def forward(
                self,
                x: torch.Tensor,
                t_emb: torch.Tensor,
                ctx: torch.Tensor,
                ctx_mask: Optional[torch.Tensor],
                cos: torch.Tensor,
                sin: torch.Tensor,
            ) -> torch.Tensor:
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(t_emb).chunk(6, dim=-1)
                x = x + gate_msa.unsqueeze(1) * self.self_attn(modulate(self.norm1(x), shift_msa, scale_msa), cos, sin)
                x = x + self.cross_attn(self.norm_cross(x), ctx, ctx_mask)
                x = x + gate_mlp.unsqueeze(1) * self.ffn(modulate(self.norm2(x), shift_mlp, scale_mlp))
                return x


        class FinalLayer(nn.Module):
            def __init__(self, hidden_dim: int, patch_dim: int):
                super().__init__()
                self.norm_final = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
                self.adaLN_modulation = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(hidden_dim, 2 * hidden_dim, bias=True),
                )
                self.linear = nn.Linear(hidden_dim, patch_dim, bias=True)

            def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
                shift, scale = self.adaLN_modulation(t_emb).chunk(2, dim=-1)
                return self.linear(modulate(self.norm_final(x), shift, scale))


        class HavenDiT(nn.Module):
            '''Clean-Room Rectified Flow Latent Diffusion Transformer (from-scratch trainable).'''

            def __init__(self, cfg: HavenDiTConfig):
                super().__init__()
                self.cfg = cfg
                patch_dim = cfg.latent_channels * cfg.patch_size * cfg.patch_size
                self.patch_embed = nn.Linear(patch_dim, cfg.hidden_dim, bias=True)
                self.t_embedder = TimestepEmbedder(cfg.hidden_dim, freq_dim=256)
                self.text_proj = nn.Linear(cfg.text_dim, cfg.hidden_dim, bias=True)
                self.blocks = nn.ModuleList([
                    DiTBlock(cfg.hidden_dim, cfg.num_heads, cfg.swiglu_hidden_dim)
                    for _ in range(cfg.depth)
                ])
                self.final_layer = FinalLayer(cfg.hidden_dim, patch_dim)
                self.init_weights()

            def init_weights(self) -> None:
                def _basic_init(m: nn.Module) -> None:
                    if isinstance(m, nn.Linear):
                        nn.init.xavier_uniform_(m.weight)
                        if m.bias is not None:
                            nn.init.zeros_(m.bias)

                self.apply(_basic_init)
                nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
                nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
                # adaLN-Zero initialization so every block begins as an identity mapping
                for block in self.blocks:
                    nn.init.zeros_(block.adaLN_modulation[-1].weight)
                    nn.init.zeros_(block.adaLN_modulation[-1].bias)
                nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
                nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
                nn.init.zeros_(self.final_layer.linear.weight)
                nn.init.zeros_(self.final_layer.linear.bias)

            def patchify(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
                b, c, h, w = x.shape
                p = self.cfg.patch_size
                if h % p != 0 or w % p != 0:
                    raise ValueError(f"Latent spatial shape ({h}, {w}) must be divisible by patch_size={p}")
                gh, gw = h // p, w // p
                tokens = x.reshape(b, c, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).reshape(b, gh * gw, c * p * p)
                return tokens, gh, gw

            def unpatchify(self, tokens: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
                b = tokens.shape[0]
                c = self.cfg.latent_channels
                p = self.cfg.patch_size
                return tokens.reshape(b, gh, gw, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, c, gh * p, gw * p)

            def forward(
                self,
                x: torch.Tensor,
                t: torch.Tensor,
                text_embeds: torch.Tensor,
                text_mask: Optional[torch.Tensor] = None,
            ) -> torch.Tensor:
                tokens, gh, gw = self.patchify(x)
                h = self.patch_embed(tokens)
                t_emb = self.t_embedder(t)
                ctx = self.text_proj(text_embeds)
                cos, sin = build_2d_rope_freqs(gh, gw, self.cfg.hidden_dim // self.cfg.num_heads, x.device, self.cfg.rope_theta)

                for block in self.blocks:
                    if self.cfg.gradient_checkpointing and self.training:
                        h = checkpoint(block, h, t_emb, ctx, text_mask, cos, sin, use_reentrant=False)
                    else:
                        h = block(h, t_emb, ctx, text_mask, cos, sin)

                out_tokens = self.final_layer(h, t_emb)
                return self.unpatchify(out_tokens, gh, gw)

            def count_parameters(self) -> int:
                return sum(param.numel() for param in self.parameters())


        @torch.no_grad()
        def sample_rectified_flow(
            model: HavenDiT,
            shape: Tuple[int, int, int, int],
            cond_embeds: torch.Tensor,
            uncond_embeds: Optional[torch.Tensor] = None,
            cond_mask: Optional[torch.Tensor] = None,
            uncond_mask: Optional[torch.Tensor] = None,
            steps: int = 28,
            cfg_scale: float = 5.0,
            seed: int = 42,
        ) -> torch.Tensor:
            '''Rectified Flow Euler ODE sampler integrating t=1.0 (pure noise) -> t=0.0 (clean latent).'''
            device = cond_embeds.device
            dtype = cond_embeds.dtype
            gen = torch.Generator(device="cpu").manual_seed(seed)
            x = torch.randn(shape, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
            b = shape[0]

            if uncond_embeds is None:
                uncond_embeds = torch.zeros_like(cond_embeds)
            if uncond_mask is None and cond_mask is not None:
                uncond_mask = torch.zeros_like(cond_mask)

            ts = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
            for i in range(steps):
                t_cur = ts[i].expand(b)
                dt = ts[i] - ts[i + 1]
                if cfg_scale > 1.0:
                    v_cond = model(x, t_cur, cond_embeds, cond_mask)
                    v_uncond = model(x, t_cur, uncond_embeds, uncond_mask)
                    v = v_uncond + cfg_scale * (v_cond - v_uncond)
                else:
                    v = model(x, t_cur, cond_embeds, cond_mask)
                x = (x.float() - dt * v.float()).to(dtype)
            return x
        """;

    private static string BuildPrecacheLatentsPy(ScratchDitProfile p)
    {
        string vaeSubfolder = p.VaeKind == FoundryVaeKind.Flux16Ch ? "vae" : "";
        string teFamily = p.TextEncoderKind == FoundryTextEncoderKind.ClipL ? "clip" : "t5";
        return $$"""
            #!/usr/bin/env python3
            '''Diffusion Forge — Latent & Text Conditioning Pre-Cacher
            Streams POSIX WebDataset .tar shards (produced by `diffusion-forge curate`) or raw image directories
            through a frozen VAE + frozen Text Encoder, writing packed BF16 .pt latent shards for ultra-fast
            GPU or Cloud TPU v5e/v6e from-scratch DiT training.
            '''
            import argparse
            import io
            import subprocess
            import tarfile
            from pathlib import Path
            from typing import List, Tuple

            import torch
            from PIL import Image
            from torchvision import transforms
            from diffusers import AutoencoderKL
            from transformers import AutoTokenizer, CLIPTextModel, T5EncoderModel


            def load_vae(repo_id: str, subfolder: str, device: torch.device) -> AutoencoderKL:
                kwargs = {"subfolder": subfolder} if subfolder else {}
                vae = AutoencoderKL.from_pretrained(repo_id, **kwargs)
                vae.requires_grad_(False)
                vae.eval()
                return vae.to(device=device, dtype=torch.float32)


            def load_text_encoder(repo_id: str, family: str, device: torch.device):
                tokenizer = AutoTokenizer.from_pretrained(repo_id)
                if family == "clip":
                    model = CLIPTextModel.from_pretrained(repo_id)
                else:
                    model = T5EncoderModel.from_pretrained(repo_id)
                model.requires_grad_(False)
                model.eval()
                return tokenizer, model.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)


            def iter_tar_samples(tar_path: Path) -> List[Tuple[Image.Image, str]]:
                buckets = {}
                with tarfile.open(tar_path, "r") as tf:
                    for member in tf.getmembers():
                        if not member.isfile():
                            continue
                        p = Path(member.name)
                        stem = p.stem
                        ext = p.suffix.lower()
                        raw = tf.extractfile(member).read()
                        entry = buckets.setdefault(stem, {})
                        if ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                            entry["img"] = raw
                        elif ext == ".txt":
                            entry["txt"] = raw.decode("utf-8", errors="ignore").strip()
                out = []
                for stem in sorted(buckets.keys()):
                    item = buckets[stem]
                    if "img" not in item:
                        continue
                    try:
                        img = Image.open(io.BytesIO(item["img"])).convert("RGB")
                        out.append((img, item.get("txt", "")))
                    except Exception:
                        continue
                return out


            def iter_raw_dir_samples(raw_dir: Path) -> List[Tuple[Image.Image, str]]:
                out = []
                for p in sorted(raw_dir.rglob("*")):
                    if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                        continue
                    cap = p.with_suffix(".txt").read_text(encoding="utf-8", errors="ignore").strip() if p.with_suffix(".txt").exists() else ""
                    try:
                        out.append((Image.open(p).convert("RGB"), cap))
                    except Exception:
                        continue
                return out


            @torch.no_grad()
            def encode_samples(samples, tf, vae, tokenizer, te_model, max_tokens: int, batch_size: int, device: torch.device):
                shift = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)
                scale = float(getattr(vae.config, "scaling_factor", 0.18215) or 0.18215)
                all_latents = []
                all_text = []
                all_masks = []
                all_captions = []

                for i in range(0, len(samples), batch_size):
                    chunk = samples[i : i + batch_size]
                    px = torch.stack([tf(img) for img, _ in chunk], dim=0).to(device=device, dtype=torch.float32)
                    caps = [cap for _, cap in chunk]

                    lat = vae.encode(px).latent_dist.sample()
                    lat = ((lat - shift) * scale).to(dtype=torch.bfloat16).cpu()

                    tok = tokenizer(
                        caps,
                        padding="max_length",
                        truncation=True,
                        max_length=max_tokens,
                        return_tensors="pt",
                    )
                    input_ids = tok.input_ids.to(device)
                    attn_mask = tok.attention_mask.to(device)
                    te_out = te_model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
                    all_latents.append(lat)
                    all_text.append(te_out.to(dtype=torch.bfloat16).cpu())
                    all_masks.append(attn_mask.bool().cpu())
                    all_captions.extend(caps)

                return {
                    "latents": torch.cat(all_latents, dim=0),
                    "text_embeds": torch.cat(all_text, dim=0),
                    "text_mask": torch.cat(all_masks, dim=0),
                    "captions": all_captions,
                }


            def main():
                parser = argparse.ArgumentParser()
                parser.add_argument("--shards-dir", default="", help="Directory of WebDataset .tar shards from diffusion-forge curate")
                parser.add_argument("--raw-dir", default="", help="Alternative raw image + .txt folder")
                parser.add_argument("--out-dir", required=True, help="Output directory for packed BF16 .pt latent shards")
                parser.add_argument("--resolution", type=int, default=256)
                parser.add_argument("--vae-id", default="{{p.DefaultVaeRepoId}}")
                parser.add_argument("--vae-subfolder", default="{{vaeSubfolder}}")
                parser.add_argument("--te-id", default="{{p.DefaultTextEncoderRepoId}}")
                parser.add_argument("--te-family", choices=["t5", "clip"], default="{{teFamily}}")
                parser.add_argument("--max-tokens", type=int, default={{p.MaxTextTokens}})
                parser.add_argument("--batch-size", type=int, default=16)
                parser.add_argument("--gcs-dest", default="", help="Optional gs://bucket/latents destination for automatic gsutil upload")
                args = parser.parse_args()

                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                out_dir = Path(args.out_dir)
                out_dir.mkdir(parents=True, exist_ok=True)

                tf = transforms.Compose([
                    transforms.Resize(args.resolution, interpolation=transforms.InterpolationMode.BICUBIC),
                    transforms.CenterCrop(args.resolution),
                    transforms.ToTensor(),
                    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
                ])

                vae = load_vae(args.vae_id, args.vae_subfolder, device)
                tokenizer, te_model = load_text_encoder(args.te_id, args.te_family, device)

                jobs = []
                if args.shards_dir:
                    for tar_path in sorted(Path(args.shards_dir).glob("*.tar")):
                        jobs.append((tar_path.stem, lambda p=tar_path: iter_tar_samples(p)))
                elif args.raw_dir:
                    jobs.append(("raw_shard_000000", lambda p=Path(args.raw_dir): iter_raw_dir_samples(p)))
                else:
                    raise SystemExit("Provide either --shards-dir or --raw-dir")

                for name, loader in jobs:
                    out_pt = out_dir / f"{name}_res{args.resolution}.pt"
                    if out_pt.exists():
                        print(f"[PreCache] Skipping existing {out_pt.name}")
                        continue
                    samples = loader()
                    if not samples:
                        continue
                    packed = encode_samples(samples, tf, vae, tokenizer, te_model, args.max_tokens, args.batch_size, device)
                    packed["resolution"] = args.resolution
                    tmp_pt = out_pt.with_suffix(".pt.tmp")
                    torch.save(packed, tmp_pt)
                    tmp_pt.replace(out_pt)
                    print(f"[PreCache] Wrote {out_pt.name} ({packed['latents'].shape[0]} samples, shape={tuple(packed['latents'].shape)})")
                    if args.gcs_dest:
                        dest = args.gcs_dest.rstrip("/") + "/" + out_pt.name
                        subprocess.run(["gsutil", "cp", str(out_pt), dest], check=True)


            if __name__ == "__main__":
                main()
            """;
    }

    private static string BuildTrainDitScratchPy(ScratchDitProfile p)
    {
        string backendDefault = p.Backend == ComputeTarget.CloudTpuXla ? "tpu" : "cuda";
        string cfgDrop = p.CfgDropoutProb.ToString("0.###", CultureInfo.InvariantCulture);
        string emaDecay = p.EmaDecay.ToString("0.######", CultureInfo.InvariantCulture);
        string wd = p.WeightDecay.ToString("0.###", CultureInfo.InvariantCulture);
        string clipNorm = p.GradClipNorm.ToString("0.###", CultureInfo.InvariantCulture);
        string lnMean = p.LogitNormalMean.ToString("0.###", CultureInfo.InvariantCulture);
        string lnStd = p.LogitNormalStd.ToString("0.###", CultureInfo.InvariantCulture);

        return $$"""
            #!/usr/bin/env python3
            '''Diffusion Forge — From-Scratch Rectified Flow DiT Trainer (CUDA + Cloud TPU v5e/v6e)
            Model Name : {{p.ModelName}} ({{p.Preset}})
            Objective  : Rectified Flow Velocity Matching (Logit-Normal t, x_t = (1-t)*x_0 + t*eps, v = eps - x_0)
            Curriculum : Progressive 256px -> 512px -> 1024px with dynamic 2D Axial RoPE & EMA SafeTensors export
            '''
            import argparse
            import copy
            import json
            import math
            import os
            import time
            from pathlib import Path
            from typing import Dict, List, Optional

            import torch
            import torch.nn.functional as F
            from safetensors.torch import load_file, save_file

            from model_dit import HavenDiT, HavenDiTConfig, sample_rectified_flow


            class PreCachedLatentStream:
                '''Streams BF16 pre-cached .pt shards partitioned cleanly across distributed ranks (zero duplicate batches).'''

                def __init__(self, latents_dir: str, rank: int, world_size: int, batch_size: int, seed: int = 42):
                    all_shards = sorted(Path(latents_dir).glob("*.pt"))
                    if not all_shards:
                        raise RuntimeError(f"No pre-cached .pt latent shards found in {latents_dir}")
                    self.shards = all_shards[rank::max(1, world_size)] or all_shards
                    self.batch_size = max(1, batch_size)
                    self.rng = torch.Generator().manual_seed(seed + rank * 997)
                    self.epoch = 0

                def batches(self):
                    while True:
                        self.epoch += 1
                        order = torch.randperm(len(self.shards), generator=self.rng).tolist()
                        for s_idx in order:
                            pack = torch.load(self.shards[s_idx], map_location="cpu", weights_only=False)
                            lat = pack["latents"]
                            txt = pack["text_embeds"]
                            msk = pack["text_mask"]
                            n = lat.shape[0]
                            perm = torch.randperm(n, generator=self.rng)
                            for i in range(0, n, self.batch_size):
                                idx = perm[i : i + self.batch_size]
                                if idx.numel() == 0:
                                    continue
                                yield lat[idx], txt[idx], msk[idx]


            class SyntheticLatentStream:
                '''Zero-dataset smoke test stream to validate convergence, memory, XLA compilation & SafeTensors export.'''

                def __init__(self, cfg: HavenDiTConfig, resolution: int, batch_size: int):
                    self.cfg = cfg
                    self.lat_side = max(cfg.patch_size, resolution // 8)
                    self.batch_size = max(1, batch_size)

                def batches(self):
                    while True:
                        lat = torch.randn(self.batch_size, self.cfg.latent_channels, self.lat_side, self.lat_side, dtype=torch.bfloat16)
                        txt = torch.randn(self.batch_size, self.cfg.max_text_tokens, self.cfg.text_dim, dtype=torch.bfloat16)
                        msk = torch.ones(self.batch_size, self.cfg.max_text_tokens, dtype=torch.bool)
                        yield lat, txt, msk


            def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
                if step < warmup_steps:
                    return base_lr * float(step + 1) / float(max(1, warmup_steps))
                progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
                return base_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * progress)))


            @torch.no_grad()
            def update_ema(ema_model: HavenDiT, live_model: HavenDiT, decay: float) -> None:
                for p_ema, p_live in zip(ema_model.parameters(), live_model.parameters()):
                    p_ema.data.mul_(decay).add_(p_live.data.to(p_ema.dtype), alpha=1.0 - decay)


            def export_ema_safetensors(ema_model: HavenDiT, cfg: HavenDiTConfig, out_path: Path, model_name: str, step: int, stage: int) -> None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                state = {k: v.detach().to("cpu", dtype=torch.bfloat16).contiguous() for k, v in ema_model.state_dict().items()}
                metadata = {
                    "modelspec.title": model_name,
                    "modelspec.architecture": "haven_dit_rf",
                    "modelspec.prediction_type": "flow_matching",
                    "diffusion.source_architecture": "HavenDit",
                    "haven_dit.stage": str(stage),
                    "haven_dit.step": str(step),
                    "haven_dit.config_json": json.dumps(cfg.to_dict()),
                }
                tmp = out_path.with_suffix(".safetensors.tmp")
                save_file(state, str(tmp), metadata=metadata)
                tmp.replace(out_path)


            def load_stage_settings(config_path: Path, stage_num: int):
                raw = json.loads(config_path.read_text(encoding="utf-8"))
                cfg = HavenDiTConfig.from_dict(raw)
                stages = raw.get("stages", [])
                stage_spec = stages[min(max(1, stage_num), len(stages)) - 1] if stages else {
                    "resolution": 256, "steps": 10000, "micro_batch_size": 8, "grad_accum": 2, "learning_rate": 1.5e-4
                }
                return raw, cfg, stage_spec


            def run_training_loop(rank: int, world_size: int, device: torch.device, is_tpu: bool, xm, args) -> None:
                raw_cfg, cfg, stage_spec = load_stage_settings(Path(args.config), args.stage)
                resolution = args.resolution or int(stage_spec["resolution"])
                max_steps = args.max_steps or int(stage_spec["steps"])
                batch_size = args.batch_size or int(stage_spec["micro_batch_size"])
                grad_accum = args.grad_accum or int(stage_spec["grad_accum"])
                base_lr = args.lr or float(stage_spec["learning_rate"])
                warmup_steps = min(500, max(10, max_steps // 20))

                dtype = torch.bfloat16 if (is_tpu or device.type == "cuda") else torch.float32
                model = HavenDiT(cfg).to(device=device, dtype=dtype)
                if args.resume_from:
                    sd = load_file(args.resume_from, device="cpu")
                    model.load_state_dict(sd, strict=True)
                    if rank == 0:
                        print(f"[HavenDiT] Loaded weights from {args.resume_from} for Stage {args.stage} ({resolution}px)")

                ema_model = copy.deepcopy(model).eval()
                ema_model.requires_grad_(False)

                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=base_lr,
                    betas=(0.9, 0.95),
                    weight_decay={{wd}},
                )

                if args.synthetic:
                    stream = SyntheticLatentStream(cfg, resolution, batch_size)
                else:
                    stream = PreCachedLatentStream(args.latents_dir, rank, world_size, batch_size, seed=args.seed)
                batch_iter = stream.batches()

                if rank == 0:
                    print(
                        f"[HavenDiT] Model={{p.ModelName}} | Params={model.count_parameters():,} | "
                        f"Stage={args.stage} ({resolution}px) | Steps={max_steps} | Batch={batch_size}x{grad_accum}x{world_size}"
                    )

                out_dir = Path(args.output_dir)
                model.train()
                t0 = time.time()

                for step in range(1, max_steps + 1):
                    lr = cosine_lr(step - 1, max_steps, base_lr, warmup_steps)
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr

                    optimizer.zero_grad(set_to_none=True)
                    accum_loss = 0.0

                    for _ in range(grad_accum):
                        x0, txt, msk = next(batch_iter)
                        x0 = x0.to(device=device, dtype=dtype)
                        txt = txt.to(device=device, dtype=dtype)
                        msk = msk.to(device=device)

                        # Classifier-Free Guidance caption dropout
                        drop = torch.rand(x0.shape[0], device=device) < {{cfgDrop}}
                        if drop.any():
                            txt = txt.clone()
                            msk = msk.clone()
                            txt[drop] = 0
                            msk[drop] = False

                        # Logit-Normal Rectified Flow timestep sampling in (0, 1)
                        u = torch.randn(x0.shape[0], device=device, dtype=torch.float32) * {{lnStd}} + {{lnMean}}
                        t = torch.sigmoid(u).clamp(1e-4, 1.0 - 1e-4)
                        t_view = t.view(-1, 1, 1, 1)

                        eps = torch.randn_like(x0, dtype=torch.float32)
                        x_t = ((1.0 - t_view) * x0.float() + t_view * eps).to(dtype)
                        v_target = eps - x0.float()

                        if not is_tpu and device.type == "cuda":
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                v_pred = model(x_t, t, txt, msk)
                        else:
                            v_pred = model(x_t, t, txt, msk)

                        loss = F.mse_loss(v_pred.float(), v_target) / float(grad_accum)
                        loss.backward()
                        accum_loss += float(loss.detach().cpu().item())

                    torch.nn.utils.clip_grad_norm_(model.parameters(), {{clipNorm}})
                    if is_tpu:
                        xm.optimizer_step(optimizer)
                        xm.mark_step()
                    else:
                        optimizer.step()

                    update_ema(ema_model, model, {{emaDecay}})

                    if rank == 0 and (step % max(1, args.log_every) == 0 or step == max_steps):
                        dt = max(1e-3, time.time() - t0)
                        print(f"[HavenDiT Stage {args.stage}] step {step}/{max_steps} | loss={accum_loss:.5f} | lr={lr:.3e} | {step / dt:.2f} step/s")

                    if rank == 0 and args.val_every > 0 and step % args.val_every == 0:
                        lat_side = max(cfg.patch_size, resolution // 8)
                        val_txt = torch.zeros(1, cfg.max_text_tokens, cfg.text_dim, device=device, dtype=dtype)
                        sample = sample_rectified_flow(ema_model, (1, cfg.latent_channels, lat_side, lat_side), val_txt, steps=16, cfg_scale=1.0)
                        print(f"[HavenDiT Val] step {step}: latent mean={sample.float().mean().item():.4f} std={sample.float().std().item():.4f}")

                    if rank == 0 and args.save_every > 0 and step % args.save_every == 0:
                        ckpt_path = out_dir / "checkpoints" / f"{{p.ModelName}}_s{args.stage}_step{step:07d}_ema.safetensors"
                        export_ema_safetensors(ema_model, cfg, ckpt_path, raw_cfg.get("model_name", "{{p.ModelName}}"), step, args.stage)
                        print(f"[HavenDiT] Saved EMA checkpoint -> {ckpt_path}")

                if is_tpu:
                    xm.rendezvous("haven_dit_final_export")
                if rank == 0:
                    final_path = out_dir / f"{{p.ModelName}}_stage{args.stage}_ema.safetensors"
                    export_ema_safetensors(ema_model, cfg, final_path, raw_cfg.get("model_name", "{{p.ModelName}}"), max_steps, args.stage)
                    print(f"[HavenDiT] Stage {args.stage} complete! Final EMA SafeTensors -> {final_path}")


            def _tpu_worker(index: int, args) -> None:
                import torch_xla.core.xla_model as xm

                device = xm.xla_device()
                world_size = max(1, xm.xrt_world_size())
                run_training_loop(index, world_size, device, True, xm, args)


            def main() -> None:
                parser = argparse.ArgumentParser()
                parser.add_argument("--config", default="./dit_config.json")
                parser.add_argument("--latents-dir", default="./latents_256")
                parser.add_argument("--output-dir", default="./out_scratch_dit")
                parser.add_argument("--backend", choices=["cuda", "tpu", "cpu"], default="{{backendDefault}}")
                parser.add_argument("--stage", type=int, default=1, help="Curriculum stage 1 (256px), 2 (512px), or 3 (1024px)")
                parser.add_argument("--resume-from", default="", help="Previous stage EMA .safetensors checkpoint")
                parser.add_argument("--resolution", type=int, default=0)
                parser.add_argument("--max-steps", type=int, default=0)
                parser.add_argument("--batch-size", type=int, default=0)
                parser.add_argument("--grad-accum", type=int, default=0)
                parser.add_argument("--lr", type=float, default=0.0)
                parser.add_argument("--log-every", type=int, default=25)
                parser.add_argument("--val-every", type=int, default={{p.ValidationEverySteps}})
                parser.add_argument("--save-every", type=int, default={{p.CheckpointEverySteps}})
                parser.add_argument("--seed", type=int, default=42)
                parser.add_argument("--synthetic", action="store_true", help="Run synthetic latent smoke test with zero dataset downloads")
                args = parser.parse_args()

                if args.backend == "tpu":
                    import torch_xla.distributed.xla_multiprocessing as xmp

                    xmp.spawn(_tpu_worker, args=(args,))
                else:
                    device = torch.device("cuda" if (args.backend == "cuda" and torch.cuda.is_available()) else "cpu")
                    run_training_loop(0, 1, device, False, None, args)


            if __name__ == "__main__":
                main()
            """;
    }

    private static string BuildRunCudaFoundrySh(ScratchDitProfile p) =>
        $"""
        #!/usr/bin/env bash
        set -euo pipefail

        # 1. Pre-cache latents for 256px, 512px, and 1024px from WebDataset .tar shards
        python3 precache_latents.py --shards-dir ./shards --out-dir ./latents_256  --resolution 256
        python3 precache_latents.py --shards-dir ./shards --out-dir ./latents_512  --resolution 512
        python3 precache_latents.py --shards-dir ./shards --out-dir ./latents_1024 --resolution 1024

        # 2. Progressive 3-Stage Rectified Flow DiT Training (2D RoPE adapts automatically!)
        python3 train_dit_scratch.py --backend cuda --stage 1 --latents-dir ./latents_256  --output-dir ./out
        python3 train_dit_scratch.py --backend cuda --stage 2 --latents-dir ./latents_512  --output-dir ./out --resume-from ./out/{p.ModelName}_stage1_ema.safetensors
        python3 train_dit_scratch.py --backend cuda --stage 3 --latents-dir ./latents_1024 --output-dir ./out --resume-from ./out/{p.ModelName}_stage2_ema.safetensors
        """;

    private static string BuildProvisionTpuSh(ScratchDitProfile p) =>
        $"""
        #!/usr/bin/env bash
        set -euo pipefail
        SPOT_FLAG="{(p.UseSpotTpu ? "--spot" : "")}"
        gcloud compute tpus tpu-vm create "df-scratch-{p.ModelName}" \
          --project="{p.GcpProjectId}" \
          --zone="{p.GcpZone}" \
          --accelerator-type="{p.TpuAcceleratorType}" \
          --version="v2-alpha-tpuv6e" \
          $SPOT_FLAG
        """;

    private static string BuildRunTpuFoundrySh(ScratchDitProfile p) =>
        $"""
        #!/usr/bin/env bash
        set -euo pipefail
        export PJRT_DEVICE=TPU

        # Pre-cache latents (run on GPU or CPU host, then sync to TPU VM / GCS)
        # python3 precache_latents.py --shards-dir ./shards --out-dir ./latents_256 --resolution 256

        # Progressive 3-Stage Multi-Chip Cloud TPU Training (v6e / v5e BF16)
        python3 train_dit_scratch.py --backend tpu --stage 1 --latents-dir ./latents_256  --output-dir ./out
        python3 train_dit_scratch.py --backend tpu --stage 2 --latents-dir ./latents_512  --output-dir ./out --resume-from ./out/{p.ModelName}_stage1_ema.safetensors
        python3 train_dit_scratch.py --backend tpu --stage 3 --latents-dir ./latents_1024 --output-dir ./out --resume-from ./out/{p.ModelName}_stage2_ema.safetensors
        """;

    private static string BuildReadmeFoundryMd(ScratchDitProfile p, DitArchitectureEstimate est) =>
        $"""
        # Diffusion Forge — From-Scratch Rectified Flow DiT Foundry (`{p.ModelName}`)

        {DitBlueprint.FormatReport(p, est)}

        ## End-to-End Pipeline

        1. **Caption raw images locally** using `haven-server` (Gemma 4 / Ava 4.5 SigLIP):
           ```bash
           diffusion-forge caption ./raw_images --endpoint http://127.0.0.1:11436 --style dense
           ```
        2. **Audit, deduplicate, aspect-bucket, and pack POSIX `.tar` WebDataset shards**:
           ```bash
           diffusion-forge curate ./raw_images ./shards --res 512 --min-side 256 --shard-size 1000
           ```
        3. **Zero-dataset synthetic smoke test** (verify math, memory & SafeTensors export in seconds):
           ```bash
           python3 train_dit_scratch.py --backend {(p.Backend == ComputeTarget.CloudTpuXla ? "tpu" : "cuda")} --stage 1 --synthetic --max-steps 5 --batch-size 2 --grad-accum 1 --val-every 0 --save-every 0
           ```
        4. **Pre-cache latents & run progressive 256 -> 512 -> 1024 pretraining**:
           See `{(p.Backend == ComputeTarget.CloudTpuXla ? "run_tpu_foundry.sh" : "run_foundry.sh")}`.
        5. **Inspect & export final EMA SafeTensors to native Q8_0 GGUF**:
           ```bash
           diffusion-forge inspect ./out/{p.ModelName}_stage3_ema.safetensors
           diffusion-forge export-gguf ./out/{p.ModelName}_stage3_ema.safetensors ./out/{p.ModelName}-q8_0.gguf --quant q8_0
           ```
        """;
}
