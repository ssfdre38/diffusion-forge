using System.Globalization;

namespace DiffusionForge.Core;

/// <summary>
/// Emits complete, architecture-accurate full-checkpoint / DreamBooth fine-tuning pipelines
/// for SD 1.5, SDXL / PonyXL (dual CLIP + added_cond_kwargs), and FLUX.1 (DiT + Rectified Flow Matching)
/// on both CUDA (diffusers + accelerate) and multi-chip Cloud TPU v5e/v6e (torch_xla).
/// </summary>
public static class TrainingPipelineEmitter
{
    /// <summary>Creates recommended defaults for a full checkpoint fine-tune profile.</summary>
    public static CheckpointTrainProfile CreateDefaultProfile(DiffusionArch arch, ComputeTarget backend, string modelName = "custom_diffusion_v1")
    {
        string baseId = arch switch
        {
            DiffusionArch.Sd15 => "stable-diffusion-v1-5/stable-diffusion-v1-5",
            DiffusionArch.PonyXl => "AstraliteHeart/pony-diffusion-v6-xl",
            DiffusionArch.Flux1 => "black-forest-labs/FLUX.1-dev",
            _ => "stabilityai/stable-diffusion-xl-base-1.0"
        };

        int res = arch == DiffusionArch.Sd15 ? 512 : 1024;
        double lr = arch == DiffusionArch.Flux1 ? 1e-6 : 2e-6;
        PredictionType pred = arch == DiffusionArch.Flux1 ? PredictionType.FlowMatching : PredictionType.Epsilon;

        return new CheckpointTrainProfile
        {
            ModelName = modelName,
            Architecture = arch,
            Backend = backend,
            PretrainedModelId = baseId,
            Resolution = res,
            LearningRate = lr,
            Prediction = pred,
            BatchSize = backend == ComputeTarget.CloudTpuXla ? 4 : 1,
            GradientAccumulation = backend == ComputeTarget.CloudTpuXla ? 2 : 4,
            MaxTrainSteps = 1200
        };
    }

    /// <summary>Generates executable Python/Bash scripts and optionally writes them to <paramref name="outputDir"/>.</summary>
    public static EmittedTrainingBundle Emit(CheckpointTrainProfile profile, string? outputDir = null)
    {
        ArgumentNullException.ThrowIfNull(profile);
        string targetDir = string.IsNullOrWhiteSpace(outputDir) ? Path.GetFullPath(profile.OutputDir) : Path.GetFullPath(outputDir);
        var files = new Dictionary<string, string>(StringComparer.Ordinal);

        if (profile.Backend == ComputeTarget.CloudTpuXla)
        {
            files["train_checkpoint_tpu.py"] = BuildTpuScript(profile);
            files["provision_tpu.sh"] = BuildTpuProvisionScript(profile);
        }
        else
        {
            files["train_checkpoint_cuda.py"] = BuildCudaScript(profile);
            files["run_train.sh"] = BuildCudaLaunchScript(profile);
        }

        files["README_FORGE.md"] = BuildReadme(profile);

        if (!string.IsNullOrWhiteSpace(outputDir))
        {
            Directory.CreateDirectory(targetDir);
            foreach (var (name, content) in files)
            {
                File.WriteAllText(Path.Combine(targetDir, name), content);
            }
        }

        return new EmittedTrainingBundle
        {
            OutputDirectory = targetDir,
            Profile = profile,
            Files = files
        };
    }

    private static string ResolveArchKey(DiffusionArch arch) => arch switch
    {
        DiffusionArch.Sd15 or DiffusionArch.Sd21 => "sd15",
        DiffusionArch.Flux1 or DiffusionArch.Flux2 => "flux1",
        _ => "sdxl"
    };

    private static string ResolvePredictionKey(CheckpointTrainProfile p) => p.Prediction switch
    {
        PredictionType.VPrediction => "v_prediction",
        PredictionType.FlowMatching => "flow_matching",
        _ => p.Architecture is DiffusionArch.Flux1 or DiffusionArch.Flux2 ? "flow_matching" : "epsilon"
    };

    private static string BuildCudaScript(CheckpointTrainProfile p)
    {
        string lrStr = p.LearningRate.ToString("0.###E-0", CultureInfo.InvariantCulture);
        string teLrStr = p.TextEncoderLr.ToString("0.###E-0", CultureInfo.InvariantCulture);
        string priorStr = p.PriorLossWeight.ToString("0.##", CultureInfo.InvariantCulture);
        string archKey = ResolveArchKey(p.Architecture);
        string predKey = ResolvePredictionKey(p);

        return $$"""
            #!/usr/bin/env python3
            '''Diffusion Forge — Full Checkpoint / DreamBooth Fine-Tuner (CUDA / Diffusers + Accelerate)
            Target Architecture : {{p.Architecture}} (family={{archKey}})
            Base Checkpoint     : {{p.PretrainedModelId}}
            Prediction Mode     : {{predKey}}
            '''
            import argparse
            from pathlib import Path
            import torch
            import torch.nn.functional as F
            from torch.utils.data import Dataset, DataLoader
            from PIL import Image
            from torchvision import transforms
            from accelerate import Accelerator
            from diffusers import AutoencoderKL, DDPMScheduler, FluxTransformer2DModel, UNet2DConditionModel
            from safetensors.torch import save_file
            from transformers import AutoTokenizer, CLIPTextModel, CLIPTextModelWithProjection, T5EncoderModel


            class ImageCaptionDataset(Dataset):
                def __init__(self, data_dir: str, size: int, default_prompt: str):
                    self.root = Path(data_dir)
                    self.images = sorted([
                        p for p in self.root.rglob("*")
                        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
                    ])
                    if not self.images:
                        raise RuntimeError(f"No training images found in {data_dir}")
                    self.default_prompt = default_prompt
                    self.tf = transforms.Compose([
                        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
                        transforms.CenterCrop(size),
                        transforms.ToTensor(),
                        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
                    ])

                def __len__(self):
                    return len(self.images)

                def __getitem__(self, idx):
                    img_path = self.images[idx]
                    cap_path = img_path.with_suffix(".txt")
                    prompt = cap_path.read_text(encoding="utf-8", errors="ignore").strip() if cap_path.exists() else self.default_prompt
                    img = Image.open(img_path).convert("RGB")
                    return {"pixel_values": self.tf(img), "prompt": prompt}


            def pack_flux_latents(latents: torch.Tensor) -> torch.Tensor:
                b, c, h, w = latents.shape
                return latents.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, (h // 2) * (w // 2), c * 4)


            def unpack_flux_latents(tokens: torch.Tensor, h: int, w: int, c: int) -> torch.Tensor:
                b = tokens.shape[0]
                return tokens.view(b, h // 2, w // 2, c, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w)


            def prepare_flux_img_ids(h_patches: int, w_patches: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
                img_ids = torch.zeros(h_patches, w_patches, 3, device=device, dtype=dtype)
                img_ids[..., 1] = torch.arange(h_patches, device=device, dtype=dtype)[:, None]
                img_ids[..., 2] = torch.arange(w_patches, device=device, dtype=dtype)[None, :]
                return img_ids.reshape(h_patches * w_patches, 3)


            def encode_sdxl_prompts(prompts, tok1, te1, tok2, te2, device, dtype):
                ids1 = tok1(prompts, padding="max_length", truncation=True, max_length=tok1.model_max_length, return_tensors="pt").input_ids.to(device)
                ids2 = tok2(prompts, padding="max_length", truncation=True, max_length=tok2.model_max_length, return_tensors="pt").input_ids.to(device)
                out1 = te1(ids1, output_hidden_states=True)
                out2 = te2(ids2, output_hidden_states=True)
                prompt_embeds = torch.cat([out1.hidden_states[-2], out2.hidden_states[-2]], dim=-1).to(dtype=dtype)
                pooled = out2.text_embeds.to(dtype=dtype)
                return prompt_embeds, pooled


            def encode_flux_prompts(prompts, tok_clip, te_clip, tok_t5, te_t5, device, dtype):
                clip_ids = tok_clip(prompts, padding="max_length", truncation=True, max_length=tok_clip.model_max_length, return_tensors="pt").input_ids.to(device)
                t5_ids = tok_t5(prompts, padding="max_length", truncation=True, max_length=256, return_tensors="pt").input_ids.to(device)
                pooled = te_clip(clip_ids).pooler_output.to(dtype=dtype)
                t5_embeds = te_t5(t5_ids).last_hidden_state.to(dtype=dtype)
                return t5_embeds, pooled


            def main():
                parser = argparse.ArgumentParser()
                parser.add_argument("--data-dir", required=True)
                parser.add_argument("--output-dir", default="./out_checkpoint")
                parser.add_argument("--model-id", default="{{p.PretrainedModelId}}")
                parser.add_argument("--arch", choices=["sd15", "sdxl", "flux1"], default="{{archKey}}")
                parser.add_argument("--prediction", choices=["epsilon", "v_prediction", "flow_matching"], default="{{predKey}}")
                parser.add_argument("--resolution", type=int, default={{p.Resolution}})
                parser.add_argument("--batch-size", type=int, default={{p.BatchSize}})
                parser.add_argument("--grad-accum", type=int, default={{p.GradientAccumulation}})
                parser.add_argument("--max-steps", type=int, default={{p.MaxTrainSteps}})
                parser.add_argument("--lr", type=float, default={{lrStr}})
                parser.add_argument("--te-lr", type=float, default={{teLrStr}})
                parser.add_argument("--prior-weight", type=float, default={{priorStr}})
                parser.add_argument("--train-te", action="store_true", default={{(p.TrainTextEncoder ? "True" : "False")}})
                args = parser.parse_args()

                dtype = torch.bfloat16 if "{{p.MixedPrecision}}" == "bf16" else torch.float16
                accelerator = Accelerator(gradient_accumulation_steps=args.grad_accum, mixed_precision="{{p.MixedPrecision}}")

                vae = AutoencoderKL.from_pretrained(args.model_id, subfolder="vae")
                vae.requires_grad_(False)
                vae.to(accelerator.device, dtype=torch.float32)
                vae_shift = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)
                vae_scale = float(getattr(vae.config, "scaling_factor", 0.18215) or 0.18215)

                tokenizer_1 = AutoTokenizer.from_pretrained(args.model_id, subfolder="tokenizer", use_fast=False)
                text_encoder_1 = CLIPTextModel.from_pretrained(args.model_id, subfolder="text_encoder")
                tokenizer_2 = None
                text_encoder_2 = None
                noise_scheduler = None

                if args.arch == "flux1":
                    tokenizer_2 = AutoTokenizer.from_pretrained(args.model_id, subfolder="tokenizer_2")
                    text_encoder_2 = T5EncoderModel.from_pretrained(args.model_id, subfolder="text_encoder_2")
                    backbone = FluxTransformer2DModel.from_pretrained(args.model_id, subfolder="transformer")
                elif args.arch == "sdxl":
                    tokenizer_2 = AutoTokenizer.from_pretrained(args.model_id, subfolder="tokenizer_2", use_fast=False)
                    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(args.model_id, subfolder="text_encoder_2")
                    backbone = UNet2DConditionModel.from_pretrained(args.model_id, subfolder="unet")
                    noise_scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler")
                else:
                    backbone = UNet2DConditionModel.from_pretrained(args.model_id, subfolder="unet")
                    noise_scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler")

                if {{(p.GradientCheckpointing ? "True" : "False")}}:
                    backbone.enable_gradient_checkpointing()

                params = [{"params": backbone.parameters(), "lr": args.lr}]
                if args.train_te and args.arch != "flux1":
                    params.append({"params": text_encoder_1.parameters(), "lr": args.te_lr})
                    if text_encoder_2 is not None:
                        params.append({"params": text_encoder_2.parameters(), "lr": args.te_lr})
                else:
                    text_encoder_1.requires_grad_(False)
                    text_encoder_1.to(accelerator.device, dtype=dtype)
                    if text_encoder_2 is not None:
                        text_encoder_2.requires_grad_(False)
                        text_encoder_2.to(accelerator.device, dtype=dtype)

                optimizer = torch.optim.AdamW(params, weight_decay=1e-2)
                ds = ImageCaptionDataset(args.data_dir, args.resolution, "{{p.InstancePrompt}}")
                dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2)

                if args.train_te and args.arch == "sdxl":
                    backbone, text_encoder_1, text_encoder_2, optimizer, dl = accelerator.prepare(backbone, text_encoder_1, text_encoder_2, optimizer, dl)
                elif args.train_te and args.arch == "sd15":
                    backbone, text_encoder_1, optimizer, dl = accelerator.prepare(backbone, text_encoder_1, optimizer, dl)
                else:
                    backbone, optimizer, dl = accelerator.prepare(backbone, optimizer, dl)

                step = 0
                backbone.train()
                while step < args.max_steps:
                    for batch in dl:
                        with accelerator.accumulate(backbone):
                            latents = vae.encode(batch["pixel_values"].to(accelerator.device, dtype=torch.float32)).latent_dist.sample()
                            latents = ((latents - vae_shift) * vae_scale).to(dtype=dtype)
                            noise = torch.randn_like(latents)
                            bsz = latents.shape[0]

                            if args.arch == "flux1":
                                u = torch.randn(bsz, device=latents.device, dtype=torch.float32)
                                t = torch.sigmoid(u).clamp(1e-4, 1.0 - 1e-4)
                                t_view = t.view(-1, 1, 1, 1)
                                noisy = ((1.0 - t_view) * latents.float() + t_view * noise.float()).to(dtype=dtype)
                                packed_noisy = pack_flux_latents(noisy)
                                t5_embeds, pooled = encode_flux_prompts(batch["prompt"], tokenizer_1, text_encoder_1, tokenizer_2, text_encoder_2, latents.device, dtype)
                                img_ids = prepare_flux_img_ids(latents.shape[2] // 2, latents.shape[3] // 2, latents.device, dtype)
                                txt_ids = torch.zeros(t5_embeds.shape[1], 3, device=latents.device, dtype=dtype)
                                guidance = torch.full((bsz,), 1.0, device=latents.device, dtype=dtype)
                                pred_packed = backbone(
                                    hidden_states=packed_noisy,
                                    timestep=t.to(dtype=dtype),
                                    guidance=guidance,
                                    pooled_projections=pooled,
                                    encoder_hidden_states=t5_embeds,
                                    txt_ids=txt_ids,
                                    img_ids=img_ids,
                                ).sample
                                pred = unpack_flux_latents(pred_packed, latents.shape[2], latents.shape[3], latents.shape[1])
                                target = noise.float() - latents.float()
                            elif args.arch == "sdxl":
                                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device).long()
                                noisy = noise_scheduler.add_noise(latents, noise, timesteps)
                                prompt_embeds, pooled = encode_sdxl_prompts(batch["prompt"], tokenizer_1, text_encoder_1, tokenizer_2, text_encoder_2, latents.device, dtype)
                                time_ids = torch.tensor([[args.resolution, args.resolution, 0, 0, args.resolution, args.resolution]], device=latents.device, dtype=dtype).repeat(bsz, 1)
                                pred = backbone(noisy, timesteps, encoder_hidden_states=prompt_embeds, added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids}).sample
                                target = noise_scheduler.get_velocity(latents, noise, timesteps) if (args.prediction == "v_prediction" or noise_scheduler.config.prediction_type == "v_prediction") else noise
                            else:
                                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device).long()
                                noisy = noise_scheduler.add_noise(latents, noise, timesteps)
                                ids = tokenizer_1(batch["prompt"], padding="max_length", truncation=True, max_length=tokenizer_1.model_max_length, return_tensors="pt").input_ids.to(latents.device)
                                enc_hidden = text_encoder_1(ids)[0].to(dtype=dtype)
                                pred = backbone(noisy, timesteps, encoder_hidden_states=enc_hidden).sample
                                target = noise_scheduler.get_velocity(latents, noise, timesteps) if (args.prediction == "v_prediction" or noise_scheduler.config.prediction_type == "v_prediction") else noise

                            loss = F.mse_loss(pred.float(), target.float(), reduction="mean")
                            accelerator.backward(loss)
                            accelerator.clip_grad_norm_(backbone.parameters(), 1.0)
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)

                        if accelerator.sync_gradients:
                            step += 1
                            if step % 50 == 0 or step == args.max_steps:
                                accelerator.print(f"[DiffusionForge/{args.arch}] step {step}/{args.max_steps} loss={loss.item():.4f}")
                            if step >= args.max_steps:
                                break

                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    out_path = Path(args.output_dir)
                    diffusers_dir = out_path / "{{p.ModelName}}_diffusers"
                    diffusers_dir.mkdir(parents=True, exist_ok=True)
                    unwrapped = accelerator.unwrap_model(backbone)
                    sub = "transformer" if args.arch == "flux1" else "unet"
                    unwrapped.save_pretrained(diffusers_dir / sub)
                    vae.save_pretrained(diffusers_dir / "vae")
                    accelerator.unwrap_model(text_encoder_1).save_pretrained(diffusers_dir / "text_encoder")
                    tokenizer_1.save_pretrained(diffusers_dir / "tokenizer")
                    if text_encoder_2 is not None and tokenizer_2 is not None:
                        accelerator.unwrap_model(text_encoder_2).save_pretrained(diffusers_dir / "text_encoder_2")
                        tokenizer_2.save_pretrained(diffusers_dir / "tokenizer_2")
                    if noise_scheduler is not None:
                        noise_scheduler.save_pretrained(diffusers_dir / "scheduler")

                    backbone_state = {k: v.detach().to("cpu", dtype=dtype).contiguous() for k, v in unwrapped.state_dict().items()}
                    st_path = out_path / "{{p.ModelName}}_backbone.safetensors"
                    save_file(backbone_state, str(st_path), metadata={
                        "modelspec.title": "{{p.ModelName}}",
                        "modelspec.architecture": args.arch,
                        "modelspec.prediction_type": args.prediction,
                        "diffusion_forge.backend": "cuda",
                        "diffusion_forge.key_format": "diffusers",
                    })
                    accelerator.print(f"Saved Diffusers pipeline -> {diffusers_dir} and backbone SafeTensors -> {st_path}")


            if __name__ == "__main__":
                main()
            """;
    }

    private static string BuildCudaLaunchScript(CheckpointTrainProfile p) =>
        $"""
        #!/usr/bin/env bash
        set -euo pipefail
        accelerate launch --mixed_precision={p.MixedPrecision} train_checkpoint_cuda.py \
          --data-dir ./dataset \
          --output-dir "{p.OutputDir}" \
          --resolution {p.Resolution} \
          --batch-size {p.BatchSize} \
          --grad-accum {p.GradientAccumulation} \
          --max-steps {p.MaxTrainSteps}
        """;

    private static string BuildTpuScript(CheckpointTrainProfile p)
    {
        string lrStr = p.LearningRate.ToString("0.###E-0", CultureInfo.InvariantCulture);
        string archKey = ResolveArchKey(p.Architecture);
        string predKey = ResolvePredictionKey(p);

        return $$"""
            #!/usr/bin/env python3
            '''Diffusion Forge — Multi-Chip Cloud TPU (torch_xla PJRT) Full Checkpoint Trainer
            Target Architecture : {{p.Architecture}} (family={{archKey}}, prediction={{predKey}})
            Target Accelerator  : {{p.TpuAcceleratorType}} ({{p.TpuChipCount}} chips)
            Effective Batch     : {{p.EffectiveBatchSize}}
            '''
            import argparse
            from pathlib import Path
            import torch
            import torch.nn.functional as F
            import torch_xla.core.xla_model as xm
            import torch_xla.distributed.xla_multiprocessing as xmp
            from diffusers import AutoencoderKL, DDPMScheduler, FluxTransformer2DModel, UNet2DConditionModel
            from safetensors.torch import save_file
            from transformers import AutoTokenizer, CLIPTextModel, CLIPTextModelWithProjection, T5EncoderModel
            from PIL import Image
            from torchvision import transforms


            def pack_flux_latents(latents: torch.Tensor) -> torch.Tensor:
                b, c, h, w = latents.shape
                return latents.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, (h // 2) * (w // 2), c * 4)


            def unpack_flux_latents(tokens: torch.Tensor, h: int, w: int, c: int) -> torch.Tensor:
                b = tokens.shape[0]
                return tokens.view(b, h // 2, w // 2, c, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w)


            def prepare_flux_img_ids(h_patches: int, w_patches: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
                img_ids = torch.zeros(h_patches, w_patches, 3, device=device, dtype=dtype)
                img_ids[..., 1] = torch.arange(h_patches, device=device, dtype=dtype)[:, None]
                img_ids[..., 2] = torch.arange(w_patches, device=device, dtype=dtype)[None, :]
                return img_ids.reshape(h_patches * w_patches, 3)


            def _train_worker(index, args):
                device = xm.xla_device()
                world_size = max(1, xm.xrt_world_size())

                vae = AutoencoderKL.from_pretrained(args.model_id, subfolder="vae").to(device, dtype=torch.float32)
                vae.requires_grad_(False)
                vae_shift = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)
                vae_scale = float(getattr(vae.config, "scaling_factor", 0.18215) or 0.18215)

                tok1 = AutoTokenizer.from_pretrained(args.model_id, subfolder="tokenizer", use_fast=False)
                te1 = CLIPTextModel.from_pretrained(args.model_id, subfolder="text_encoder").to(device, dtype=torch.bfloat16)
                te1.requires_grad_(False)
                tok2 = None
                te2 = None
                scheduler = None

                if args.arch == "flux1":
                    tok2 = AutoTokenizer.from_pretrained(args.model_id, subfolder="tokenizer_2")
                    te2 = T5EncoderModel.from_pretrained(args.model_id, subfolder="text_encoder_2").to(device, dtype=torch.bfloat16)
                    te2.requires_grad_(False)
                    backbone = FluxTransformer2DModel.from_pretrained(args.model_id, subfolder="transformer").to(device, dtype=torch.bfloat16)
                elif args.arch == "sdxl":
                    tok2 = AutoTokenizer.from_pretrained(args.model_id, subfolder="tokenizer_2", use_fast=False)
                    te2 = CLIPTextModelWithProjection.from_pretrained(args.model_id, subfolder="text_encoder_2").to(device, dtype=torch.bfloat16)
                    te2.requires_grad_(False)
                    backbone = UNet2DConditionModel.from_pretrained(args.model_id, subfolder="unet").to(device, dtype=torch.bfloat16)
                    scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler")
                else:
                    backbone = UNet2DConditionModel.from_pretrained(args.model_id, subfolder="unet").to(device, dtype=torch.bfloat16)
                    scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler")

                optimizer = torch.optim.AdamW(backbone.parameters(), lr=args.lr, weight_decay=1e-2)
                tf = transforms.Compose([
                    transforms.Resize(args.resolution, interpolation=transforms.InterpolationMode.BICUBIC),
                    transforms.CenterCrop(args.resolution),
                    transforms.ToTensor(),
                    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
                ])

                files = sorted([p for p in Path(args.data_dir).rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}])
                if not files:
                    raise RuntimeError(f"No training images found in {args.data_dir}")
                # Strict per-chip sharding so each TPU worker processes disjoint samples
                shard_files = files[index::world_size] or files

                backbone.train()
                cursor = 0
                for step in range(1, args.max_steps + 1):
                    optimizer.zero_grad(set_to_none=True)
                    step_loss = 0.0
                    for _ in range(args.grad_accum):
                        batch_imgs = []
                        batch_prompts = []
                        for _b in range(args.batch_size):
                            img_path = shard_files[cursor % len(shard_files)]
                            cursor += 1
                            cap_path = img_path.with_suffix(".txt")
                            prompt = cap_path.read_text(encoding="utf-8", errors="ignore").strip() if cap_path.exists() else "{{p.InstancePrompt}}"
                            batch_imgs.append(tf(Image.open(img_path).convert("RGB")))
                            batch_prompts.append(prompt)

                        px = torch.stack(batch_imgs, dim=0).to(device, dtype=torch.float32)
                        latents = ((vae.encode(px).latent_dist.sample() - vae_shift) * vae_scale).to(torch.bfloat16)
                        noise = torch.randn_like(latents)
                        bsz = latents.shape[0]

                        if args.arch == "flux1":
                            u = torch.randn(bsz, device=device, dtype=torch.float32)
                            t = torch.sigmoid(u).clamp(1e-4, 1.0 - 1e-4)
                            t_view = t.view(-1, 1, 1, 1)
                            noisy = ((1.0 - t_view) * latents.float() + t_view * noise.float()).to(torch.bfloat16)
                            ids1 = tok1(batch_prompts, padding="max_length", truncation=True, max_length=tok1.model_max_length, return_tensors="pt").input_ids.to(device)
                            ids2 = tok2(batch_prompts, padding="max_length", truncation=True, max_length=256, return_tensors="pt").input_ids.to(device)
                            pooled = te1(ids1).pooler_output.to(torch.bfloat16)
                            t5_embeds = te2(ids2).last_hidden_state.to(torch.bfloat16)
                            img_ids = prepare_flux_img_ids(latents.shape[2] // 2, latents.shape[3] // 2, device, torch.bfloat16)
                            txt_ids = torch.zeros(t5_embeds.shape[1], 3, device=device, dtype=torch.bfloat16)
                            guidance = torch.full((bsz,), 1.0, device=device, dtype=torch.bfloat16)
                            pred_packed = backbone(
                                hidden_states=pack_flux_latents(noisy),
                                timestep=t.to(torch.bfloat16),
                                guidance=guidance,
                                pooled_projections=pooled,
                                encoder_hidden_states=t5_embeds,
                                txt_ids=txt_ids,
                                img_ids=img_ids,
                            ).sample
                            pred = unpack_flux_latents(pred_packed, latents.shape[2], latents.shape[3], latents.shape[1])
                            target = noise.float() - latents.float()
                        elif args.arch == "sdxl":
                            t = torch.randint(0, scheduler.config.num_train_timesteps, (bsz,), device=device).long()
                            noisy = scheduler.add_noise(latents, noise, t)
                            ids1 = tok1(batch_prompts, padding="max_length", truncation=True, max_length=tok1.model_max_length, return_tensors="pt").input_ids.to(device)
                            ids2 = tok2(batch_prompts, padding="max_length", truncation=True, max_length=tok2.model_max_length, return_tensors="pt").input_ids.to(device)
                            out1 = te1(ids1, output_hidden_states=True)
                            out2 = te2(ids2, output_hidden_states=True)
                            enc = torch.cat([out1.hidden_states[-2], out2.hidden_states[-2]], dim=-1).to(torch.bfloat16)
                            pooled = out2.text_embeds.to(torch.bfloat16)
                            time_ids = torch.tensor([[args.resolution, args.resolution, 0, 0, args.resolution, args.resolution]], device=device, dtype=torch.bfloat16).repeat(bsz, 1)
                            pred = backbone(noisy, t, encoder_hidden_states=enc, added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids}).sample
                            target = scheduler.get_velocity(latents, noise, t) if (args.prediction == "v_prediction" or scheduler.config.prediction_type == "v_prediction") else noise
                        else:
                            t = torch.randint(0, scheduler.config.num_train_timesteps, (bsz,), device=device).long()
                            noisy = scheduler.add_noise(latents, noise, t)
                            ids = tok1(batch_prompts, padding="max_length", truncation=True, max_length=tok1.model_max_length, return_tensors="pt").input_ids.to(device)
                            enc = te1(ids)[0].to(torch.bfloat16)
                            pred = backbone(noisy, t, encoder_hidden_states=enc).sample
                            target = scheduler.get_velocity(latents, noise, t) if (args.prediction == "v_prediction" or scheduler.config.prediction_type == "v_prediction") else noise

                        loss = F.mse_loss(pred.float(), target.float()) / float(args.grad_accum)
                        loss.backward()
                        step_loss += float(loss.detach().cpu().item())

                    torch.nn.utils.clip_grad_norm_(backbone.parameters(), 1.0)
                    xm.optimizer_step(optimizer)
                    xm.mark_step()
                    if step % 25 == 0 and xm.is_master_ordinal():
                        xm.master_print(f"[TPU Forge/{args.arch}] step {step}/{args.max_steps} loss={step_loss:.4f}")

                xm.rendezvous("checkpoint_export")
                if xm.is_master_ordinal():
                    out_dir = Path(args.output_dir)
                    diffusers_dir = out_dir / "{{p.ModelName}}_diffusers"
                    diffusers_dir.mkdir(parents=True, exist_ok=True)
                    sub = "transformer" if args.arch == "flux1" else "unet"
                    backbone.to("cpu").save_pretrained(diffusers_dir / sub)
                    vae.to("cpu").save_pretrained(diffusers_dir / "vae")
                    te1.to("cpu").save_pretrained(diffusers_dir / "text_encoder")
                    tok1.save_pretrained(diffusers_dir / "tokenizer")
                    if te2 is not None and tok2 is not None:
                        te2.to("cpu").save_pretrained(diffusers_dir / "text_encoder_2")
                        tok2.save_pretrained(diffusers_dir / "tokenizer_2")
                    if scheduler is not None:
                        scheduler.save_pretrained(diffusers_dir / "scheduler")

                    state = {k: v.detach().to("cpu", dtype=torch.bfloat16).contiguous() for k, v in backbone.state_dict().items()}
                    st_path = out_dir / "{{p.ModelName}}_backbone_tpu.safetensors"
                    save_file(state, str(st_path), metadata={
                        "modelspec.title": "{{p.ModelName}}",
                        "modelspec.architecture": args.arch,
                        "modelspec.prediction_type": args.prediction,
                        "diffusion_forge.backend": "tpu_xla",
                        "diffusion_forge.key_format": "diffusers",
                    })
                    xm.master_print(f"Saved TPU Diffusers bundle -> {diffusers_dir} and backbone SafeTensors -> {st_path}")


            def main():
                parser = argparse.ArgumentParser()
                parser.add_argument("--data-dir", required=True)
                parser.add_argument("--output-dir", default="{{p.OutputDir}}")
                parser.add_argument("--model-id", default="{{p.PretrainedModelId}}")
                parser.add_argument("--arch", choices=["sd15", "sdxl", "flux1"], default="{{archKey}}")
                parser.add_argument("--prediction", choices=["epsilon", "v_prediction", "flow_matching"], default="{{predKey}}")
                parser.add_argument("--resolution", type=int, default={{p.Resolution}})
                parser.add_argument("--batch-size", type=int, default={{p.BatchSize}})
                parser.add_argument("--grad-accum", type=int, default={{p.GradientAccumulation}})
                parser.add_argument("--max-steps", type=int, default={{p.MaxTrainSteps}})
                parser.add_argument("--lr", type=float, default={{lrStr}})
                args = parser.parse_args()
                xmp.spawn(_train_worker, args=(args,))


            if __name__ == "__main__":
                main()
            """;
    }

    private static string BuildTpuProvisionScript(CheckpointTrainProfile p) =>
        $"""
        #!/usr/bin/env bash
        set -euo pipefail
        SPOT_FLAG="{(p.UseSpotTpu ? "--spot" : "")}"
        gcloud compute tpus tpu-vm create "df-{p.ModelName}" \
          --project="{p.GcpProjectId}" \
          --zone="{p.GcpZone}" \
          --accelerator-type="{p.TpuAcceleratorType}" \
          --version="v2-alpha-tpuv6e" \
          $SPOT_FLAG
        """;

    private static string BuildReadme(CheckpointTrainProfile p) =>
        $"""
        # Diffusion Forge — Full Checkpoint Training Plan

        - **Model Name**: `{p.ModelName}`
        - **Architecture**: `{p.Architecture}` (`{p.PretrainedModelId}`)
        - **Prediction Objective**: `{ResolvePredictionKey(p)}`
        - **Compute Target**: `{p.Backend}` (`{p.MixedPrecision}`, effective batch `{p.EffectiveBatchSize}`)
        - **Steps / LR**: `{p.MaxTrainSteps:N0}` steps @ `{p.LearningRate:0.###E-0}`
        """;
}
