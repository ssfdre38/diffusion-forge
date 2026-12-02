using System.Globalization;

namespace DiffusionForge.Core;

/// <summary>
/// Emits complete, self-contained full-checkpoint / DreamBooth fine-tuning pipelines
/// for CUDA (diffusers + accelerate + single-file SafeTensors consolidation) and Cloud TPU v5e/v6e (torch_xla).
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

    private static string BuildCudaScript(CheckpointTrainProfile p)
    {
        string lrStr = p.LearningRate.ToString("0.###E-0", CultureInfo.InvariantCulture);
        string teLrStr = p.TextEncoderLr.ToString("0.###E-0", CultureInfo.InvariantCulture);
        string priorStr = p.PriorLossWeight.ToString("0.##", CultureInfo.InvariantCulture);

        return $$"""
            #!/usr/bin/env python3
            '''Diffusion Forge — Full Checkpoint / DreamBooth Fine-Tuner (CUDA / Diffusers + Accelerate)
            Target Architecture : {{p.Architecture}}
            Base Checkpoint     : {{p.PretrainedModelId}}
            Prediction Mode     : {{p.Prediction}}
            '''
            import argparse
            import os
            from pathlib import Path
            import torch
            import torch.nn.functional as F
            from torch.utils.data import Dataset, DataLoader
            from PIL import Image
            from torchvision import transforms
            from accelerate import Accelerator
            from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
            from safetensors.torch import save_file
            from transformers import AutoTokenizer, CLIPTextModel


            class ImageCaptionDataset(Dataset):
                def __init__(self, data_dir: str, size: int, default_prompt: str):
                    self.root = Path(data_dir)
                    self.images = sorted([
                        p for p in self.root.rglob("*")
                        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
                    ])
                    self.default_prompt = default_prompt
                    self.tf = transforms.Compose([
                        transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR),
                        transforms.CenterCrop(size),
                        transforms.ToTensor(),
                        transforms.Normalize([0.5], [0.5]),
                    ])

                def __len__(self):
                    return len(self.images)

                def __getitem__(self, idx):
                    img_path = self.images[idx]
                    cap_path = img_path.with_suffix(".txt")
                    prompt = cap_path.read_text(encoding="utf-8").strip() if cap_path.exists() else self.default_prompt
                    img = Image.open(img_path).convert("RGB")
                    return {"pixel_values": self.tf(img), "prompt": prompt}


            def main():
                parser = argparse.ArgumentParser()
                parser.add_argument("--data-dir", required=True)
                parser.add_argument("--output-dir", default="./out_checkpoint")
                parser.add_argument("--model-id", default="{{p.PretrainedModelId}}")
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

                tokenizer = AutoTokenizer.from_pretrained(args.model_id, subfolder="tokenizer", use_fast=False)
                text_encoder = CLIPTextModel.from_pretrained(args.model_id, subfolder="text_encoder")
                vae = AutoencoderKL.from_pretrained(args.model_id, subfolder="vae")
                unet = UNet2DConditionModel.from_pretrained(args.model_id, subfolder="unet")
                noise_scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler")

                vae.requires_grad_(False)
                vae.to(accelerator.device, dtype=torch.float32)
                if {{(p.GradientCheckpointing ? "True" : "False")}}:
                    unet.enable_gradient_checkpointing()

                params = [{"params": unet.parameters(), "lr": args.lr}]
                if args.train_te:
                    params.append({"params": text_encoder.parameters(), "lr": args.te_lr})
                else:
                    text_encoder.requires_grad_(False)
                    text_encoder.to(accelerator.device, dtype=dtype)

                optimizer = torch.optim.AdamW(params, weight_decay=1e-2)
                ds = ImageCaptionDataset(args.data_dir, args.resolution, "{{p.InstancePrompt}}")
                dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2)

                if args.train_te:
                    unet, text_encoder, optimizer, dl = accelerator.prepare(unet, text_encoder, optimizer, dl)
                else:
                    unet, optimizer, dl = accelerator.prepare(unet, optimizer, dl)

                step = 0
                unet.train()
                while step < args.max_steps:
                    for batch in dl:
                        with accelerator.accumulate(unet):
                            latents = vae.encode(batch["pixel_values"].to(torch.float32)).latent_dist.sample()
                            latents = (latents * vae.config.scaling_factor).to(dtype=dtype)
                            noise = torch.randn_like(latents)
                            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=latents.device).long()
                            noisy = noise_scheduler.add_noise(latents, noise, timesteps)
                            tokens = tokenizer(batch["prompt"], padding="max_length", truncation=True, max_length=tokenizer.model_max_length, return_tensors="pt").input_ids.to(latents.device)
                            enc_hidden = text_encoder(tokens)[0].to(dtype=dtype)
                            pred = unet(noisy, timesteps, encoder_hidden_states=enc_hidden).sample
                            target = noise_scheduler.get_velocity(latents, noise, timesteps) if noise_scheduler.config.prediction_type == "v_prediction" else noise
                            loss = F.mse_loss(pred.float(), target.float(), reduction="mean")
                            accelerator.backward(loss)
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)
                        if accelerator.sync_gradients:
                            step += 1
                            if step % 50 == 0 or step == args.max_steps:
                                accelerator.print(f"[DiffusionForge] step {step}/{args.max_steps} loss={loss.item():.4f}")
                            if step >= args.max_steps:
                                break

                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    out_path = Path(args.output_dir)
                    out_path.mkdir(parents=True, exist_ok=True)
                    unwrapped_unet = accelerator.unwrap_model(unet)
                    merged_state = {f"model.diffusion_model.{k}": v.detach().to("cpu", dtype=dtype).contiguous() for k, v in unwrapped_unet.state_dict().items()}
                    for k, v in vae.state_dict().items():
                        merged_state[f"first_stage_model.{k}"] = v.detach().to("cpu", dtype=torch.float32).contiguous()
                    save_file(merged_state, str(out_path / "{{p.ModelName}}.safetensors"), metadata={"modelspec.title": "{{p.ModelName}}", "diffusion_forge.backend": "cuda"})
                    accelerator.print(f"Consolidated full checkpoint saved to {out_path / '{{p.ModelName}}.safetensors'}")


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
        return $$"""
            #!/usr/bin/env python3
            '''Diffusion Forge — Multi-Chip Cloud TPU (torch_xla PJRT SPMD) Full Checkpoint Trainer
            Target Accelerator : {{p.TpuAcceleratorType}} ({{p.TpuChipCount}} chips)
            Effective Batch    : {{p.EffectiveBatchSize}}
            '''
            import argparse
            from pathlib import Path
            import torch
            import torch.nn.functional as F
            import torch_xla.core.xla_model as xm
            import torch_xla.distributed.xla_multiprocessing as xmp
            from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
            from safetensors.torch import save_file
            from transformers import AutoTokenizer, CLIPTextModel
            from PIL import Image
            from torchvision import transforms


            def _train_worker(index, args):
                device = xm.xla_device()
                tokenizer = AutoTokenizer.from_pretrained(args.model_id, subfolder="tokenizer", use_fast=False)
                text_encoder = CLIPTextModel.from_pretrained(args.model_id, subfolder="text_encoder").to(device, dtype=torch.bfloat16)
                vae = AutoencoderKL.from_pretrained(args.model_id, subfolder="vae").to(device, dtype=torch.float32)
                unet = UNet2DConditionModel.from_pretrained(args.model_id, subfolder="unet").to(device, dtype=torch.bfloat16)
                scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler")

                vae.requires_grad_(False)
                text_encoder.requires_grad_(False)
                optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr, weight_decay=1e-2)

                tf = transforms.Compose([
                    transforms.Resize(args.resolution),
                    transforms.CenterCrop(args.resolution),
                    transforms.ToTensor(),
                    transforms.Normalize([0.5], [0.5]),
                ])
                files = sorted([p for p in Path(args.data_dir).rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}])
                if not files:
                    raise RuntimeError(f"No training images found in {args.data_dir}")

                unet.train()
                for step in range(1, args.max_steps + 1):
                    img_path = files[(step + index) % len(files)]
                    cap_path = img_path.with_suffix(".txt")
                    prompt = cap_path.read_text(encoding="utf-8").strip() if cap_path.exists() else "{{p.InstancePrompt}}"
                    px = tf(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device, dtype=torch.float32)
                    latents = (vae.encode(px).latent_dist.sample() * vae.config.scaling_factor).to(torch.bfloat16)
                    noise = torch.randn_like(latents)
                    t = torch.randint(0, scheduler.config.num_train_timesteps, (1,), device=device).long()
                    noisy = scheduler.add_noise(latents, noise, t)
                    ids = tokenizer([prompt], padding="max_length", truncation=True, max_length=tokenizer.model_max_length, return_tensors="pt").input_ids.to(device)
                    enc = text_encoder(ids)[0].to(torch.bfloat16)
                    pred = unet(noisy, t, encoder_hidden_states=enc).sample
                    loss = F.mse_loss(pred.float(), noise.float())
                    loss.backward()
                    xm.optimizer_step(optimizer)
                    optimizer.zero_grad(set_to_none=True)
                    xm.mark_step()
                    if step % 25 == 0 and xm.is_master_ordinal():
                        xm.master_print(f"[TPU Forge] step {step}/{args.max_steps} loss={loss.item():.4f}")

                xm.rendezvous("checkpoint_export")
                if xm.is_master_ordinal():
                    out_dir = Path(args.output_dir)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    state = {f"model.diffusion_model.{k}": v.detach().to("cpu", dtype=torch.bfloat16).contiguous() for k, v in unet.state_dict().items()}
                    save_file(state, str(out_dir / "{{p.ModelName}}_unet_tpu.safetensors"), metadata={"modelspec.title": "{{p.ModelName}}", "diffusion_forge.backend": "tpu_xla"})
                    xm.master_print(f"Saved TPU checkpoint to {out_dir / '{{p.ModelName}}_unet_tpu.safetensors'}")


            def main():
                parser = argparse.ArgumentParser()
                parser.add_argument("--data-dir", required=True)
                parser.add_argument("--output-dir", default="{{p.OutputDir}}")
                parser.add_argument("--model-id", default="{{p.PretrainedModelId}}")
                parser.add_argument("--resolution", type=int, default={{p.Resolution}})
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
        - **Compute Target**: `{p.Backend}` (`{p.MixedPrecision}`, effective batch `{p.EffectiveBatchSize}`)
        - **Steps / LR**: `{p.MaxTrainSteps:N0}` steps @ `{p.LearningRate:0.###E-0}`
        """;
}
