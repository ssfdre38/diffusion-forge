using System.Buffers.Binary;
using System.Net;
using System.Text;
using System.Text.Json;
using DiffusionForge.Core;

namespace DiffusionForge.Tests;

public static class TestRunner
{
    private static int _passed;
    private static int _failed;

    public static int Main()
    {
        string tempRoot = Path.Combine(Path.GetTempPath(), $"diffusion_forge_tests_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempRoot);

        try
        {
            Test("ScalarMathFp16Bf16Q8AndSlerpAccuracy", TestScalarMath);
            Test("CheckpointInspectorClassifiesArchComponentsAndEma", () => TestInspector(tempRoot));
            Test("BuilderPrunesEmaCastsBf16AndKeepsVaeFp32", () => TestPruneCastAndVaeGuard(tempRoot));
            Test("BuilderSwapsExternalVaeCleanly", () => TestVaeSwap(tempRoot));
            Test("BuilderBlockWeightedLinearAndSlerpMerge", () => TestBlockMerge(tempRoot));
            Test("BuilderBakesMultipleLorasExactMatrixMath", () => TestMultiLoraBake(tempRoot));
            Test("NativeGgufV3ExportAndInspectorRoundTrip", () => TestGgufExportAndRoundTrip(tempRoot));
            Test("GgufExporterStreamingPrecisionGuardsAndHavenDit", () => TestGgufPrecisionGuardsAndHavenDit(tempRoot));
            Test("TrainingPipelineEmitterCudaAndCloudTpu", () => TestEmitter(tempRoot));
            Test("TrainingPipelineEmitterFixesSdxlFluxAndTpuSharding", () => TestEmitterArchFixes(tempRoot));
            Test("HavenDiffusionClientProbeAndSmokeRenderMocked", () => TestHavenClientAsync().GetAwaiter().GetResult());
            Test("DatasetFoundryProbesDedupeAndTarShards", () => TestDatasetFoundryAsync(tempRoot).GetAwaiter().GetResult());
            Test("VisionShardCaptionerHavenMockAndRefusalGuard", () => TestVisionCaptionerAsync(tempRoot).GetAwaiter().GetResult());
            Test("DitBlueprintPresetsParameterFlopAndStageMath", TestDitBlueprintPresets);
            Test("DitBlueprintFormatReportDecimalFormatting", TestDitBlueprintFormatting);
            Test("ScratchDitEmitterCudaAndTpuCompleteBundles", () => TestScratchDitEmitter(tempRoot));
        }
        finally
        {
            try { Directory.Delete(tempRoot, recursive: true); } catch { }
        }

        Console.WriteLine($"\nDiffusion Forge Tests Complete: {_passed} passed, {_failed} failed.");
        return _failed == 0 ? 0 : 1;
    }

    private static void Test(string name, Action body)
    {
        try
        {
            body();
            _passed++;
            Console.WriteLine($"  [PASS] {name}");
        }
        catch (Exception ex)
        {
            _failed++;
            Console.Error.WriteLine($"  [FAIL] {name}: {ex}");
        }
    }

    private static void Assert(bool cond, string msg)
    {
        if (!cond) throw new Exception($"Assertion failed: {msg}");
    }

    private static void TestScalarMath()
    {
        float[] src = [1.25f, -0.5f, 3.75f, 0.0f, -2.125f, 0.0625f, 4.0f, -1.5f];

        byte[] bf = ScalarMath.EncodeFromFloat32(src, "BF16");
        float[] decodedBf = ScalarMath.DecodeToFloat32(bf, "BF16");
        for (int i = 0; i < src.Length; i++) Assert(MathF.Abs(src[i] - decodedBf[i]) < 0.05f, $"BF16 mismatch at {i}");

        byte[] f16 = ScalarMath.EncodeFromFloat32(src, "F16");
        float[] decodedF16 = ScalarMath.DecodeToFloat32(f16, "F16");
        for (int i = 0; i < src.Length; i++) Assert(MathF.Abs(src[i] - decodedF16[i]) < 0.01f, $"F16 mismatch at {i}");

        float[] qSrc = Enumerable.Range(0, 64).Select(i => (i - 32) * 0.1f).ToArray();
        byte[] q8 = ScalarMath.QuantizeQ8_0(qSrc);
        Assert(q8.Length == 2 * ScalarMath.Q8BlockBytes, $"Expected 68 bytes for 64 floats Q8_0, got {q8.Length}");
        float[] dq8 = ScalarMath.DequantizeQ8_0(q8, qSrc.Length);
        for (int i = 0; i < qSrc.Length; i++) Assert(MathF.Abs(qSrc[i] - dq8[i]) < 0.06f, $"Q8_0 quant error too high at {i}");

        float[] a = [1f, 0f, 0f, 0f];
        float[] b = [0f, 1f, 0f, 0f];
        float[] slerpMid = ScalarMath.BlendVectors(a, b, 0.5, MergeMethod.Slerp);
        double norm = Math.Sqrt(slerpMid.Sum(x => (double)x * x));
        Assert(Math.Abs(norm - 1.0) < 0.01, $"Expected SLERP unit-norm midpoint ~1.0, got {norm}");
    }

    private static void TestInspector(string root)
    {
        string path = Path.Combine(root, "sdxl_sample.safetensors");
        WriteSyntheticSafeTensors(path, new()
        {
            ["model.diffusion_model.input_blocks.0.0.weight"] = ("F32", [320, 4], Enumerable.Repeat(0.25f, 320 * 4).ToArray()),
            ["conditioner.embedders.1.model.ln_final.weight"] = ("F32", [1280], Enumerable.Repeat(1.0f, 1280).ToArray()),
            ["first_stage_model.decoder.conv_out.weight"] = ("F32", [3, 4], Enumerable.Repeat(0.5f, 12).ToArray()),
            ["model_ema.decay"] = ("F32", [1], [0.9999f])
        });

        var rep = CheckpointInspector.Inspect(path);
        Assert(rep.Format == ContainerFormat.SafeTensors, "Format mismatch");
        Assert(rep.DetectedArchitecture == DiffusionArch.Sdxl, $"Expected Sdxl arch, got {rep.DetectedArchitecture}");
        Assert(rep.HasBackbone && rep.HasVae && rep.HasTextEncoder && rep.HasEmaWeights, "Expected all component flags set");
        Assert(rep.Warnings.Any(w => w.Contains("EMA")), "Expected EMA warning");
    }

    private static void TestPruneCastAndVaeGuard(string root)
    {
        string inPath = Path.Combine(root, "fp32_with_ema.safetensors");
        string outPath = Path.Combine(root, "forged_bf16.safetensors");

        WriteSyntheticSafeTensors(inPath, new()
        {
            ["model.diffusion_model.middle_block.0.weight"] = ("F32", [4, 4], Enumerable.Range(0, 16).Select(i => (float)i).ToArray()),
            ["first_stage_model.encoder.conv_in.weight"] = ("F32", [4, 4], Enumerable.Range(0, 16).Select(i => i * 0.5f).ToArray()),
            ["model_ema.shadow"] = ("F32", [4, 4], new float[16])
        });

        var summary = CheckpointBuilder.Forge(new CheckpointForgeRecipe
        {
            PrimaryCheckpointPath = inPath,
            OutputPath = outPath,
            PruneEmaWeights = true,
            KeepVaeFp32 = true,
            TargetPrecision = ScalarPrecision.Bf16,
            CheckpointName = "AshForgedV1"
        });

        Assert(summary.PrunedEmaTensors == 1, $"Expected 1 EMA pruned, got {summary.PrunedEmaTensors}");
        Assert(summary.WrittenTensors == 2, $"Expected 2 written tensors, got {summary.WrittenTensors}");

        var rep = CheckpointInspector.Inspect(outPath);
        Assert(!rep.HasEmaWeights, "Forged file must not contain EMA weights");
        Assert(rep.Tensors.Single(t => t.Name.StartsWith("model.diffusion_model")).Dtype == "BF16", "Backbone should be cast to BF16");
        Assert(rep.Tensors.Single(t => t.Name.StartsWith("first_stage_model")).Dtype == "F32", "VAE must stay FP32 when KeepVaeFp32=true");
        Assert(rep.Metadata["modelspec.title"] == "AshForgedV1", "Metadata title missing");
    }

    private static void TestVaeSwap(string root)
    {
        string ckpt = Path.Combine(root, "base_bad_vae.safetensors");
        string newVae = Path.Combine(root, "good_vae.safetensors");
        string outPath = Path.Combine(root, "swapped.safetensors");

        WriteSyntheticSafeTensors(ckpt, new()
        {
            ["model.diffusion_model.input_blocks.0.weight"] = ("F16", [2, 2], [1f, 2f, 3f, 4f]),
            ["first_stage_model.decoder.weight"] = ("F16", [2, 2], [0f, 0f, 0f, 0f])
        });
        WriteSyntheticSafeTensors(newVae, new()
        {
            ["vae.decoder.weight"] = ("F32", [2, 2], [9f, 8f, 7f, 6f])
        });

        var summary = CheckpointBuilder.Forge(new CheckpointForgeRecipe
        {
            PrimaryCheckpointPath = ckpt,
            OutputPath = outPath,
            SwapVaePath = newVae,
            TargetPrecision = ScalarPrecision.Fp16,
            KeepVaeFp32 = true
        });

        Assert(summary.SwappedVaeTensors == 1, $"Expected 1 swapped VAE tensor, got {summary.SwappedVaeTensors}");
        var rep = CheckpointInspector.Inspect(outPath);
        var vaeTensor = rep.Tensors.Single(t => t.Name == "first_stage_model.decoder.weight");
        float[] vals = ReadTensorFloat32(outPath, rep, vaeTensor);
        Assert(MathF.Abs(vals[0] - 9f) < 0.001f && MathF.Abs(vals[3] - 6f) < 0.001f, "Swapped VAE values mismatch");
    }

    private static void TestBlockMerge(string root)
    {
        string modelA = Path.Combine(root, "merge_a.safetensors");
        string modelB = Path.Combine(root, "merge_b.safetensors");
        string outPath = Path.Combine(root, "merged.safetensors");

        WriteSyntheticSafeTensors(modelA, new()
        {
            ["model.diffusion_model.input_blocks.0.weight"] = ("F32", [2, 2], [0f, 0f, 0f, 0f]),
            ["model.diffusion_model.output_blocks.0.weight"] = ("F32", [2, 2], [0f, 0f, 0f, 0f])
        });
        WriteSyntheticSafeTensors(modelB, new()
        {
            ["model.diffusion_model.input_blocks.0.weight"] = ("F32", [2, 2], [10f, 10f, 10f, 10f]),
            ["model.diffusion_model.output_blocks.0.weight"] = ("F32", [2, 2], [10f, 10f, 10f, 10f])
        });

        var summary = CheckpointBuilder.Forge(new CheckpointForgeRecipe
        {
            PrimaryCheckpointPath = modelA,
            SecondaryCheckpointPath = modelB,
            OutputPath = outPath,
            TargetPrecision = ScalarPrecision.Fp32,
            MergeWeights = new BlockWeightProfile
            {
                InputBlocksAlpha = 0.2,
                OutputBlocksAlpha = 0.8,
                Method = MergeMethod.LinearWeightedSum
            }
        });

        Assert(summary.MergedTensors == 2, $"Expected 2 merged tensors, got {summary.MergedTensors}");
        var rep = CheckpointInspector.Inspect(outPath);
        float[] inW = ReadTensorFloat32(outPath, rep, rep.Tensors.Single(t => t.Name.Contains("input_blocks")));
        float[] outW = ReadTensorFloat32(outPath, rep, rep.Tensors.Single(t => t.Name.Contains("output_blocks")));
        Assert(MathF.Abs(inW[0] - 2.0f) < 0.001f, $"Expected InputBlocks alpha 0.2 -> 2.0, got {inW[0]}");
        Assert(MathF.Abs(outW[0] - 8.0f) < 0.001f, $"Expected OutputBlocks alpha 0.8 -> 8.0, got {outW[0]}");
    }

    private static void TestMultiLoraBake(string root)
    {
        string basePath = Path.Combine(root, "bake_base.safetensors");
        string lora1Path = Path.Combine(root, "lora1.safetensors");
        string lora2Path = Path.Combine(root, "lora2.safetensors");
        string outPath = Path.Combine(root, "baked_out.safetensors");

        // W = [[1, 2], [3, 4]]
        WriteSyntheticSafeTensors(basePath, new()
        {
            ["model.diffusion_model.down_blocks.0.attentions.0.proj_in.weight"] = ("F32", [2, 2], [1f, 2f, 3f, 4f])
        });

        // LoRA1 (Kohya naming): rank 1, alpha=2 => eff scale = strength(0.5) * (2/1) = 1.0
        // Down = [[1, 2]], Up = [[3], [4]] => Up @ Down = [[3, 6], [4, 8]]
        WriteSyntheticSafeTensors(lora1Path, new()
        {
            ["lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight"] = ("F32", [1, 2], [1f, 2f]),
            ["lora_unet_down_blocks_0_attentions_0_proj_in.lora_up.weight"] = ("F32", [2, 1], [3f, 4f]),
            ["lora_unet_down_blocks_0_attentions_0_proj_in.alpha"] = ("F32", [1], [2f])
        });

        // LoRA2 (PEFT naming): rank 1, default alpha=1, strength=1.0 => scale = 1.0
        // A = [[1, 0]], B = [[1], [1]] => B @ A = [[1, 0], [1, 0]]
        WriteSyntheticSafeTensors(lora2Path, new()
        {
            ["base_model.model.down_blocks.0.attentions.0.proj_in.lora_A.default.weight"] = ("F32", [1, 2], [1f, 0f]),
            ["base_model.model.down_blocks.0.attentions.0.proj_in.lora_B.default.weight"] = ("F32", [2, 1], [1f, 1f])
        });

        var summary = CheckpointBuilder.Forge(new CheckpointForgeRecipe
        {
            PrimaryCheckpointPath = basePath,
            OutputPath = outPath,
            TargetPrecision = ScalarPrecision.Fp32,
            LorasToBake =
            [
                new LoraBakeSpec { LoraPath = lora1Path, Strength = 0.5 },
                new LoraBakeSpec { LoraPath = lora2Path, Strength = 1.0 }
            ]
        });

        Assert(summary.BakedLoraTargets == 1, $"Expected 1 base matrix updated, got {summary.BakedLoraTargets}");
        var rep = CheckpointInspector.Inspect(outPath);
        float[] baked = ReadTensorFloat32(outPath, rep, rep.Tensors[0]);
        // Expected: [[1+3+1, 2+6+0], [3+4+1, 4+8+0]] = [5, 8, 8, 12]
        Assert(MathF.Abs(baked[0] - 5f) < 0.001f && MathF.Abs(baked[1] - 8f) < 0.001f &&
               MathF.Abs(baked[2] - 8f) < 0.001f && MathF.Abs(baked[3] - 12f) < 0.001f,
               $"Baked matrix mismatch: [{string.Join(", ", baked)}]");
    }

    private static void TestGgufExportAndRoundTrip(string root)
    {
        string inPath = Path.Combine(root, "for_gguf.safetensors");
        string ggufPath = Path.Combine(root, "model_q8.gguf");

        float[] matrix = Enumerable.Range(0, 64).Select(i => (i - 32) * 0.25f).ToArray();
        WriteSyntheticSafeTensors(inPath, new()
        {
            ["model.diffusion_model.double_blocks.0.img_attn.qkv.weight"] = ("F32", [2, 32], matrix),
            ["model.diffusion_model.double_blocks.0.img_attn.norm.scale"] = ("F32", [32], Enumerable.Repeat(1.0f, 32).ToArray())
        });

        var summary = GgufDiffusionExporter.Export(new GgufExportOptions
        {
            InputSafeTensorsPath = inPath,
            OutputGgufPath = ggufPath,
            QuantType = GgufQuantType.Q8_0,
            KeepOneDimTensorsFloat = true
        });

        Assert(summary.ExportedTensors == 2 && summary.QuantizedTensors == 1,
            $"Expected 2 exported and 1 Q8_0 quantized tensor, got {summary.ExportedTensors}/{summary.QuantizedTensors}");

        var rep = CheckpointInspector.Inspect(ggufPath);
        Assert(rep.Format == ContainerFormat.Gguf && rep.FormatVersion == 3, "Expected GGUF v3 format");
        Assert(rep.DetectedArchitecture == DiffusionArch.Flux1, $"Expected Flux1 arch, got {rep.DetectedArchitecture}");
        Assert(rep.Tensors.Single(t => t.Name.Contains("qkv.weight")).Dtype == "Q8_0", "2D weight should be Q8_0");
        Assert(rep.Tensors.Single(t => t.Name.Contains("norm.scale")).Dtype == "F16", "1D norm should stay F16");
    }

    private static void TestEmitter(string root)
    {
        var cudaBundle = TrainingPipelineEmitter.Emit(
            TrainingPipelineEmitter.CreateDefaultProfile(DiffusionArch.Sdxl, ComputeTarget.CudaDiffusers, "ash_sdxl"),
            Path.Combine(root, "emit_cuda"));
        Assert(File.Exists(Path.Combine(cudaBundle.OutputDirectory, "train_checkpoint_cuda.py")), "Missing CUDA script");
        Assert(cudaBundle.Files["train_checkpoint_cuda.py"].Contains("UNet2DConditionModel"), "Missing UNet trainer logic");

        var tpuBundle = TrainingPipelineEmitter.Emit(
            TrainingPipelineEmitter.CreateDefaultProfile(DiffusionArch.Sd15, ComputeTarget.CloudTpuXla, "ash_tpu"),
            Path.Combine(root, "emit_tpu"));
        Assert(File.Exists(Path.Combine(tpuBundle.OutputDirectory, "train_checkpoint_tpu.py")), "Missing TPU script");
        Assert(tpuBundle.Files["train_checkpoint_tpu.py"].Contains("torch_xla"), "Missing torch_xla import");
    }

    private static async Task TestHavenClientAsync()
    {
        var handler = new MockHttpHandler(req =>
        {
            if (req.RequestUri!.AbsolutePath == "/v1/models")
                return """{"data":[{"id":"AshForged-Q8_0.gguf"}]}""";
            byte[] fakePng = [137, 80, 78, 71, 13, 10, 26, 10];
            return $$"""{"data":[{"b64_json":"{{Convert.ToBase64String(fakePng)}}"}]}""";
        });

        var t = await HavenDiffusionClient.ProbeAsync("http://127.0.0.1:1234", httpHandler: handler);
        Assert(t.IsReachable && t.ActiveModel == "AshForged-Q8_0.gguf", "Haven telemetry failed");

        byte[] img = await HavenDiffusionClient.SmokeRenderAsync("http://127.0.0.1:1234", "cyber forge", httpHandler: handler);
        Assert(img.Length == 8 && img[0] == 137, "Smoke render bytes mismatch");
    }

    private static void TestGgufPrecisionGuardsAndHavenDit(string root)
    {
        string inPath = Path.Combine(root, "haven_dit_sample.safetensors");
        string ggufPath = Path.Combine(root, "haven_dit_q8.gguf");

        float[] mat64 = Enumerable.Range(0, 64).Select(i => (i - 32) * 0.1f).ToArray();
        WriteSyntheticSafeTensors(inPath, new()
        {
            ["patch_embed.weight"] = ("F32", [2, 32], mat64),
            ["t_embedder.mlp.0.weight"] = ("F32", [2, 32], mat64),
            ["blocks.0.self_attn.q_proj.weight"] = ("F32", [2, 32], mat64),
            ["final_layer.linear.weight"] = ("F32", [2, 32], mat64)
        });

        var stRep = CheckpointInspector.Inspect(inPath);
        Assert(stRep.DetectedArchitecture == DiffusionArch.HavenDit, $"Expected HavenDit arch, got {stRep.DetectedArchitecture}");
        Assert(stRep.DetectedPrediction == PredictionType.FlowMatching, $"Expected FlowMatching prediction, got {stRep.DetectedPrediction}");
        Assert(stRep.Tensors.All(t => t.Component == ComponentKind.Backbone), "All HavenDiT weights should classify as Backbone");

        var summary = GgufDiffusionExporter.Export(new GgufExportOptions
        {
            InputSafeTensorsPath = inPath,
            OutputGgufPath = ggufPath,
            QuantType = GgufQuantType.Q8_0,
            KeepOneDimTensorsFloat = true
        });

        Assert(summary.ArchTag == "haven_dit", $"Expected haven_dit GGUF tag, got {summary.ArchTag}");
        Assert(summary.ExportedTensors == 4 && summary.QuantizedTensors == 1,
            $"Only blocks.0.self_attn.q_proj.weight should quantize to Q8_0, got {summary.QuantizedTensors}/4");

        var gRep = CheckpointInspector.Inspect(ggufPath);
        Assert(gRep.DetectedArchitecture == DiffusionArch.HavenDit, $"Expected HavenDit after GGUF round-trip, got {gRep.DetectedArchitecture}");
        Assert(gRep.Tensors.Single(t => t.Name == "blocks.0.self_attn.q_proj.weight").Dtype == "Q8_0", "Attention projection should be Q8_0");
        Assert(gRep.Tensors.Single(t => t.Name == "patch_embed.weight").Dtype == "F16", "patch_embed must stay F16");
        Assert(gRep.Tensors.Single(t => t.Name == "t_embedder.mlp.0.weight").Dtype == "F16", "t_embedder must stay F16");
        Assert(gRep.Tensors.Single(t => t.Name == "final_layer.linear.weight").Dtype == "F16", "final_layer must stay F16");
    }

    private static void TestEmitterArchFixes(string root)
    {
        var sdxlCuda = TrainingPipelineEmitter.Emit(
            TrainingPipelineEmitter.CreateDefaultProfile(DiffusionArch.Sdxl, ComputeTarget.CudaDiffusers, "test_sdxl"),
            Path.Combine(root, "fix_sdxl_cuda"));
        string sdxlPy = sdxlCuda.Files["train_checkpoint_cuda.py"];
        Assert(sdxlPy.Contains("CLIPTextModelWithProjection") && sdxlPy.Contains("added_cond_kwargs"),
            "SDXL CUDA script must wire dual text encoder + added_cond_kwargs");
        Assert(!sdxlPy.Contains("model.diffusion_model.{k}"),
            "Diffusers export must not fabricate mismatched LDM prefixes");

        var fluxTpu = TrainingPipelineEmitter.Emit(
            TrainingPipelineEmitter.CreateDefaultProfile(DiffusionArch.Flux1, ComputeTarget.CloudTpuXla, "test_flux"),
            Path.Combine(root, "fix_flux_tpu"));
        string fluxPy = fluxTpu.Files["train_checkpoint_tpu.py"];
        Assert(fluxPy.Contains("FluxTransformer2DModel") && fluxPy.Contains("pack_flux_latents") && fluxPy.Contains("noise.float() - latents.float()"),
            "FLUX.1 TPU script must use FluxTransformer2DModel + Rectified Flow velocity target");
        Assert(fluxPy.Contains("files[index::world_size]") && fluxPy.Contains("args.grad_accum"),
            "TPU script must shard disjoint files per chip and support batching/grad_accum");
    }

    private static async Task TestDatasetFoundryAsync(string root)
    {
        string rawDir = Path.Combine(root, "raw_ds");
        string shardsDir = Path.Combine(root, "shards_ds");
        Directory.CreateDirectory(rawDir);

        byte[] goodPng = BuildMinimalPng(512, 512, includeIend: true, tagByte: 1);
        byte[] goodPngDup = BuildMinimalPng(512, 512, includeIend: true, tagByte: 1); // exact SHA-256 dupe
        byte[] widePng = BuildMinimalPng(768, 512, includeIend: true, tagByte: 2);
        byte[] lowResPng = BuildMinimalPng(128, 128, includeIend: true, tagByte: 3);
        byte[] truncPng = BuildMinimalPng(512, 512, includeIend: false, tagByte: 4);
        byte[] gifBytes = Encoding.ASCII.GetBytes("GIF89a\x01\x00\x01\x00\x00\x00\x00;");

        File.WriteAllBytes(Path.Combine(rawDir, "a_square.png"), goodPng);
        File.WriteAllText(Path.Combine(rawDir, "a_square.txt"), "a glowing cobalt turbine");
        File.WriteAllBytes(Path.Combine(rawDir, "b_dupe.png"), goodPngDup);
        File.WriteAllBytes(Path.Combine(rawDir, "c_wide.png"), widePng);
        File.WriteAllText(Path.Combine(rawDir, "c_wide.txt"), "panoramic mountain forge");
        File.WriteAllBytes(Path.Combine(rawDir, "d_tiny.png"), lowResPng);
        File.WriteAllBytes(Path.Combine(rawDir, "e_corrupt.png"), truncPng);
        File.WriteAllBytes(Path.Combine(rawDir, "f_anim.gif"), gifBytes);

        var summary = await DatasetFoundry.CurateAndShardAsync(new DatasetFoundryOptions
        {
            InputDirectory = rawDir,
            OutputShardsDirectory = shardsDir,
            TargetResolution = 512,
            MinShortSide = 256,
            SamplesPerShard = 10,
            DeduplicateSha256 = true
        });

        Assert(summary.TotalFilesScanned == 6, $"Expected 6 scanned, got {summary.TotalFilesScanned}");
        Assert(summary.KeptSamples == 2, $"Expected 2 kept samples, got {summary.KeptSamples}");
        Assert(summary.CaptionedSamples == 2, $"Expected 2 captioned, got {summary.CaptionedSamples}");
        Assert(summary.RejectedDuplicates == 1, $"Expected 1 duplicate rejected, got {summary.RejectedDuplicates}");
        Assert(summary.RejectedLowRes == 1, $"Expected 1 low-res rejected, got {summary.RejectedLowRes}");
        Assert(summary.RejectedCorrupt == 1, $"Expected 1 truncated PNG rejected, got {summary.RejectedCorrupt}");
        Assert(summary.RejectedAnimatedOrUnsupported == 1, $"Expected 1 GIF rejected, got {summary.RejectedAnimatedOrUnsupported}");
        Assert(File.Exists(summary.ManifestPath), "Missing dataset_manifest.json");
        Assert(summary.Shards.Count == 1, $"Expected 1 shard, got {summary.Shards.Count}");

        var entries = PosixTarWriter.ReadAllEntries(Path.Combine(shardsDir, summary.Shards[0].FileName));
        Assert(entries.Count == 6, $"Expected 6 tar entries (2 samples x [img,txt,json]), got {entries.Count}");
        Assert(entries.Any(e => e.Name.EndsWith(".txt") && Encoding.UTF8.GetString(e.Data).Contains("cobalt turbine")),
            "Caption entry missing from POSIX tar shard");
    }

    private static async Task TestVisionCaptionerAsync(string root)
    {
        string capDir = Path.Combine(root, "cap_ds");
        Directory.CreateDirectory(capDir);
        string img1 = Path.Combine(capDir, "01_scene.png");
        string img2 = Path.Combine(capDir, "02_refusal.png");
        File.WriteAllBytes(img1, BuildMinimalPng(512, 512, true, 11));
        File.WriteAllBytes(img2, BuildMinimalPng(512, 512, true, 22));

        int callCount = 0;
        var handler = new MockHttpHandler(req =>
        {
            string path = req.RequestUri!.AbsolutePath;
            if (path == "/health") return """{"status":"ok","vision":true}""";
            if (path == "/v1/models") return """{"data":[{"id":"plain-text-llm"},{"id":"gemma4.5-e4b-iq4xs-mmproj.gguf"}]}""";
            callCount++;
            string reply = callCount == 1
                ? "<|channel>thought\nchecking image<channel|>Here is the caption: \"A sleek obsidian workshop lit by cyan LEDs.\""
                : "I'm sorry, I cannot assist with describing this image.";
            return JsonSerializer.Serialize(new { choices = new[] { new { message = new { content = reply } } } });
        });

        var (visionConfirmed, models) = await VisionShardCaptioner.DiscoverVisionModelsAsync("http://127.0.0.1:11436", httpHandler: handler);
        Assert(visionConfirmed, "Expected /health vision=true confirmed");
        Assert(models.Count == 2 && models[0].Contains("mmproj"), $"Expected mmproj ranked first, got {string.Join(',', models)}");

        var opts = new VisionCaptionOptions { EndpointUrl = "http://127.0.0.1:11436", ModelName = "auto", Concurrency = 1 };
        var batch = await VisionShardCaptioner.CaptionDirectoryAsync(capDir, opts, httpHandler: handler);
        Assert(batch.Captioned == 1 && batch.SkippedRefusals == 1, $"Expected 1 captioned + 1 refusal skipped, got {batch.Captioned}/{batch.SkippedRefusals}");
        string saved = File.ReadAllText(Path.ChangeExtension(img1, ".txt"));
        Assert(saved == "A sleek obsidian workshop lit by cyan LEDs.", $"Cleaned caption mismatch: '{saved}'");
        Assert(!File.Exists(Path.ChangeExtension(img2, ".txt")), "Refusal must never write a poisoned .txt sidecar");
    }

    private static void TestDitBlueprintPresets()
    {
        DitPreset[] presets = [DitPreset.Tiny, DitPreset.Small, DitPreset.Base, DitPreset.Large, DitPreset.Xl];
        long prevParams = 0;
        foreach (var preset in presets)
        {
            var profile = DitBlueprint.CreatePreset(preset, ComputeTarget.CloudTpuXla, $"test_{preset}");
            var est = DitBlueprint.Estimate(profile);
            Assert(est.TotalParameters > prevParams, $"Expected monotonic parameter growth for {preset}");
            Assert(profile.HeadDim % 4 == 0, $"2D RoPE requires HeadDim divisible by 4 for {preset}");
            Assert(est.GflopsPerImageAt256 < est.GflopsPerImageAt512 && est.GflopsPerImageAt512 < est.GflopsPerImageAt1024,
                $"Expected GFLOPs to increase with resolution for {preset}");
            Assert(profile.Stages.Count == 3 && est.TotalCurriculumSteps > 0, $"Expected 3 progressive stages for {preset}");
            Assert(DitBlueprint.FormatReport(profile, est).Contains(profile.ModelName), "Blueprint report missing model name");
            prevParams = est.TotalParameters;
        }
    }

    private static void TestDitBlueprintFormatting()
    {
        var profile = DitBlueprint.CreatePreset(DitPreset.Base, ComputeTarget.CloudTpuXla, "format_check");
        var est = DitBlueprint.Estimate(profile);
        string report = DitBlueprint.FormatReport(profile, est);
        Assert(report.Contains("(420.9M)"), $"Expected '(420.9M)' in blueprint report, got:\n{report}");
        Assert(report.Contains("256px=153.1 GF") && report.Contains("512px=640.7 GF") && report.Contains("1024px=3460.9 GF"),
            $"Expected decimal GFLOPs formatting in blueprint report, got:\n{report}");
    }

    private static void TestScratchDitEmitter(string root)
    {
        var tpuBundle = ScratchDitEmitter.Emit(
            DitBlueprint.CreatePreset(DitPreset.Base, ComputeTarget.CloudTpuXla, "haven_rf_base"),
            Path.Combine(root, "scratch_tpu"));
        Assert(tpuBundle.Files.ContainsKey("dit_config.json"), "Missing dit_config.json");
        Assert(tpuBundle.Files.ContainsKey("model_dit.py"), "Missing model_dit.py");
        Assert(tpuBundle.Files.ContainsKey("precache_latents.py"), "Missing precache_latents.py");
        Assert(tpuBundle.Files.ContainsKey("train_dit_scratch.py"), "Missing train_dit_scratch.py");
        Assert(tpuBundle.Files.ContainsKey("provision_tpu.sh"), "Missing provision_tpu.sh");
        Assert(tpuBundle.Files.ContainsKey("run_tpu_foundry.sh"), "Missing run_tpu_foundry.sh");

        using var cfgDoc = JsonDocument.Parse(tpuBundle.Files["dit_config.json"]);
        Assert(cfgDoc.RootElement.GetProperty("architecture").GetString() == "haven_dit_rf", "Config arch mismatch");
        Assert(tpuBundle.Files["model_dit.py"].Contains("class HavenDiT") && tpuBundle.Files["model_dit.py"].Contains("build_2d_rope_freqs"),
            "model_dit.py missing core HavenDiT classes");
        Assert(tpuBundle.Files["train_dit_scratch.py"].Contains("sample_rectified_flow") && tpuBundle.Files["train_dit_scratch.py"].Contains("--synthetic"),
            "train_dit_scratch.py missing Rectified Flow sampler or synthetic smoke mode");

        var cudaBundle = ScratchDitEmitter.Emit(
            DitBlueprint.CreatePreset(DitPreset.Tiny, ComputeTarget.CudaDiffusers, "haven_rf_tiny"),
            Path.Combine(root, "scratch_cuda"));
        Assert(cudaBundle.Files.ContainsKey("run_foundry.sh") && File.Exists(Path.Combine(cudaBundle.OutputDirectory, "model_dit.py")),
            "Missing CUDA scratch foundry files");
    }

    private static byte[] BuildMinimalPng(int width, int height, bool includeIend, byte tagByte)
    {
        using var ms = new MemoryStream();
        ms.Write([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]); // PNG signature
        byte[] ihdr = new byte[13];
        BinaryPrimitives.WriteUInt32BigEndian(ihdr.AsSpan(0, 4), (uint)width);
        BinaryPrimitives.WriteUInt32BigEndian(ihdr.AsSpan(4, 4), (uint)height);
        ihdr[8] = 8; // bit depth
        ihdr[9] = 2; // RGB
        WritePngChunk(ms, "IHDR", ihdr);
        WritePngChunk(ms, "IDAT", [0x78, 0x9C, 0x63, tagByte, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01]);
        if (includeIend)
        {
            ms.Write([0x00, 0x00, 0x00, 0x00, (byte)'I', (byte)'E', (byte)'N', (byte)'D', 0xAE, 0x42, 0x60, 0x82]);
        }
        return ms.ToArray();
    }

    private static void WritePngChunk(Stream s, string type, byte[] data)
    {
        Span<byte> len = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(len, (uint)data.Length);
        s.Write(len);
        s.Write(Encoding.ASCII.GetBytes(type));
        s.Write(data);
        s.Write([0, 0, 0, 0]); // placeholder CRC (header/IEND probe only checks structure)
    }

    private static void WriteSyntheticSafeTensors(string path, Dictionary<string, (string Dtype, long[] Shape, float[] Values)> tensors)
    {
        var hdr = new Dictionary<string, object>();
        var rawChunks = new List<byte[]>();
        ulong offset = 0;

        foreach (var (name, spec) in tensors)
        {
            byte[] bytes = ScalarMath.EncodeFromFloat32(spec.Values, spec.Dtype);
            hdr[name] = new { dtype = spec.Dtype, shape = spec.Shape, data_offsets = new ulong[] { offset, offset + (ulong)bytes.Length } };
            offset += (ulong)bytes.Length;
            rawChunks.Add(bytes);
        }

        byte[] hdrBytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(hdr));
        byte[] prefix = new byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(prefix, (ulong)hdrBytes.Length);

        using var fs = File.Create(path);
        fs.Write(prefix);
        fs.Write(hdrBytes);
        foreach (byte[] c in rawChunks) fs.Write(c);
    }

    private static float[] ReadTensorFloat32(string path, CheckpointInspectionReport rep, CheckpointTensorInfo t)
    {
        byte[] buf = new byte[t.ByteLength];
        using var fs = File.OpenRead(path);
        fs.Position = (long)(rep.TensorDataBaseOffset + t.DataOffset);
        fs.ReadExactly(buf);
        return ScalarMath.DecodeToFloat32(buf, t.Dtype);
    }

    private sealed class MockHttpHandler(Func<HttpRequestMessage, string> responder) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken) =>
            Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(responder(request), Encoding.UTF8, "application/json")
            });
    }
}
