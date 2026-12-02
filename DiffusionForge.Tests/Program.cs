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
            Test("TrainingPipelineEmitterCudaAndCloudTpu", () => TestEmitter(tempRoot));
            Test("HavenDiffusionClientProbeAndSmokeRenderMocked", () => TestHavenClientAsync().GetAwaiter().GetResult());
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
