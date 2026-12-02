// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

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
            Test("ScalarMathFp16Bf16AndQ8Accuracy", TestScalarMath);
            Test("InspectorDetectsHavenDitVaeTextAndBundle", () => TestInspectorHavenArchitectures(tempRoot));
            Test("GgufExporterStreamingPrecisionGuardsAndRoundTrip", () => TestGgufPrecisionGuardsAndRoundTrip(tempRoot));
            Test("DatasetFoundryProbesDedupeAndTarShards", () => TestDatasetFoundryAsync(tempRoot).GetAwaiter().GetResult());
            Test("DatasetFoundryGeneratesFilenameFallbackCaptions", () => TestFallbackCaptionsAsync(tempRoot).GetAwaiter().GetResult());
            Test("VisionShardCaptionerHavenMockAndRefusalGuard", () => TestVisionCaptionerAsync(tempRoot).GetAwaiter().GetResult());
            Test("DitBlueprintPresetsCleanRoomAndHybridMath", TestDitBlueprintPresets);
            Test("DitBlueprintSaveLoadProjectAndDecimalFormatting", () => TestProjectSaveLoadAndFormat(tempRoot));
            Test("ScratchEmitterGeneratesCompleteCleanRoomAndHybridWorkspaces", () => TestScratchEmitter(tempRoot));
            Test("FoundryRuntimeParsesStructuredTelemetryJson", TestTelemetryParser);
            Test("ModelPackagerStreamsCleanRoomBundleAndNativeGguf", () => TestModelPackager(tempRoot));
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
    }

    private static void TestInspectorHavenArchitectures(string root)
    {
        float[] mat = Enumerable.Repeat(0.25f, 64).ToArray();

        string ditPath = Path.Combine(root, "dit.safetensors");
        WriteSyntheticSafeTensors(ditPath, new()
        {
            ["patch_embed.weight"] = ("F32", [2, 32], mat),
            ["blocks.0.self_attn.q_proj.weight"] = ("F32", [2, 32], mat),
            ["final_layer.linear.weight"] = ("F32", [2, 32], mat)
        });
        var ditRep = CheckpointInspector.Inspect(ditPath);
        Assert(ditRep.DetectedArchitecture == DiffusionArch.HavenDit, $"Expected HavenDit, got {ditRep.DetectedArchitecture}");
        Assert(ditRep.DetectedPrediction == PredictionType.FlowMatching, "Expected FlowMatching for HavenDit");
        Assert(ditRep.HasBackbone && !ditRep.HasVae, "Expected Backbone only for standalone DiT");

        string vaePath = Path.Combine(root, "vae.safetensors");
        WriteSyntheticSafeTensors(vaePath, new()
        {
            ["encoder.0.weight"] = ("F32", [2, 32], mat),
            ["quant_conv.weight"] = ("F32", [2, 32], mat),
            ["decoder.0.weight"] = ("F32", [2, 32], mat)
        });
        var vaeRep = CheckpointInspector.Inspect(vaePath);
        Assert(vaeRep.DetectedArchitecture == DiffusionArch.HavenVae, $"Expected HavenVae, got {vaeRep.DetectedArchitecture}");
        Assert(vaeRep.HasVae, "Expected Vae component flag");
    }

    private static void TestGgufPrecisionGuardsAndRoundTrip(string root)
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
        Assert(gRep.Format == ContainerFormat.Gguf && gRep.FormatVersion == 3, "Expected GGUF v3");
        Assert(gRep.DetectedArchitecture == DiffusionArch.HavenDit, $"Expected HavenDit after GGUF round-trip, got {gRep.DetectedArchitecture}");
        Assert(gRep.Tensors.Single(t => t.Name == "blocks.0.self_attn.q_proj.weight").Dtype == "Q8_0", "Attention projection should be Q8_0");
        Assert(gRep.Tensors.Single(t => t.Name == "patch_embed.weight").Dtype == "F16", "patch_embed must stay F16");
        Assert(gRep.Tensors.Single(t => t.Name == "t_embedder.mlp.0.weight").Dtype == "F16", "t_embedder must stay F16");
        Assert(gRep.Tensors.Single(t => t.Name == "final_layer.linear.weight").Dtype == "F16", "final_layer must stay F16");
    }

    private static async Task TestDatasetFoundryAsync(string root)
    {
        string rawDir = Path.Combine(root, "raw_ds");
        string shardsDir = Path.Combine(root, "shards_ds");
        Directory.CreateDirectory(rawDir);

        File.WriteAllBytes(Path.Combine(rawDir, "a_square.png"), BuildMinimalPng(512, 512, includeIend: true, tagByte: 1));
        File.WriteAllText(Path.Combine(rawDir, "a_square.txt"), "a glowing cobalt turbine");
        File.WriteAllBytes(Path.Combine(rawDir, "b_dupe.png"), BuildMinimalPng(512, 512, includeIend: true, tagByte: 1));
        File.WriteAllBytes(Path.Combine(rawDir, "c_wide.png"), BuildMinimalPng(768, 512, includeIend: true, tagByte: 2));
        File.WriteAllText(Path.Combine(rawDir, "c_wide.txt"), "panoramic mountain forge");
        File.WriteAllBytes(Path.Combine(rawDir, "d_tiny.png"), BuildMinimalPng(64, 64, includeIend: true, tagByte: 3));
        File.WriteAllBytes(Path.Combine(rawDir, "e_corrupt.png"), BuildMinimalPng(512, 512, includeIend: false, tagByte: 4));
        File.WriteAllBytes(Path.Combine(rawDir, "f_anim.gif"), Encoding.ASCII.GetBytes("GIF89a\x01\x00\x01\x00\x00\x00\x00;"));

        var summary = await DatasetFoundry.CurateAndShardAsync(new DatasetFoundryOptions
        {
            InputDirectory = rawDir,
            OutputShardsDirectory = shardsDir,
            TargetResolution = 256,
            MinShortSide = 128,
            SamplesPerShard = 10,
            DeduplicateSha256 = true
        });

        Assert(summary.TotalFilesScanned == 6, $"Expected 6 scanned, got {summary.TotalFilesScanned}");
        Assert(summary.KeptSamples == 2, $"Expected 2 kept samples, got {summary.KeptSamples}");
        Assert(summary.RejectedDuplicates == 1, $"Expected 1 duplicate rejected, got {summary.RejectedDuplicates}");
        Assert(summary.RejectedLowRes == 1, $"Expected 1 low-res rejected, got {summary.RejectedLowRes}");
        Assert(summary.RejectedCorrupt == 1, $"Expected 1 truncated PNG rejected, got {summary.RejectedCorrupt}");
        Assert(summary.RejectedAnimatedOrUnsupported == 1, $"Expected 1 GIF rejected, got {summary.RejectedAnimatedOrUnsupported}");
        Assert(File.Exists(summary.ManifestPath), "Missing dataset_manifest.json");

        var entries = PosixTarWriter.ReadAllEntries(Path.Combine(shardsDir, summary.Shards[0].FileName));
        Assert(entries.Count == 6, $"Expected 6 tar entries, got {entries.Count}");
        Assert(entries.Any(e => e.Name.EndsWith(".txt") && Encoding.UTF8.GetString(e.Data).Contains("cobalt turbine")),
            "Caption entry missing from POSIX tar shard");
    }

    private static async Task TestFallbackCaptionsAsync(string root)
    {
        string dir = Path.Combine(root, "fallback_ds");
        string sub = Path.Combine(dir, "sunset_landscapes");
        Directory.CreateDirectory(sub);
        string img = Path.Combine(sub, "golden_mountain_0042.png");
        File.WriteAllBytes(img, BuildMinimalPng(256, 256, true, 9));

        var (written, skipped) = await DatasetFoundry.GenerateFallbackCaptionsAsync(dir);
        Assert(written == 1 && skipped == 0, $"Expected 1 written, 0 skipped, got {written}/{skipped}");
        string cap = File.ReadAllText(Path.ChangeExtension(img, ".txt"));
        Assert(cap == "sunset landscapes, golden mountain", $"Unexpected fallback caption: '{cap}'");

        var (written2, skipped2) = await DatasetFoundry.GenerateFallbackCaptionsAsync(dir, overwriteExisting: false);
        Assert(written2 == 0 && skipped2 == 1, "Second pass should skip existing .txt caption");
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
        Assert(visionConfirmed && models[0].Contains("mmproj"), "Expected vision confirmed and mmproj ranked first");

        var batch = await VisionShardCaptioner.CaptionDirectoryAsync(capDir, new VisionCaptionOptions { EndpointUrl = "http://127.0.0.1:11436", ModelName = "auto" }, httpHandler: handler);
        Assert(batch.Captioned == 1 && batch.SkippedRefusals == 1, $"Expected 1 captioned + 1 refusal skipped, got {batch.Captioned}/{batch.SkippedRefusals}");
        Assert(File.ReadAllText(Path.ChangeExtension(img1, ".txt")) == "A sleek obsidian workshop lit by cyan LEDs.", "Cleaned caption mismatch");
        Assert(!File.Exists(Path.ChangeExtension(img2, ".txt")), "Refusal must never write a .txt sidecar");
    }

    private static void TestDitBlueprintPresets()
    {
        DitPreset[] presets = [DitPreset.Micro, DitPreset.Tiny, DitPreset.Small, DitPreset.Base, DitPreset.Large, DitPreset.Xl];
        long prevDit = 0;
        foreach (var preset in presets)
        {
            var cr = DitBlueprint.CreatePreset(preset, FoundryMode.CleanRoomScratch, ComputeTarget.LocalGpuOrCpu, $"cr_{preset}");
            var est = DitBlueprint.Estimate(cr);
            Assert(est.DitParameters > prevDit, $"Expected monotonic DiT param growth for {preset}");
            Assert(est.CleanRoomVaeParameters > 0 && est.CleanRoomTextParameters > 0, $"Clean-Room mode must account for owned VAE & Text params for {preset}");
            Assert(cr.HeadDim % 4 == 0, $"2D RoPE requires HeadDim divisible by 4 for {preset}");
            Assert(est.GflopsPerImageAt256 < est.GflopsPerImageAt512 && est.GflopsPerImageAt512 < est.GflopsPerImageAt1024, "Expected monotonic GFLOPs");
            prevDit = est.DitParameters;

            var hyb = DitBlueprint.CreatePreset(preset, FoundryMode.HybridOpenLatent, ComputeTarget.CloudTpuXla, $"hyb_{preset}");
            var hybEst = DitBlueprint.Estimate(hyb);
            Assert(hybEst.CleanRoomVaeParameters == 0 && hybEst.CleanRoomTextParameters == 0, "Hybrid mode uses frozen open VAE & Text encoder");
        }
    }

    private static void TestProjectSaveLoadAndFormat(string root)
    {
        string projDir = Path.Combine(root, "proj_roundtrip");
        var profile = DitBlueprint.CreatePreset(DitPreset.Base, FoundryMode.HybridOpenLatent, ComputeTarget.CloudTpuXla, "format_check");
        DitBlueprint.SaveProject(projDir, profile);
        var loaded = DitBlueprint.LoadProject(projDir);
        Assert(loaded.ModelName == "format_check" && loaded.Preset == DitPreset.Base && loaded.Mode == FoundryMode.HybridOpenLatent, "project.json round-trip mismatch");

        string report = DitBlueprint.FormatReport(loaded, DitBlueprint.Estimate(loaded));
        Assert(report.Contains("(420.9M)"), $"Expected '(420.9M)' decimal formatting, got:\n{report}");
        Assert(report.Contains("256px=153.1 GF") && report.Contains("512px=640.7 GF"), $"Expected decimal GFLOPs formatting, got:\n{report}");
    }

    private static void TestScratchEmitter(string root)
    {
        var cleanBundle = ScratchDitEmitter.Emit(
            DitBlueprint.CreatePreset(DitPreset.Micro, FoundryMode.CleanRoomScratch, ComputeTarget.LocalGpuOrCpu, "my_micro"),
            Path.Combine(root, "clean_micro"));

        string[] expectedFiles = ["project.json", "dit_config.json", "requirements.txt", "model_vae.py", "train_vae_scratch.py", "model_text.py", "model_dit.py", "precache_latents.py", "train_dit_scratch.py", "generate.py", "run_scratch.ps1", "run_scratch.sh"];
        foreach (string f in expectedFiles)
        {
            Assert(File.Exists(Path.Combine(cleanBundle.OutputDirectory, f)), $"Missing generated file {f}");
        }
        Assert(!cleanBundle.Files["requirements.txt"].Contains("diffusers"), "Clean-Room requirements.txt must NOT require diffusers");
        Assert(cleanBundle.Files["model_vae.py"].Contains("class CleanRoomVAE"), "Missing CleanRoomVAE");
        Assert(cleanBundle.Files["model_text.py"].Contains("class CleanRoomTokenizer") && cleanBundle.Files["model_text.py"].Contains("class CleanRoomTextEncoder"), "Missing CleanRoom text stack");
        Assert(cleanBundle.Files["train_dit_scratch.py"].Contains("@@FORGE_JSON") && cleanBundle.Files["train_dit_scratch.py"].Contains("save_sample_grid"), "Missing live telemetry or RGB sample previews");
        Assert(cleanBundle.Files["train_dit_scratch.py"].Contains("param_dtype = torch.bfloat16 if is_tpu else torch.float32"), "CUDA master weights must stay FP32 for AdamW under autocast");
        Assert(cleanBundle.Files["train_dit_scratch.py"].Contains("all_clean_items"), "Tokenizer must be trained across all captions before multi-chip sharding");
        Assert(cleanBundle.Files["generate.py"].Contains("sample_rectified_flow") && cleanBundle.Files["generate.py"].Contains("exclude=\"_text_ema.safetensors\"") && cleanBundle.Files["generate.py"].Contains("--bundle"),
            "generate.py must exclude _text_ema checkpoints and support --bundle");

        var tpuBundle = ScratchDitEmitter.Emit(
            DitBlueprint.CreatePreset(DitPreset.Base, FoundryMode.HybridOpenLatent, ComputeTarget.CloudTpuXla, "my_tpu"),
            Path.Combine(root, "hybrid_tpu"));
        Assert(tpuBundle.Files.ContainsKey("provision_tpu.sh") && tpuBundle.Files.ContainsKey("run_tpu_scratch.sh"), "Missing TPU launch scripts");
        Assert(tpuBundle.Files["requirements.txt"].Contains("diffusers"), "Hybrid requirements.txt should include diffusers");
    }

    private static void TestTelemetryParser()
    {
        string line = """@@FORGE_JSON {"event":"step","phase":"dit","stage":1,"step":250,"total_steps":5000,"loss":0.23456,"lr":0.0003,"steps_per_sec":4.5,"sample_image":"out/samples/s1.png"}""";
        var ev = FoundryRuntime.TryParseTelemetryLine(line, Path.GetTempPath());
        Assert(ev is not null && ev.Phase == "dit" && ev.Step == 250 && ev.TotalSteps == 5000 && Math.Abs(ev.Loss - 0.23456) < 1e-6,
            "Failed to parse @@FORGE_JSON telemetry event");
        Assert(Path.IsPathRooted(ev!.SampleImagePath) && ev.SampleImagePath.EndsWith("s1.png"),
            $"Expected relative sample_image resolved to absolute path, got '{ev.SampleImagePath}'");
        Assert(FoundryRuntime.TryParseTelemetryLine("regular log output") is null, "Non-telemetry line must return null");
    }

    private static void TestModelPackager(string root)
    {
        string projDir = Path.Combine(root, "pkg_proj");
        var profile = DitBlueprint.CreatePreset(DitPreset.Micro, FoundryMode.CleanRoomScratch, ComputeTarget.LocalGpuOrCpu, "packaged_demo");
        ScratchDitEmitter.Emit(profile, projDir);

        string outDir = Path.Combine(projDir, "out");
        Directory.CreateDirectory(outDir);
        float[] mat64 = Enumerable.Range(0, 64).Select(i => (i - 32) * 0.05f).ToArray();

        WriteSyntheticSafeTensors(Path.Combine(outDir, "packaged_demo_stage1_ema.safetensors"), new()
        {
            ["patch_embed.weight"] = ("F32", [2, 32], mat64),
            ["blocks.0.self_attn.q_proj.weight"] = ("F32", [2, 32], mat64),
            ["final_layer.linear.weight"] = ("F32", [2, 32], mat64)
        });
        WriteSyntheticSafeTensors(Path.Combine(outDir, "packaged_demo_vae.safetensors"), new()
        {
            ["encoder.0.weight"] = ("F32", [2, 32], mat64),
            ["decoder.0.weight"] = ("F32", [2, 32], mat64)
        });
        WriteSyntheticSafeTensors(Path.Combine(outDir, "packaged_demo_text_ema.safetensors"), new()
        {
            ["token_emb.weight"] = ("F32", [2, 32], mat64)
        });
        File.WriteAllText(Path.Combine(outDir, "tokenizer.json"), """{"vocab":{"<pad>":0,"forge":4}}""");

        string bundleSt = Path.Combine(outDir, "packaged_demo_bundle.safetensors");
        string bundleGguf = Path.Combine(outDir, "packaged_demo-q8_0.gguf");

        var pkg = ModelPackager.PackageProject(new ModelPackageOptions
        {
            ProjectDirectory = projDir,
            OutputSafeTensorsPath = bundleSt,
            BackbonePrecision = ScalarPrecision.Bf16,
            KeepVaeAndTextFp32 = true,
            OutputGgufPath = bundleGguf,
            GgufQuant = GgufQuantType.Q8_0
        });

        Assert(pkg.IncludedDit && pkg.IncludedVae && pkg.IncludedTextEncoder && pkg.EmbeddedTokenizer, "Expected all clean-room components packaged");
        Assert(pkg.WrittenTensors == 6, $"Expected 6 bundled tensors, got {pkg.WrittenTensors}");
        Assert(pkg.GgufExport is not null && File.Exists(bundleGguf), "Expected chained native GGUF export");

        var stRep = CheckpointInspector.Inspect(bundleSt);
        Assert(stRep.DetectedArchitecture == DiffusionArch.HavenBundle, $"Expected HavenBundle arch, got {stRep.DetectedArchitecture}");
        Assert(stRep.HasBackbone && stRep.HasVae && stRep.HasTextEncoder, "Expected Backbone + VAE + TextEncoder in bundle");
        Assert(stRep.Tensors.Single(t => t.Name == "dit.blocks.0.self_attn.q_proj.weight").Dtype == "BF16", "DiT weight should cast to BF16");
        Assert(stRep.Tensors.Single(t => t.Name == "vae.encoder.0.weight").Dtype == "F32", "VAE must stay FP32");
        Assert(stRep.Metadata.ContainsKey("haven_bundle.tokenizer_json"), "Embedded tokenizer metadata missing");

        var ggufRep = CheckpointInspector.Inspect(bundleGguf);
        Assert(ggufRep.Format == ContainerFormat.Gguf && ggufRep.DetectedArchitecture == DiffusionArch.HavenBundle, "GGUF HavenBundle round-trip failed");
        Assert(ggufRep.Tensors.Single(t => t.Name == "dit.blocks.0.self_attn.q_proj.weight").Dtype == "Q8_0", "DiT attention weight should quantize to Q8_0");
        Assert(ggufRep.Tensors.Single(t => t.Name == "vae.encoder.0.weight").Dtype == "F16", "VAE weight must stay float in GGUF");
        Assert(ggufRep.Tensors.Single(t => t.Name == "text_encoder.token_emb.weight").Dtype == "F16", "Text token_emb must stay F16 in GGUF");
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

    private static byte[] BuildMinimalPng(int width, int height, bool includeIend, byte tagByte)
    {
        using var ms = new MemoryStream();
        ms.Write([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);
        byte[] ihdr = new byte[13];
        BinaryPrimitives.WriteUInt32BigEndian(ihdr.AsSpan(0, 4), (uint)width);
        BinaryPrimitives.WriteUInt32BigEndian(ihdr.AsSpan(4, 4), (uint)height);
        ihdr[8] = 8;
        ihdr[9] = 2;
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
        s.Write([0, 0, 0, 0]);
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
