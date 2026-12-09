// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Buffers.Binary;
using System.Net;
using System.Net.Http.Headers;
using System.Net.Sockets;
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
            Test("ScratchEmitterGeneratesMinimalSinglePythonKernel", () => TestScratchEmitter(tempRoot));
            Test("FoundryRuntimeParsesStructuredTelemetryJson", TestTelemetryParser);
            Test("ModelPackagerStreamsCleanRoomBundleAndNativeGguf", () => TestModelPackager(tempRoot));
            Test("NativeCleanRoomTokenizerAndBclPngWriter", () => TestNativeTokenizerAndPng(tempRoot));
            Test("NativeImageGeneratorEndToEndCleanRoomAndPortableBundle", () => TestNativeImageGeneratorEndToEnd(tempRoot));
            Test("NativeHttpApiServerOpenAiGenerationAuthAndForgeEndpoints", () => TestNativeHttpApiServerEndToEndAsync(tempRoot).GetAwaiter().GetResult());
            Test("Wd14OnnxTaggerPresetsTagFormattingWorkerAndJsonParser", () => TestWd14OnnxTagger(tempRoot));
            Test("NativeAutogradFiniteDifferenceGradientChecks", TestNativeAutogradGradients);
            Test("NativeImageDecoderAndLiveOnnxWd14ZeroPython", () => TestNativeImageDecoderAndWd14Async(tempRoot).GetAwaiter().GetResult());
            Test("NativeScratchTrainerZeroPythonEndToEndAndGenerateAndPackage", () => TestNativeScratchTrainerEndToEndAsync(tempRoot).GetAwaiter().GetResult());
            Test("NativeGpuComputeProbeAndSpirvBytecodeValidation", TestNativeGpuComputeAndSpirv);
            Test("NativePatchGanLaplacianTimestepShiftAndAspectBuckets", TestPatchGanLaplacianShiftAndBuckets);
            Test("CleanRoom16ChVaeLatentPrecacheAspectBucketEndToEnd", () => TestCleanRoom16ChPrecacheAspectBucketEndToEndAsync(tempRoot).GetAwaiter().GetResult());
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

        // Plant stale higher-numbered shard + orphaned .tmp file to verify automatic stale cleanup.
        Directory.CreateDirectory(shardsDir);
        string staleShard = Path.Combine(shardsDir, "shard-000099.tar");
        string staleTmp = Path.Combine(shardsDir, "shard-000001.tar.tmp.deadbeef");
        File.WriteAllBytes(staleShard, [0x01, 0x02]);
        File.WriteAllBytes(staleTmp, [0x03, 0x04]);

        var progressLines = new List<string>();
        var summary = await DatasetFoundry.CurateAndShardAsync(new DatasetFoundryOptions
        {
            InputDirectory = rawDir,
            OutputShardsDirectory = shardsDir,
            TargetResolution = 256,
            MinShortSide = 128,
            SamplesPerShard = 10,
            DeduplicateSha256 = true
        }, new Progress<string>(msg => { lock (progressLines) progressLines.Add(msg); }));

        Assert(!File.Exists(staleShard) && !File.Exists(staleTmp), "Expected stale higher-numbered shard and .tmp file to be cleaned up");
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

        string[] expectedFiles = ["project.json", "dit_config.json", "requirements.txt", "train_kernel.py", "README_MODEL.md"];
        foreach (string f in expectedFiles)
        {
            Assert(File.Exists(Path.Combine(cleanBundle.OutputDirectory, f)), $"Missing generated file {f}");
        }

        // Enforce Minimal-Python Architecture: strictly ONE Python file emitted!
        int pyCount = cleanBundle.Files.Keys.Count(k => k.EndsWith(".py", StringComparison.OrdinalIgnoreCase));
        Assert(pyCount == 1 && cleanBundle.Files.ContainsKey("train_kernel.py"), $"Expected strictly 1 minimal Python file (train_kernel.py), got {pyCount}");
        Assert(!cleanBundle.Files["requirements.txt"].Contains("diffusers"), "Clean-Room requirements.txt must NOT require diffusers");

        string kernel = cleanBundle.Files["train_kernel.py"];
        Assert(kernel.Contains("SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial"), "Missing SPDX license header in train_kernel.py");
        Assert(kernel.Contains("class CleanRoomVAE"), "Missing CleanRoomVAE in train_kernel.py");
        Assert(kernel.Contains("class CleanRoomTokenizer") && kernel.Contains("class CleanRoomTextEncoder"), "Missing CleanRoom text stack in train_kernel.py");
        Assert(kernel.Contains("class HavenDiT"), "Missing HavenDiT in train_kernel.py");
        Assert(kernel.Contains("@@FORGE_JSON") && kernel.Contains("def save_grid("), "Missing live telemetry or RGB sample previews");
        Assert(kernel.Contains("param_dtype = torch.bfloat16 if is_tpu else torch.float32"), "CUDA master weights must stay FP32 for AdamW under autocast");
        Assert(kernel.Contains("class StreamingSampleLoader") && !kernel.Contains("max_cache: int = 16384"),
            "train_kernel.py must use unlimited constant-RAM StreamingSampleLoader with zero 16K cap");
        Assert(kernel.Contains("all_clean_captions"), "Tokenizer must stream across all captions before multi-chip sharding");
        Assert(kernel.Contains("sample_rectified_flow") && kernel.Contains("not p.name.endswith(\"_text_ema.safetensors\")"), "Missing Rectified Flow sampler or _text_ema exclusion");
        Assert(kernel.Contains("def color_tone_loss(") && kernel.Contains("def compute_color_telemetry("), "Missing chroma/color-tone loss or color telemetry in train_kernel.py");
        Assert(kernel.Contains("def _prune_step_checkpoints(") && kernel.Contains("def _open_rgb(") && kernel.Contains("metrics.jsonl"), "Missing checkpoint retention, palette-safe _open_rgb, or metrics.jsonl persistence");
        Assert(kernel.Contains("def multiscale_struct_loss(") && kernel.Contains("def _generate_calibration_sample(") && kernel.Contains("_MACBETH_24"), "Missing 2-scale structural loss or procedural Macbeth/HSV/3D calibration priors");
        Assert(kernel.Contains("def _smart_transform_image(") && kernel.Contains("def _augment_caption(") && kernel.Contains("--no-calibration-priors") && kernel.Contains("--no-smart-augment"), "Missing smart augmentations or CLI flags");
        Assert(cleanBundle.Files["dit_config.json"].Contains("\"inject_calibration_priors\": true") && cleanBundle.Files["dit_config.json"].Contains("\"smart_augmentations\": true"), "dit_config.json missing calibration/augmentation defaults");

        var tpuBundle = ScratchDitEmitter.Emit(
            DitBlueprint.CreatePreset(DitPreset.Base, FoundryMode.HybridOpenLatent, ComputeTarget.CloudTpuXla, "my_tpu"),
            Path.Combine(root, "hybrid_tpu"));
        Assert(tpuBundle.Files.ContainsKey("provision_tpu.sh") && tpuBundle.Files.ContainsKey("run_tpu_scratch.sh"), "Missing TPU launch scripts");
        Assert(tpuBundle.Files.Keys.Count(k => k.EndsWith(".py", StringComparison.OrdinalIgnoreCase)) == 1, "TPU workspace must also emit only 1 Python file");
        Assert(tpuBundle.Files["requirements.txt"].Contains("diffusers"), "Hybrid requirements.txt should include diffusers");

        // Cross-platform Linux safety: emitted .py and .sh files must use pure LF (\n) with zero CR (\r) and zero UTF-8 BOM!
        foreach (string lfFile in new[] { "train_kernel.py", "provision_tpu.sh", "run_tpu_scratch.sh" })
        {
            byte[] rawBytes = File.ReadAllBytes(Path.Combine(tpuBundle.OutputDirectory, lfFile));
            Assert(!(rawBytes.Length >= 3 && rawBytes[0] == 0xEF && rawBytes[1] == 0xBB && rawBytes[2] == 0xBF), $"{lfFile} must not have UTF-8 BOM");
            Assert(!rawBytes.Contains((byte)'\r'), $"{lfFile} must use pure Unix LF line endings (zero CR bytes)");
        }

        // Cross-platform home & tilde path expansion + Windows HKCU\Network NAS drive discovery
        string homeRoot = FoundryPaths.GetDefaultProjectsRoot();
        Assert(Path.IsPathRooted(homeRoot), $"Expected rooted default projects root, got '{homeRoot}'");
        string expandedTilde = FoundryPaths.ExpandPath("~/my_model");
        Assert(Path.IsPathRooted(expandedTilde) && expandedTilde.EndsWith("my_model", StringComparison.Ordinal),
            $"Tilde expansion failed: '{expandedTilde}'");

        var mappedDrives = FoundryPaths.EnumerateWindowsMappedNetworkDrives();
        foreach (var (letter, remote) in mappedDrives)
        {
            Assert(letter.Length == 1 && !string.IsNullOrWhiteSpace(remote), $"Invalid mapped drive entry: {letter} -> {remote}");
            if (!Directory.Exists($"{letter}:\\"))
            {
                string resolved = FoundryPaths.ExpandPath($"{letter}:\\datasets");
                Assert(resolved.StartsWith(remote, StringComparison.OrdinalIgnoreCase),
                    $"Expected unmounted elevated drive {letter}:\\datasets to translate to UNC {remote}, got '{resolved}'");
            }
        }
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

        string stopLine = """@@FORGE_JSON {"event":"stopped","phase":"vae","stage":0,"step":125,"total_steps":1000,"checkpoint":"out/my_model_vae_latest.safetensors"}""";
        var stopEv = FoundryRuntime.TryParseTelemetryLine(stopLine, Path.GetTempPath());
        Assert(stopEv is not null && stopEv.EventType == "stopped" && stopEv.Phase == "vae" && stopEv.Step == 125 && Path.IsPathRooted(stopEv.CheckpointPath),
            "Failed to parse graceful-stop telemetry event");

        string colorLine = """@@FORGE_JSON {"event":"step","phase":"vae","stage":0,"step":42,"total_steps":1000,"loss":0.1842,"lr":0.0002,"steps_per_sec":0.03,"color":{"hue_t":[0.8,0.5,0.2,0.1,0.1,0.1,0.2,0.3,0.4,0.2,0.3,0.6],"hue_r":[0.78,0.48,0.22,0.1,0.1,0.1,0.2,0.28,0.38,0.2,0.31,0.58],"spec_r_t":[0.1,0.5,0.9,0.2],"spec_g_t":[0.1,0.6,0.8,0.2],"spec_b_t":[0.2,0.5,0.7,0.3],"spec_r_r":[0.1,0.52,0.88,0.21],"spec_g_r":[0.1,0.58,0.82,0.19],"spec_b_r":[0.19,0.51,0.69,0.28],"wb_cb":-0.012,"wb_cr":0.008,"rgb_delta":[0.01,-0.005,-0.015],"color_acc":91.4}}""";
        var cEv = FoundryRuntime.TryParseTelemetryLine(colorLine, Path.GetTempPath());
        Assert(cEv is not null && cEv.Color is not null && cEv.Color.HueTarget.Length == 12 && cEv.Color.HueRecon.Length == 12
            && cEv.Color.SpecRRecon.Length == 4 && cEv.Color.RgbDelta.Length == 3 && Math.Abs(cEv.Color.ColorAccuracyPct - 91.4) < 0.05,
            "Failed to parse ColorScopeTelemetry (color wheel + RGB spectrum + fidelity)");

        string tmpProj = Path.Combine(Path.GetTempPath(), $"df_metrics_test_{Guid.NewGuid():N}");
        try
        {
            Directory.CreateDirectory(Path.Combine(tmpProj, "out"));
            File.WriteAllLines(Path.Combine(tmpProj, "out", "metrics.jsonl"), [
                colorLine["@@FORGE_JSON ".Length..],
                line["@@FORGE_JSON ".Length..]
            ]);
            var vaeHist = FoundryRuntime.LoadMetricsHistory(tmpProj, "vae", 0);
            Assert(vaeHist.Count == 1 && vaeHist[0].Step == 42 && vaeHist[0].Color is { ColorAccuracyPct: > 90.0 },
                "LoadMetricsHistory failed to filter and restore persisted VAE color telemetry");
        }
        finally
        {
            try { if (Directory.Exists(tmpProj)) Directory.Delete(tmpProj, recursive: true); } catch { }
        }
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

    private static void TestNativeTokenizerAndPng(string root)
    {
        var tok = CleanRoomTokenizer.TrainFromCaptions(
            ["a glowing neon forge, crisp detail!", "glowing neon workshop with cyan light", "forge steel and neon sparks"],
            vocabSize: 128);

        string tokPath = Path.Combine(root, "native_tokenizer.json");
        tok.Save(tokPath);
        var loaded = CleanRoomTokenizer.Load(tokPath);

        Assert(loaded.Vocab.Count == tok.Vocab.Count, "Reloaded tokenizer vocab count mismatch");
        Assert(loaded.Vocab.ContainsKey("glowing") && loaded.Vocab.ContainsKey("neon"), "Expected high-frequency words in vocab");

        var (ids, mask) = loaded.Encode("glowing xyz99!", 16);
        Assert(ids.Length == 16 && mask.Length == 16, "Encoded sequence must match maxLen");
        Assert(ids[0] == CleanRoomTokenizer.BosId && mask[0], "First token must be <bos>");
        Assert(ids[1] == loaded.Vocab["glowing"], "Known word must map directly to vocab ID");
        Assert(mask.Count(m => m) >= 5 && !mask[^1] && ids[^1] == CleanRoomTokenizer.PadId, "Expected @@char fallback + trailing <pad>");

        // Write a real 32x32 24-bit RGB PNG using pure-BCL NativePngWriter and verify via binary header/EOF prober
        byte[] rgb = new byte[32 * 32 * 3];
        for (int y = 0; y < 32; y++)
            for (int x = 0; x < 32; x++)
            {
                int i = (y * 32 + x) * 3;
                rgb[i + 0] = (byte)(x * 8);
                rgb[i + 1] = (byte)(y * 8);
                rgb[i + 2] = 180;
            }
        string pngPath = Path.Combine(root, "native_bcl_test.png");
        NativePngWriter.WriteRgbPng(pngPath, 32, 32, rgb);

        var probe = DatasetFoundry.ProbeImageFile(pngPath);
        Assert(probe.IsStaticImage && probe.Format == FoundryMediaFormat.Png && probe.Width == 32 && probe.Height == 32,
            $"NativePngWriter produced invalid PNG: fmt={probe.Format}, {probe.Width}x{probe.Height}, reason={probe.ErrorReason}");

        // Verify TrainFromDataset picks up .txt-only caption directories natively
        string txtOnlyDir = Path.Combine(root, "txt_only_caps");
        Directory.CreateDirectory(txtOnlyDir);
        File.WriteAllText(Path.Combine(txtOnlyDir, "c1.txt"), "obsidian turbine foundry");
        File.WriteAllText(Path.Combine(txtOnlyDir, "c2.txt"), "foundry obsidian glow");
        var dsTok = CleanRoomTokenizer.TrainFromDataset(null, txtOnlyDir, vocabSize: 128, includeVisualFundamentals: true);
        Assert(dsTok.Vocab.ContainsKey("obsidian") && dsTok.Vocab.ContainsKey("foundry"),
            "TrainFromDataset must ingest captions from .txt-only directories");
        Assert(dsTok.Vocab.ContainsKey("crimson") && dsTok.Vocab.ContainsKey("gradient") && dsTok.Vocab.ContainsKey("left") && dsTok.Vocab.ContainsKey("right"),
            "includeVisualFundamentals must seed foundational color/spatial tokens into CleanRoomTokenizer");
    }

    private static void TestNativeImageGeneratorEndToEnd(string root)
    {
        string projDir = Path.Combine(root, "native_gen_proj");
        string outDir = Path.Combine(projDir, "out");
        Directory.CreateDirectory(outDir);

        const int latC = 4, patch = 2, hDim = 32, depth = 2, heads = 4, swiglu = 64;
        const int txtDim = 32, txtDepth = 1, txtHeads = 4, maxTok = 12;
        const int vaeBc = 8, vaeDs = 4;

        var profile = DitBlueprint.CreatePreset(DitPreset.Micro, FoundryMode.CleanRoomScratch, ComputeTarget.LocalGpuOrCpu, "tiny_native");
        ScratchDitEmitter.Emit(profile, projDir);

        // Build deterministic CleanRoomTokenizer
        var tok = CleanRoomTokenizer.TrainFromCaptions(["cobalt mountain sunrise", "silver forest lake"], vocabSize: 64);
        tok.Save(Path.Combine(outDir, "tokenizer.json"));
        int vocabSize = tok.Vocab.Count;

        var rng = new Random(1337);
        float[] RandW(int n, float scale = 0.08f)
        {
            float[] a = new float[n];
            for (int i = 0; i < n; i++) a[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
            return a;
        }
        float[] Ones(int n) => Enumerable.Repeat(1.0f, n).ToArray();
        float[] Zeros(int n) => new float[n];

        // 1. CleanRoomTextEncoder weights
        var textTensors = new Dictionary<string, (string, long[], float[])>
        {
            ["token_emb.weight"] = ("F32", [vocabSize, txtDim], RandW(vocabSize * txtDim)),
            ["pos_emb"] = ("F32", [1, maxTok, txtDim], RandW(maxTok * txtDim)),
            ["encoder.layers.0.norm1.weight"] = ("F32", [txtDim], Ones(txtDim)),
            ["encoder.layers.0.norm1.bias"] = ("F32", [txtDim], Zeros(txtDim)),
            ["encoder.layers.0.self_attn.in_proj_weight"] = ("F32", [3 * txtDim, txtDim], RandW(3 * txtDim * txtDim)),
            ["encoder.layers.0.self_attn.in_proj_bias"] = ("F32", [3 * txtDim], Zeros(3 * txtDim)),
            ["encoder.layers.0.self_attn.out_proj.weight"] = ("F32", [txtDim, txtDim], RandW(txtDim * txtDim)),
            ["encoder.layers.0.self_attn.out_proj.bias"] = ("F32", [txtDim], Zeros(txtDim)),
            ["encoder.layers.0.norm2.weight"] = ("F32", [txtDim], Ones(txtDim)),
            ["encoder.layers.0.norm2.bias"] = ("F32", [txtDim], Zeros(txtDim)),
            ["encoder.layers.0.linear1.weight"] = ("F32", [4 * txtDim, txtDim], RandW(4 * txtDim * txtDim)),
            ["encoder.layers.0.linear1.bias"] = ("F32", [4 * txtDim], Zeros(4 * txtDim)),
            ["encoder.layers.0.linear2.weight"] = ("F32", [txtDim, 4 * txtDim], RandW(txtDim * 4 * txtDim)),
            ["encoder.layers.0.linear2.bias"] = ("F32", [txtDim], Zeros(txtDim)),
            ["final_norm.weight"] = ("F32", [txtDim], Ones(txtDim)),
            ["final_norm.bias"] = ("F32", [txtDim], Zeros(txtDim))
        };
        string textCfgJson = JsonSerializer.Serialize(new { vocab_size = vocabSize, hidden_dim = txtDim, depth = txtDepth, num_heads = txtHeads, max_tokens = maxTok });
        WriteSyntheticSafeTensors(Path.Combine(outDir, "tiny_native_text_ema.safetensors"), textTensors, new() { ["haven_text.config_json"] = textCfgJson });

        // 2. HavenDiT weights
        int patchDim = latC * patch * patch;
        int hd = hDim / heads;
        var ditTensors = new Dictionary<string, (string, long[], float[])>
        {
            ["patch_embed.weight"] = ("F32", [hDim, patchDim], RandW(hDim * patchDim)),
            ["patch_embed.bias"] = ("F32", [hDim], Zeros(hDim)),
            ["t_embedder.mlp.0.weight"] = ("F32", [hDim, 256], RandW(hDim * 256)),
            ["t_embedder.mlp.0.bias"] = ("F32", [hDim], Zeros(hDim)),
            ["t_embedder.mlp.2.weight"] = ("F32", [hDim, hDim], RandW(hDim * hDim)),
            ["t_embedder.mlp.2.bias"] = ("F32", [hDim], Zeros(hDim)),
            ["text_proj.weight"] = ("F32", [hDim, txtDim], RandW(hDim * txtDim)),
            ["text_proj.bias"] = ("F32", [hDim], Zeros(hDim)),
            ["final_layer.adaLN_modulation.1.weight"] = ("F32", [2 * hDim, hDim], RandW(2 * hDim * hDim)),
            ["final_layer.adaLN_modulation.1.bias"] = ("F32", [2 * hDim], Zeros(2 * hDim)),
            ["final_layer.linear.weight"] = ("F32", [patchDim, hDim], RandW(patchDim * hDim)),
            ["final_layer.linear.bias"] = ("F32", [patchDim], Zeros(patchDim))
        };
        for (int l = 0; l < depth; l++)
        {
            string p = $"blocks.{l}";
            ditTensors[$"{p}.adaLN_modulation.1.weight"] = ("F32", [6 * hDim, hDim], RandW(6 * hDim * hDim));
            ditTensors[$"{p}.adaLN_modulation.1.bias"] = ("F32", [6 * hDim], Zeros(6 * hDim));
            foreach (string proj in new[] { "q_proj", "k_proj", "v_proj", "o_proj" })
            {
                ditTensors[$"{p}.self_attn.{proj}.weight"] = ("F32", [hDim, hDim], RandW(hDim * hDim));
                ditTensors[$"{p}.cross_attn.{proj}.weight"] = ("F32", [hDim, hDim], RandW(hDim * hDim));
            }
            ditTensors[$"{p}.self_attn.q_norm.weight"] = ("F32", [hd], Ones(hd));
            ditTensors[$"{p}.self_attn.k_norm.weight"] = ("F32", [hd], Ones(hd));
            ditTensors[$"{p}.cross_attn.q_norm.weight"] = ("F32", [hd], Ones(hd));
            ditTensors[$"{p}.cross_attn.k_norm.weight"] = ("F32", [hd], Ones(hd));
            ditTensors[$"{p}.ffn.w_gate.weight"] = ("F32", [swiglu, hDim], RandW(swiglu * hDim));
            ditTensors[$"{p}.ffn.w_up.weight"] = ("F32", [swiglu, hDim], RandW(swiglu * hDim));
            ditTensors[$"{p}.ffn.w_down.weight"] = ("F32", [hDim, swiglu], RandW(hDim * swiglu));
        }
        string ditCfgJson = JsonSerializer.Serialize(new
        {
            latent_channels = latC, patch_size = patch, hidden_dim = hDim, depth, num_heads = heads,
            swiglu_hidden_dim = swiglu, text_dim = txtDim, max_text_tokens = maxTok, rope_theta = 10000.0
        });
        WriteSyntheticSafeTensors(Path.Combine(outDir, "tiny_native_stage1_ema.safetensors"), ditTensors, new() { ["haven_dit.config_json"] = ditCfgJson });

        // 3. CleanRoomVAE decoder weights (downsample_factor=4 => revMults=[4,2,1], bc=8 => 32->16->8->3)
        var vaeTensors = new Dictionary<string, (string, long[], float[])>();
        void AddResBlock(int idx, int inCh, int outCh)
        {
            string p = $"decoder.{idx}";
            vaeTensors[$"{p}.norm1.weight"] = ("F32", [inCh], Ones(inCh));
            vaeTensors[$"{p}.norm1.bias"] = ("F32", [inCh], Zeros(inCh));
            vaeTensors[$"{p}.conv1.weight"] = ("F32", [outCh, inCh, 3, 3], RandW(outCh * inCh * 9));
            vaeTensors[$"{p}.conv1.bias"] = ("F32", [outCh], Zeros(outCh));
            vaeTensors[$"{p}.norm2.weight"] = ("F32", [outCh], Ones(outCh));
            vaeTensors[$"{p}.norm2.bias"] = ("F32", [outCh], Zeros(outCh));
            vaeTensors[$"{p}.conv2.weight"] = ("F32", [outCh, outCh, 3, 3], RandW(outCh * outCh * 9));
            vaeTensors[$"{p}.conv2.bias"] = ("F32", [outCh], Zeros(outCh));
            if (inCh != outCh)
            {
                vaeTensors[$"{p}.skip.weight"] = ("F32", [outCh, inCh, 1, 1], RandW(outCh * inCh));
                vaeTensors[$"{p}.skip.bias"] = ("F32", [outCh], Zeros(outCh));
            }
        }
        int midCh = vaeBc * 4;
        vaeTensors["post_quant_conv.weight"] = ("F32", [midCh, latC, 1, 1], RandW(midCh * latC));
        vaeTensors["post_quant_conv.bias"] = ("F32", [midCh], Zeros(midCh));
        AddResBlock(0, midCh, midCh);
        vaeTensors["decoder.1.norm.weight"] = ("F32", [midCh], Ones(midCh));
        vaeTensors["decoder.1.norm.bias"] = ("F32", [midCh], Zeros(midCh));
        vaeTensors["decoder.1.qkv.weight"] = ("F32", [3 * midCh, midCh, 1, 1], RandW(3 * midCh * midCh));
        vaeTensors["decoder.1.qkv.bias"] = ("F32", [3 * midCh], Zeros(3 * midCh));
        vaeTensors["decoder.1.proj.weight"] = ("F32", [midCh, midCh, 1, 1], RandW(midCh * midCh));
        vaeTensors["decoder.1.proj.bias"] = ("F32", [midCh], Zeros(midCh));
        AddResBlock(2, midCh, midCh);
        AddResBlock(3, 32, 32);
        AddResBlock(4, 32, 32);
        // decoder.5 is Upsample
        vaeTensors["decoder.6.weight"] = ("F32", [32, 32, 3, 3], RandW(32 * 32 * 9));
        vaeTensors["decoder.6.bias"] = ("F32", [32], Zeros(32));
        AddResBlock(7, 32, 16);
        AddResBlock(8, 16, 16);
        // decoder.9 is Upsample
        vaeTensors["decoder.10.weight"] = ("F32", [16, 16, 3, 3], RandW(16 * 16 * 9));
        vaeTensors["decoder.10.bias"] = ("F32", [16], Zeros(16));
        AddResBlock(11, 16, 8);
        AddResBlock(12, 8, 8);
        vaeTensors["decoder.13.weight"] = ("F32", [8], Ones(8));
        vaeTensors["decoder.13.bias"] = ("F32", [8], Zeros(8));
        // decoder.14 is SiLU
        vaeTensors["decoder.15.weight"] = ("F32", [3, 8, 3, 3], RandW(3 * 8 * 9));
        vaeTensors["decoder.15.bias"] = ("F32", [3], Zeros(3));
        string vaeCfgJson = JsonSerializer.Serialize(new { latent_channels = latC, base_channels = vaeBc, downsample_factor = vaeDs, scaling_factor = 0.5 });
        WriteSyntheticSafeTensors(Path.Combine(outDir, "tiny_native_vae.safetensors"), vaeTensors, new() { ["haven_vae.config_json"] = vaeCfgJson });

        // Run 100% Native C# generation (ZERO Python!) via FoundryRuntime.RunGenerateAsync
        string pngA = Path.Combine(outDir, "gen_a.png");
        string pngB = Path.Combine(outDir, "gen_b.png");
        string pngDiff = Path.Combine(outDir, "gen_diff.png");

        string outA = FoundryRuntime.RunGenerateAsync(new GenerateImageOptions
        {
            ProjectDirectory = projDir,
            Prompt = "cobalt mountain sunrise",
            NegativePrompt = "blurry",
            OutputImagePath = pngA,
            Steps = 3,
            CfgScale = 3.0,
            Resolution = 32,
            Seed = 42
        }).GetAwaiter().GetResult();

        string outB = FoundryRuntime.RunGenerateAsync(new GenerateImageOptions
        {
            ProjectDirectory = projDir,
            Prompt = "cobalt mountain sunrise",
            NegativePrompt = "blurry",
            OutputImagePath = pngB,
            Steps = 3,
            CfgScale = 3.0,
            Resolution = 32,
            Seed = 42
        }).GetAwaiter().GetResult();

        string outDiff = FoundryRuntime.RunGenerateAsync(new GenerateImageOptions
        {
            ProjectDirectory = projDir,
            Prompt = "silver forest lake",
            OutputImagePath = pngDiff,
            Steps = 3,
            CfgScale = 3.0,
            Resolution = 32,
            Seed = 99
        }).GetAwaiter().GetResult();

        var probeA = DatasetFoundry.ProbeImageFile(outA);
        Assert(probeA.IsStaticImage && probeA.Format == FoundryMediaFormat.Png && probeA.Width == 32 && probeA.Height == 32,
            $"Native C# generator output invalid: {probeA.Format} {probeA.Width}x{probeA.Height} ({probeA.ErrorReason})");
        Assert(File.ReadAllBytes(outA).SequenceEqual(File.ReadAllBytes(outB)), "Same seed + prompt must produce bit-identical PNG bytes");
        Assert(!File.ReadAllBytes(outA).SequenceEqual(File.ReadAllBytes(outDiff)), "Different seed + prompt must produce different PNG bytes");

        // Package into single portable HavenBundle .safetensors, copy to an ISOLATED folder (no project.json!), and generate with ZERO Python!
        string bundlePath = Path.Combine(outDir, "tiny_native_bundle.safetensors");
        ModelPackager.PackageProject(new ModelPackageOptions
        {
            ProjectDirectory = projDir,
            OutputSafeTensorsPath = bundlePath,
            BackbonePrecision = ScalarPrecision.Bf16,
            KeepVaeAndTextFp32 = true
        });

        string isolatedDir = Path.Combine(root, "isolated_portable_machine");
        Directory.CreateDirectory(isolatedDir);
        string portableBundle = Path.Combine(isolatedDir, "tiny_native_bundle.safetensors");
        File.Copy(bundlePath, portableBundle);

        string pngPortable = Path.Combine(isolatedDir, "portable_out.png");
        string outPortable = FoundryRuntime.RunGenerateAsync(new GenerateImageOptions
        {
            ProjectDirectory = portableBundle,
            Prompt = "cobalt mountain sunrise",
            OutputImagePath = pngPortable,
            Steps = 2,
            CfgScale = 2.0,
            Resolution = 32,
            Seed = 7
        }).GetAwaiter().GetResult();

        var probeP = DatasetFoundry.ProbeImageFile(outPortable);
        Assert(probeP.IsStaticImage && probeP.Format == FoundryMediaFormat.Png && probeP.Width == 32 && probeP.Height == 32,
            $"Standalone portable HavenBundle native generation failed: {probeP.Format} {probeP.Width}x{probeP.Height}");
    }

    private static async Task TestNativeHttpApiServerEndToEndAsync(string root)
    {
        // Reuse the synthetic portable HavenBundle already generated in native_gen_proj
        string bundlePath = Path.Combine(root, "native_gen_proj", "out", "tiny_native_bundle.safetensors");
        string apiWorkDir = Path.Combine(root, "api_workspace");
        string apiOutDir = Path.Combine(apiWorkDir, "out");
        Directory.CreateDirectory(apiOutDir);
        string localBundle = Path.Combine(apiOutDir, "tiny_native_bundle.safetensors");
        File.Copy(bundlePath, localBundle);

        int freePort;
        using (var probeSock = new TcpListener(IPAddress.Loopback, 0))
        {
            probeSock.Start();
            freePort = ((IPEndPoint)probeSock.LocalEndpoint).Port;
        }

        const string secret = "forge-secret-key-987";
        await using var server = new DiffusionForgeApiServer(new DiffusionForgeApiOptions
        {
            TargetPath = apiWorkDir,
            Host = "127.0.0.1",
            Port = freePort,
            ApiKey = secret,
            DefaultModelPath = localBundle,
            EnableForgeEndpoints = true,
            EnableCors = true
        });
        server.Start();

        using var http = new HttpClient { BaseAddress = new Uri(server.BaseUrl), Timeout = TimeSpan.FromSeconds(30) };

        // 1. Public /health check (no auth required)
        var healthResp = await http.GetAsync("/health");
        Assert(healthResp.StatusCode == HttpStatusCode.OK, $"Expected 200 on /health, got {healthResp.StatusCode}");
        using (var hdoc = JsonDocument.Parse(await healthResp.Content.ReadAsStringAsync()))
        {
            Assert(hdoc.RootElement.GetProperty("zero_python_inference").GetBoolean(), "Expected zero_python_inference=true");
            Assert(hdoc.RootElement.GetProperty("auth_required").GetBoolean(), "Expected auth_required=true");
            Assert(hdoc.RootElement.GetProperty("loaded_model").GetString() == "tiny_native_bundle", "Expected hot-loaded tiny_native_bundle");
        }

        // 2. Unauthorized /v1/models check -> 401
        var unauthResp = await http.GetAsync("/v1/models");
        Assert(unauthResp.StatusCode == HttpStatusCode.Unauthorized, $"Expected 401 without Bearer key, got {unauthResp.StatusCode}");

        // 3. Authorized /v1/models check -> 200 listing hot model
        http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", secret);
        var modelsResp = await http.GetAsync("/v1/models");
        Assert(modelsResp.StatusCode == HttpStatusCode.OK, $"Expected 200 on /v1/models, got {modelsResp.StatusCode}");
        using (var mdoc = JsonDocument.Parse(await modelsResp.Content.ReadAsStringAsync()))
        {
            var arr = mdoc.RootElement.GetProperty("data");
            Assert(arr.GetArrayLength() >= 1 && arr[0].GetProperty("id").GetString() == "tiny_native_bundle", "Expected tiny_native_bundle in /v1/models");
            Assert(arr[0].GetProperty("loaded_in_ram").GetBoolean(), "Expected loaded_in_ram=true");
        }

        // 4. OpenAI-compatible POST /v1/images/generations (b64_json)
        var genBodyB64 = new StringContent(
            """{"model":"tiny_native_bundle","prompt":"cobalt mountain sunrise","negative_prompt":"blurry","size":"32x32","steps":2,"cfg_scale":3.0,"seed":42,"response_format":"b64_json"}""",
            Encoding.UTF8, "application/json");
        var genRespB64 = await http.PostAsync("/v1/images/generations", genBodyB64);
        Assert(genRespB64.StatusCode == HttpStatusCode.OK, $"Expected 200 on b64_json generation, got {genRespB64.StatusCode}");
        using (var gdoc = JsonDocument.Parse(await genRespB64.Content.ReadAsStringAsync()))
        {
            string b64 = gdoc.RootElement.GetProperty("data")[0].GetProperty("b64_json").GetString()!;
            byte[] pngBytes = Convert.FromBase64String(b64);
            string tmpPng = Path.Combine(apiWorkDir, "api_b64.png");
            File.WriteAllBytes(tmpPng, pngBytes);
            var pr = DatasetFoundry.ProbeImageFile(tmpPng);
            Assert(pr.IsStaticImage && pr.Format == FoundryMediaFormat.Png && pr.Width == 32 && pr.Height == 32, "b64_json did not decode to valid 32x32 PNG");
        }

        // 5. Raw PNG response_format="png"
        var genBodyPng = new StringContent(
            """{"prompt":"silver forest lake","size":"32x32","steps":2,"cfg_scale":2.5,"seed":9,"response_format":"png"}""",
            Encoding.UTF8, "application/json");
        var genRespPng = await http.PostAsync("/v1/images/generations", genBodyPng);
        Assert(genRespPng.StatusCode == HttpStatusCode.OK && genRespPng.Content.Headers.ContentType?.MediaType == "image/png",
            $"Expected 200 image/png, got {genRespPng.StatusCode} ({genRespPng.Content.Headers.ContentType})");
        string rawPngPath = Path.Combine(apiWorkDir, "api_raw.png");
        File.WriteAllBytes(rawPngPath, await genRespPng.Content.ReadAsByteArrayAsync());
        var prRaw = DatasetFoundry.ProbeImageFile(rawPngPath);
        Assert(prRaw.IsStaticImage && prRaw.Format == FoundryMediaFormat.Png && prRaw.Width == 32 && prRaw.Height == 32, "Raw image/png response invalid");

        // 6. URL response_format="url" + GET /v1/images/files/{name}
        var genBodyUrl = new StringContent(
            """{"prompt":"cobalt forge","size":"32x32","steps":2,"seed":10,"response_format":"url"}""",
            Encoding.UTF8, "application/json");
        var genRespUrl = await http.PostAsync("/v1/images/generations", genBodyUrl);
        Assert(genRespUrl.StatusCode == HttpStatusCode.OK, "Expected 200 on url generation");
        string imgUrl;
        using (var udoc = JsonDocument.Parse(await genRespUrl.Content.ReadAsStringAsync()))
        {
            imgUrl = udoc.RootElement.GetProperty("data")[0].GetProperty("url").GetString()!;
        }
        var fetchResp = await http.GetAsync(imgUrl);
        Assert(fetchResp.StatusCode == HttpStatusCode.OK && fetchResp.Content.Headers.ContentType?.MediaType == "image/png", "URL fetch failed");

        // 7. Forge studio blueprint & jobs endpoints + path traversal jail check
        var bpResp = await http.GetAsync("/v1/forge/blueprint?mode=clean-room&preset=micro");
        Assert(bpResp.StatusCode == HttpStatusCode.OK, "Expected 200 on /v1/forge/blueprint");
        Assert((await bpResp.Content.ReadAsStringAsync()).Contains("total_owned_parameters"), "Blueprint JSON missing total_owned_parameters");

        var escapeResp = await http.GetAsync("/v1/forge/inspect?path=../../outside.safetensors");
        Assert(escapeResp.StatusCode == HttpStatusCode.Forbidden, $"Expected 403 on path traversal escape, got {escapeResp.StatusCode}");

        var jobsResp = await http.GetAsync("/v1/forge/jobs");
        Assert(jobsResp.StatusCode == HttpStatusCode.OK, "Expected 200 on /v1/forge/jobs");
    }

    private static void TestWd14OnnxTagger(string root)
    {
        Assert(Wd14OnnxTagger.Presets.Count == 4, $"Expected 4 WD14 presets, got {Wd14OnnxTagger.Presets.Count}");
        Assert(Wd14OnnxTagger.ResolveModelId("swinv2") == "SmilingWolf/wd-swinv2-tagger-v3", "swinv2 alias mismatch");
        Assert(Wd14OnnxTagger.ResolveModelId("vit") == "SmilingWolf/wd-vit-tagger-v3", "vit alias mismatch");
        Assert(Wd14OnnxTagger.ResolveModelId("convnext") == "SmilingWolf/wd-convnext-tagger-v3", "convnext alias mismatch");
        Assert(Wd14OnnxTagger.ResolveModelId("eva02") == "SmilingWolf/wd-eva02-large-tagger-v3", "eva02 alias mismatch");
        Assert(Wd14OnnxTagger.ResolveModelId(Wd14OnnxTagger.Presets[1].Label) == "SmilingWolf/wd-vit-tagger-v3", "UI label resolution mismatch");
        Assert(Wd14OnnxTagger.ResolveModelId("custom/wd-repo") == "custom/wd-repo", "custom repo passthrough mismatch");
        Assert(Wd14OnnxTagger.ResolveModelId(null) == Wd14OnnxTagger.DefaultModelId, "null fallback mismatch");

        Assert(Wd14OnnxTagger.FormatDanbooruTag("long_hair") == "long hair", "Underscore replacement failed");
        Assert(Wd14OnnxTagger.FormatDanbooruTag("^_^") == "^_^", "Kaomoji preservation failed");
        Assert(Wd14OnnxTagger.FormatDanbooruTag("o_o") == "o_o", "Kaomoji o_o preservation failed");

        string workerSrc = Wd14OnnxTagger.EmitWorkerScript().Replace("\r\n", "\n");
        Assert(workerSrc.Contains("SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial"), "Worker script missing SPDX header");
        Assert(workerSrc.Contains("onnxruntime as ort"), "Worker script missing onnxruntime import");
        Assert(workerSrc.Contains("selected_tags.csv"), "Worker script missing selected_tags.csv loader");
        Assert(workerSrc.Contains("arr[:, :, ::-1]"), "Worker script missing RGB->BGR conversion");

        // Write worker script to temp dir and syntax-check via python py_compile if available.
        string pyFile = Path.Combine(root, "wd14_worker_check.py");
        File.WriteAllText(pyFile, workerSrc, new UTF8Encoding(false));
        var env = Wd14OnnxTagger.GetEnvironmentStatus();
        Assert(!string.IsNullOrWhiteSpace(env.VenvDirectory) && !string.IsNullOrWhiteSpace(env.PythonPath), "Env status paths invalid");

        // Parse JSON stdout with noisy prefix lines.
        string sampleStdout = """
            Downloading cache...
            {"caption":"1girl, solo, blue eyes, standing, outdoors","rating":"general (0.98)","characters":[{"tag":"test char","score":0.87}],"general_tags":[{"tag":"1girl","score":0.99},{"tag":"blue eyes","score":0.91}],"elapsed_ms":245,"provider":"CPUExecutionProvider"}
            """;
        var parsed = Wd14OnnxTagger.ParseSingleTestJson(sampleStdout, Path.Combine(root, "sample.png"), "SmilingWolf/wd-swinv2-tagger-v3");
        Assert(parsed.CleanedCaption == "1girl, solo, blue eyes, standing, outdoors", $"Unexpected caption: {parsed.CleanedCaption}");
        Assert(parsed.ResolvedModel.Contains("CPUExecutionProvider"), $"Missing provider in ResolvedModel: {parsed.ResolvedModel}");
        Assert(parsed.ElapsedMs == 245 && !parsed.WasRefusal, $"Unexpected latency/refusal: {parsed.ElapsedMs}ms, refused={parsed.WasRefusal}");
        Assert(parsed.RawOutput.Contains("Rating") && parsed.RawOutput.Contains("Character") && parsed.RawOutput.Contains("Tags"), $"Unexpected RawOutput: {parsed.RawOutput}");

        // Verify zero-copy seek-only POSIX tar caption enumeration skips binary image payloads cleanly.
        string tarPath = Path.Combine(root, "seek_test.tar");
        using (var fs = File.Create(tarPath))
        using (var tw = new PosixTarWriter(fs))
        {
            tw.WriteEntry("000001.png", new byte[12345]); // non-512-aligned binary payload
            tw.WriteEntry("000001.txt", Encoding.UTF8.GetBytes("cobalt mountain sunrise"));
            tw.WriteEntry("000002.jpg", new byte[4096]);  // exact 512-multiple payload
            tw.WriteEntry("000002.txt", Encoding.UTF8.GetBytes("neon cyberpunk skyline"));
            tw.WriteEntry("000003.json", Encoding.UTF8.GetBytes("{\"w\":256}"));
        }
        var caps = PosixTarWriter.EnumerateTextEntries(tarPath).ToList();
        Assert(caps.Count == 2 && caps[0] == "cobalt mountain sunrise" && caps[1] == "neon cyberpunk skyline",
            $"Seek-only tar text enumeration mismatch: [{string.Join(" | ", caps)}]");
    }

    private static void TestNativeAutogradGradients()
    {
        var rng = new Random(2026);
        float[] RandArr(int n, float s = 0.6f) => Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() * 2.0 - 1.0) * s)).ToArray();

        static void CheckGrad(string label, float[] targetArr, float[] analGrad, Func<double> evalScalar, float eps = 1e-3f, double maxRel = 2.5e-2, double absTol = 1.5e-3)
        {
            int checks = Math.Min(targetArr.Length, 12);
            int step = Math.Max(1, targetArr.Length / checks);
            for (int idx = 0; idx < targetArr.Length; idx += step)
            {
                float orig = targetArr[idx];
                targetArr[idx] = orig + eps;
                double fPlus = evalScalar();
                targetArr[idx] = orig - eps;
                double fMinus = evalScalar();
                targetArr[idx] = orig;

                double num = (fPlus - fMinus) / (2.0 * eps);
                double ana = analGrad[idx];
                double err = Math.Abs(num - ana);
                double denom = Math.Max(1.0, Math.Max(Math.Abs(num), Math.Abs(ana)));
                Assert(err <= absTol || (err / denom) <= maxRel,
                    $"{label}[{idx}] grad mismatch: analytical={ana:G6}, numerical={num:G6}, err={err:G4}");
            }
        }

        // 1. Conv2d 3x3 stride=2 (dX, dW, dB)
        {
            int inCh = 3, outCh = 4, h = 6, w = 6;
            float[] x = RandArr(inCh * h * w);
            var pw = new NativeParam("w", [outCh, inCh, 3, 3], RandArr(outCh * inCh * 9, 0.3f));
            var pb = new NativeParam("b", [outCh], RandArr(outCh, 0.2f));
            float[] y0 = NativeAutogradMath.Conv2dForward(x, inCh, h, w, pw, pb, outCh, 3, 2, 1, out int oh, out int ow);
            float[] proj = RandArr(y0.Length);
            double Eval() { float[] y = NativeAutogradMath.Conv2dForward(x, inCh, h, w, pw, pb, outCh, 3, 2, 1, out _, out _); return Enumerable.Range(0, y.Length).Sum(i => (double)y[i] * proj[i]); }
            float[] dX = NativeAutogradMath.Conv2dBackward(x, proj, inCh, h, w, pw, pb, outCh, 3, 2, 1);
            CheckGrad("Conv3x3s2.dX", x, dX, Eval);
            CheckGrad("Conv3x3s2.dW", pw.Data, pw.Grad, Eval);
            CheckGrad("Conv3x3s2.dB", pb.Data, pb.Grad, Eval);
        }

        // 2. GroupNorm + SiLU + UpsampleNearest2x
        {
            int ch = 4, h = 4, w = 4;
            float[] x = RandArr(ch * h * w);
            var gam = new NativeParam("g", [ch], RandArr(ch, 0.5f).Select(v => v + 1f).ToArray());
            var bet = new NativeParam("b", [ch], RandArr(ch, 0.2f));
            float[] y0 = NativeAutogradMath.UpsampleNearest2xForward(NativeAutogradMath.SiluForward(NativeAutogradMath.GroupNormForward(x, ch, h, w, gam, bet, out float[] gm, out float[] gis)), ch, h, w);
            float[] proj = RandArr(y0.Length);
            double Eval()
            {
                float[] gn = NativeAutogradMath.GroupNormForward(x, ch, h, w, gam, bet, out _, out _);
                float[] y = NativeAutogradMath.UpsampleNearest2xForward(NativeAutogradMath.SiluForward(gn), ch, h, w);
                return Enumerable.Range(0, y.Length).Sum(i => (double)y[i] * proj[i]);
            }
            float[] gnFwd = NativeAutogradMath.GroupNormForward(x, ch, h, w, gam, bet, out gm, out gis);
            float[] dUp = NativeAutogradMath.UpsampleNearest2xBackward(proj, ch, h, w);
            float[] dSi = NativeAutogradMath.SiluBackward(gnFwd, dUp);
            float[] dX = NativeAutogradMath.GroupNormBackward(x, dSi, ch, h, w, gam, bet, gm, gis);
            CheckGrad("GN+SiLU+Up.dX", x, dX, Eval);
            CheckGrad("GN+SiLU+Up.dGamma", gam.Data, gam.Grad, Eval);
            CheckGrad("GN+SiLU+Up.dBeta", bet.Data, bet.Grad, Eval);
        }

        // 3. HeadRmsNorm + 2D Axial RoPE + MultiHeadAttention (with mask)
        {
            int gh = 2, gw = 2, nTok = 4, numHeads = 2, hd = 4, d = numHeads * hd;
            var (cos, sin) = NativeAutogradMath.Build2dRope(gh, gw, hd, 10000f);
            float[] qRaw = RandArr(nTok * d), kRaw = RandArr(nTok * d), v = RandArr(nTok * d);
            var qnW = new NativeParam("qn", [hd], RandArr(hd, 0.3f).Select(x => x + 1f).ToArray());
            var knW = new NativeParam("kn", [hd], RandArr(hd, 0.3f).Select(x => x + 1f).ToArray());
            bool[] mask = [true, true, true, false];
            float scale = 1f / MathF.Sqrt(hd);
            float[] q = NativeAutogradMath.HeadRmsNormForward(qRaw, nTok, numHeads, hd, qnW, cos, sin, out float[] qi);
            float[] k = NativeAutogradMath.HeadRmsNormForward(kRaw, nTok, numHeads, hd, knW, cos, sin, out float[] ki);
            float[] aOut = NativeAutogradMath.MultiHeadAttentionForward(q, k, v, nTok, nTok, numHeads, hd, scale, mask, out float[] aw);
            float[] proj = RandArr(aOut.Length);
            double Eval()
            {
                float[] qq = NativeAutogradMath.HeadRmsNormForward(qRaw, nTok, numHeads, hd, qnW, cos, sin, out _);
                float[] kk = NativeAutogradMath.HeadRmsNormForward(kRaw, nTok, numHeads, hd, knW, cos, sin, out _);
                float[] oo = NativeAutogradMath.MultiHeadAttentionForward(qq, kk, v, nTok, nTok, numHeads, hd, scale, mask, out _);
                return Enumerable.Range(0, oo.Length).Sum(i => (double)oo[i] * proj[i]);
            }
            var (dQ, dK, dV) = NativeAutogradMath.MultiHeadAttentionBackward(q, k, v, aw, proj, nTok, nTok, numHeads, hd, scale);
            float[] dQRaw = NativeAutogradMath.HeadRmsNormBackward(qRaw, dQ, nTok, numHeads, hd, qnW, cos, sin, qi);
            float[] dKRaw = NativeAutogradMath.HeadRmsNormBackward(kRaw, dK, nTok, numHeads, hd, knW, cos, sin, ki);
            CheckGrad("RopeMHA.dQRaw", qRaw, dQRaw, Eval);
            CheckGrad("RopeMHA.dKRaw", kRaw, dKRaw, Eval);
            CheckGrad("RopeMHA.dV", v, dV, Eval);
            CheckGrad("RopeMHA.dQnW", qnW.Data, qnW.Grad, Eval);
            CheckGrad("RopeMHA.dKnW", knW.Data, knW.Grad, Eval);
        }

        // 4. VaeReconstructionLossForwardBackward (L1 + MSE + Sobel + BT.601 chroma + opponent hue + RGB moments)
        {
            int h = 8, w = 8;
            float[] pred = RandArr(3 * h * w, 0.4f);
            float[] target = RandArr(3 * h * w, 0.4f);
            NativeAutogradMath.VaeReconstructionLossForwardBackward(pred, target, h, w, 1.0f, out float[] dPred);
            double Eval() => NativeAutogradMath.VaeReconstructionLossForwardBackward(pred, target, h, w, 1.0f, out _);
            CheckGrad("VaeReconLoss.dPred", pred, dPred, Eval, eps: 5e-4f);
        }

        // 5. Full NativeCleanRoomVae end-to-end backward (encoder + quant + reparam + post_quant + MidAttn + decoder)
        {
            var vae = new NativeCleanRoomVae(latentChannels: 2, baseChannels: 4, downsampleFactor: 4, seed: 77);
            int res = 16;
            float[] img = RandArr(3 * res * res, 0.5f);
            float[] fixedEps = RandArr(2 * 4 * 4, 0.5f);
            vae.ZeroGrad();
            vae.ForwardAndBackward(img, res, res, klScale: 0.05f, gradScale: 1.0f, rng, out _, fixedEps);

            // Spot-check first encoder conv, quant_conv, post_quant_conv, and final decoder conv
            NativeParam[] spot = [vae.Parameters[0], vae.Parameters.First(p => p.Name == "quant_conv.weight"), vae.Parameters.First(p => p.Name == "post_quant_conv.weight"), vae.Parameters[^2]];
            foreach (var p in spot)
            {
                float[] savedGrad = (float[])p.Grad.Clone();
                CheckGrad($"VAE.{p.Name}", p.Data, savedGrad, () =>
                {
                    vae.ZeroGrad();
                    return vae.ForwardAndBackward(img, res, res, klScale: 0.05f, gradScale: 1.0f, rng, out _, fixedEps);
                }, eps: 2e-3f, maxRel: 4e-2, absTol: 3e-3);
            }
        }

        // 6. Full NativeCleanRoomTextEncoder + NativeHavenDiT end-to-end joint backward
        {
            var textEnc = new NativeCleanRoomTextEncoder(vocabSize: 16, hiddenDim: 16, depth: 1, numHeads: 2, maxTokens: 6, seed: 11);
            var dit = new NativeHavenDiT(latentChannels: 2, patchSize: 2, hiddenDim: 16, depth: 1, numHeads: 2, swiGluDim: 32, textDim: 16, maxTextTokens: 6, seed: 22);
            // Non-zero adaLN & final_layer so gradient flows cleanly through every path during finite-diff check
            foreach (var p in dit.Parameters)
            {
                if (p.Name.Contains("adaLN") || p.Name.Contains("final_layer"))
                {
                    float[] init = RandArr(p.Data.Length, 0.25f);
                    Buffer.BlockCopy(init, 0, p.Data, 0, init.Length * sizeof(float));
                }
            }

            int[] ids = [2, 5, 9, 3, 0, 0];
            bool[] msk = [true, true, true, true, false, false];
            float[] xLat = RandArr(2 * 4 * 4, 0.5f);
            float[] vTgt = RandArr(2 * 4 * 4, 0.5f);

            double EvalJoint()
            {
                float[] te = textEnc.Forward(ids, msk, out _, useEma: false);
                float[] vPred = dit.ForwardInference(xLat, 4, 4, 0.42f, te, msk, useEma: false);
                double sum = 0.0;
                for (int i = 0; i < vPred.Length; i++) { double df = vPred[i] - vTgt[i]; sum += df * df; }
                return sum / vPred.Length;
            }

            foreach (var p in dit.Parameters) p.ZeroGrad();
            foreach (var p in textEnc.Parameters) p.ZeroGrad();
            float[] txtOut = textEnc.Forward(ids, msk, out var txtCache, useEma: false);
            dit.ForwardAndBackward(xLat, 4, 4, 0.42f, txtOut, msk, vTgt, 1.0f, out float[] dTxt, out float[] dXLat);
            textEnc.Backward(txtCache, dTxt);

            CheckGrad("DiT.dXLatent", xLat, dXLat, EvalJoint, eps: 1e-3f, maxRel: 3e-2, absTol: 2e-3);
            NativeParam[] ditSpot =
            [
                dit.Parameters.First(p => p.Name == "patch_embed.weight"),
                dit.Parameters.First(p => p.Name == "t_embedder.mlp.0.weight"),
                dit.Parameters.First(p => p.Name == "blocks.0.self_attn.q_proj.weight"),
                dit.Parameters.First(p => p.Name == "blocks.0.cross_attn.k_proj.weight"),
                dit.Parameters.First(p => p.Name == "blocks.0.ffn.w_gate.weight"),
                dit.Parameters.First(p => p.Name == "blocks.0.adaLN_modulation.1.weight"),
                dit.Parameters.First(p => p.Name == "final_layer.linear.weight")
            ];
            foreach (var p in ditSpot)
            {
                float[] g = (float[])p.Grad.Clone();
                CheckGrad($"DiT.{p.Name}", p.Data, g, EvalJoint, eps: 1e-3f, maxRel: 3e-2, absTol: 2e-3);
            }
            NativeParam[] txtSpot =
            [
                textEnc.Parameters.First(p => p.Name == "token_emb.weight"),
                textEnc.Parameters.First(p => p.Name == "encoder.layers.0.self_attn.in_proj_weight"),
                textEnc.Parameters.First(p => p.Name == "final_norm.weight")
            ];
            foreach (var p in txtSpot)
            {
                float[] g = (float[])p.Grad.Clone();
                CheckGrad($"TextEnc.{p.Name}", p.Data, g, EvalJoint, eps: 1e-3f, maxRel: 3e-2, absTol: 2e-3);
            }
        }
    }

    private static async Task TestNativeImageDecoderAndWd14Async(string root)
    {
        // 1. Pure managed PNG encode -> decode exact pixel round-trip
        byte[] rgb = new byte[24 * 16 * 3];
        for (int y = 0; y < 16; y++)
            for (int x = 0; x < 24; x++)
            {
                int o = (y * 24 + x) * 3;
                rgb[o] = (byte)(x * 10);
                rgb[o + 1] = (byte)(y * 15);
                rgb[o + 2] = 200;
            }
        string pngPath = Path.Combine(root, "dec_roundtrip.png");
        NativePngWriter.WriteRgbPng(pngPath, 24, 16, rgb);
        var dec = NativeImageDecoder.DecodeFile(pngPath);
        Assert(dec.Width == 24 && dec.Height == 16 && dec.Rgb.SequenceEqual(rgb), "Managed PNG decode mismatch");

        // 2. SmartTransformToTrainingTensor + caption flip swap
        var (chw, _) = NativeImageDecoder.SmartTransformToTrainingTensor(dec, 32, new Random(7), smartAug: true);
        Assert(chw.Length == 3 * 32 * 32 && chw.All(v => v >= -1.01f && v <= 1.01f), "SmartTransform tensor shape/range invalid");
        string flippedCap = NativeAutogradMath.AugmentCaption("crimson circle on the left, cobalt square on the right", flipped: true, new Random(7), smartAug: false);
        Assert(flippedCap.Contains("on the right") && flippedCap.Contains("on the left"), $"Flip swap failed: {flippedCap}");

        // 3. WD14 NHWC BGR square-pad preprocessing
        float[] bgr = NativeImageDecoder.PreprocessForWd14(dec, 64);
        Assert(bgr.Length == 64 * 64 * 3 && bgr[0] == 255f && bgr[1] == 255f && bgr[2] == 255f, "WD14 white padding mismatch");

        // 4. Live Zero-Python Native C# ONNX Runtime WD14 v3 test (if onnxruntime + model already cached locally)
        string? ortLib = NativeOnnxWd14.TryFindExistingOrtLibrary();
        if (!string.IsNullOrWhiteSpace(ortLib))
        {
            string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            string snapRoot = Path.Combine(home, ".cache", "huggingface", "hub", "models--SmilingWolf--wd-swinv2-tagger-v3", "snapshots");
            if (Directory.Exists(snapRoot))
            {
                // Generate a synthetic procedural 256x256 calibration sphere PNG (100% synthetic!)
                var (calChw, _) = NativeAutogradMath.GenerateCalibrationSample(256, new Random(99), forDit: false);
                string synthPng = NativeAutogradMath.SaveSampleGridPng([calChw], null, 256, 256, Path.Combine(root, "wd14_synth_sphere.png"));
                var prev = await Wd14OnnxTagger.TestSingleImageAsync(synthPng, new Wd14TaggerOptions { GeneralThreshold = 0.15, IncludeRating = true });
                Assert(prev.ResolvedModel.Contains("Native C# ORT", StringComparison.OrdinalIgnoreCase),
                    $"Expected Zero-Python Native C# ORT execution, got: {prev.ResolvedModel}");
                Assert(!string.IsNullOrWhiteSpace(prev.RawOutput) && prev.ElapsedMs > 0,
                    $"Expected live WD14 native inference scores, got empty output ({prev.ElapsedMs} ms)");
                Console.WriteLine($"    [Live Native C# WD14 ORT] {prev.ResolvedModel} | {prev.ElapsedMs} ms | caption: '{prev.CleanedCaption}'");
            }
        }
    }

    private static async Task TestNativeScratchTrainerEndToEndAsync(string root)
    {
        string projDir = Path.Combine(root, "zero_python_e2e_proj");
        string rawDir = Path.Combine(root, "zero_python_raw");
        string shardsDir = Path.Combine(projDir, "shards");
        Directory.CreateDirectory(rawDir);

        // 1. Create 8 synthetic calibration PNGs + .txt captions and shard them into POSIX .tar
        var rng = new Random(1234);
        for (int i = 0; i < 8; i++)
        {
            var (chw, cap) = NativeAutogradMath.GenerateCalibrationSample(64, rng, forDit: i >= 4);
            string imgPath = Path.Combine(rawDir, $"sample_{i:D2}.png");
            NativeAutogradMath.SaveSampleGridPng([chw], null, 64, 64, imgPath);
            File.WriteAllText(Path.ChangeExtension(imgPath, ".txt"), cap);
        }

        var shardSummary = await DatasetFoundry.CurateAndShardAsync(new DatasetFoundryOptions
        {
            InputDirectory = rawDir,
            OutputShardsDirectory = shardsDir,
            TargetResolution = 32,
            MinShortSide = 32,
            SamplesPerShard = 4
        });
        Assert(shardSummary.KeptSamples == 8 && shardSummary.Shards.Count == 2, "Expected 8 synthetic samples packed into 2 shards");

        // 2. Initialize tiny Clean-Room project (32px, VAE bc=8 ds=4, DiT D=32 L=2 H=4, Text D=32 L=1 H=4)
        var profile = DitBlueprint.CreatePreset(DitPreset.Micro, FoundryMode.CleanRoomScratch, ComputeTarget.LocalGpuOrCpu, "zero_py_demo") with
        {
            ProjectDir = projDir,
            RawImagesDir = rawDir,
            VaeBaseChannels = 8,
            VaeDownsampleFactor = 4,
            VaeLatentChannels = 4,
            VaeTrainSteps = 6,
            VaeLearningRate = 1e-3,
            CleanRoomVocabSize = 256,
            CleanRoomTextDim = 32,
            CleanRoomTextDepth = 1,
            CleanRoomTextHeads = 4,
            HiddenDim = 32,
            Depth = 2,
            NumHeads = 4,
            PatchSize = 2,
            MaxTextTokens = 16,
            ValidationEverySteps = 3,
            CheckpointEverySteps = 2,
            Stages =
            [
                new ProgressiveStageSpec
                {
                    Name = "stage1_32_micro",
                    Resolution = 32,
                    Steps = 4,
                    MicroBatchSize = 2,
                    GradAccum = 1,
                    LearningRate = 1e-3
                }
            ]
        };
        ScratchDitEmitter.Emit(profile, projDir);

        // 3. Phase 1 VAE Graceful Stop at step 2 -> Resume to step 6 (100% Native C#, ZERO Python!)
        var vaeEvents = new List<TrainingTelemetryEvent>();
        var vaeTel = new Progress<TrainingTelemetryEvent>(ev =>
        {
            lock (vaeEvents) vaeEvents.Add(ev);
            if (ev.EventType == "step" && ev.Step == 2)
                FoundryRuntime.RequestGracefulStop(projDir);
        });
        int rcStop = await FoundryRuntime.RunTrainingAsync(new TrainingRunOptions
        {
            ProjectDirectory = projDir,
            Phase = "vae",
            Engine = TrainingEnginePreference.NativeCSharp,
            MaxStepsOverride = 6,
            BatchSizeOverride = 2
        }, null, vaeTel);
        Assert(rcStop == 0, $"Expected rc=0 on graceful stop, got {rcStop}");
        Assert(File.Exists(Path.Combine(projDir, "out", "zero_py_demo_vae_latest.safetensors")), "Missing VAE latest checkpoint after graceful stop");
        Assert(File.Exists(Path.Combine(projDir, "out", "checkpoints", "zero_py_demo_vae_latest_opt.bin")), "Missing VAE native optimizer state");

        // Resume to completion (step 3 -> 6)
        var vaeResumeEvents = new List<TrainingTelemetryEvent>();
        int rcVae = await FoundryRuntime.RunTrainingAsync(new TrainingRunOptions
        {
            ProjectDirectory = projDir,
            Phase = "vae",
            Engine = TrainingEnginePreference.NativeCSharp,
            MaxStepsOverride = 6,
            BatchSizeOverride = 2
        }, null, new Progress<TrainingTelemetryEvent>(ev => { lock (vaeResumeEvents) vaeResumeEvents.Add(ev); }));
        Assert(rcVae == 0, $"Native C# VAE resume failed with rc={rcVae}");
        string vaeFinal = Path.Combine(projDir, "out", "zero_py_demo_vae.safetensors");
        Assert(File.Exists(vaeFinal), "Missing completed Native C# VAE checkpoint");
        Assert(File.Exists(Path.Combine(projDir, "out", "samples", "vae_step_000006.png")), "Missing VAE step 6 validation sample grid");

        var hist = FoundryRuntime.LoadMetricsHistory(projDir, "vae", 0);
        Assert(hist.Count >= 6 && hist[^1].Color is { ColorAccuracyPct: >= 0 }, $"Expected >=6 persisted VAE metrics with color telemetry, got {hist.Count}");
        Assert(hist[^1].Loss < hist[0].Loss, $"Expected Native C# VAE loss to decrease (step1={hist[0].Loss:0.0000}, step6={hist[^1].Loss:0.0000})");

        // 4. Phase 2 DiT + Joint CleanRoomTextEncoder (100% Native C#, ZERO Python!)
        int rcDit = await FoundryRuntime.RunTrainingAsync(new TrainingRunOptions
        {
            ProjectDirectory = projDir,
            Phase = "dit",
            Stage = 1,
            Engine = TrainingEnginePreference.NativeCSharp,
            MaxStepsOverride = 4,
            BatchSizeOverride = 2
        });
        Assert(rcDit == 0, $"Native C# DiT training failed with rc={rcDit}");
        Assert(File.Exists(Path.Combine(projDir, "out", "zero_py_demo_stage1_ema.safetensors")), "Missing Native C# DiT EMA checkpoint");
        Assert(File.Exists(Path.Combine(projDir, "out", "zero_py_demo_stage1_text_ema.safetensors")), "Missing Native C# TextEncoder EMA checkpoint");
        Assert(File.Exists(Path.Combine(projDir, "out", "tokenizer.json")), "Missing tokenizer.json");

        // 5. Generate brand-new PNG directly from Native C#-trained weights (ZERO Python!)
        string genPng = await FoundryRuntime.RunGenerateAsync(new GenerateImageOptions
        {
            ProjectDirectory = projDir,
            Prompt = "crimson red circle on cobalt blue background",
            Steps = 4,
            CfgScale = 3.0,
            Resolution = 32,
            Seed = 77
        });
        var genProbe = DatasetFoundry.ProbeImageFile(genPng);
        Assert(genProbe.IsStaticImage && genProbe.Format == FoundryMediaFormat.Png && genProbe.Width == 32 && genProbe.Height == 32,
            $"Native generation from Native C#-trained model produced invalid PNG: {genProbe.ErrorReason}");

        // 6. Package into portable single-file HavenBundle + GGUF Q8_0 and generate directly from HavenBundle!
        string bundleSt = Path.Combine(projDir, "out", "zero_py_demo_bundle.safetensors");
        string bundleGguf = Path.Combine(projDir, "out", "zero_py_demo-q8_0.gguf");
        var pkg = ModelPackager.PackageProject(new ModelPackageOptions
        {
            ProjectDirectory = projDir,
            OutputSafeTensorsPath = bundleSt,
            OutputGgufPath = bundleGguf,
            GgufQuant = GgufQuantType.Q8_0
        });
        Assert(pkg.IncludedDit && pkg.IncludedVae && pkg.IncludedTextEncoder && pkg.EmbeddedTokenizer && File.Exists(bundleGguf),
            "Failed to package Native C#-trained project into HavenBundle + GGUF");

        string genFromBundle = await FoundryRuntime.RunGenerateAsync(new GenerateImageOptions
        {
            ProjectDirectory = bundleSt,
            Prompt = "vibrant rainbow spectrum gradient",
            Steps = 3,
            CfgScale = 2.5,
            Resolution = 32,
            Seed = 88
        });
        var bundleProbe = DatasetFoundry.ProbeImageFile(genFromBundle);
        Assert(bundleProbe.IsStaticImage && bundleProbe.Width == 32 && bundleProbe.Height == 32,
            "Failed to generate image from packaged HavenBundle");
    }

    private static void TestNativeGpuComputeAndSpirv()
    {
        // 1. Native GPU probe must succeed cleanly on any machine (GPU or headless CPU server)
        var info = NativeGpuCompute.Probe();
        Assert(!string.IsNullOrWhiteSpace(info.DeviceName), "NativeGpuCompute.Probe() returned empty device name");
        Console.WriteLine($"    [NativeGpuCompute] Detected: {info.Kind} | {info.DeviceName} ({info.DriverDetail})");

        // 2. Validate emitted SPIR-V 1.3 SGEMM compute shader binary structure across all 3 modes (NN, NT, TN)
        for (int mode = 0; mode <= 2; mode++)
        {
            uint[] spirv = NativeGpuCompute.SpirvSgemmBuilder.BuildSgemmComputeShader(mode);
            Assert(spirv.Length >= 80, $"SPIR-V mode {mode} too short ({spirv.Length} words)");
            Assert(spirv[0] == NativeGpuCompute.SpirvSgemmBuilder.SpirvMagic, $"SPIR-V mode {mode} bad magic: 0x{spirv[0]:X8}");
            Assert(spirv[1] == 0x00010300u, $"SPIR-V mode {mode} expected version 1.3, got 0x{spirv[1]:X8}");
            Assert(spirv[3] >= 50, $"SPIR-V mode {mode} suspicious ID bound {spirv[3]}");
            Assert(spirv[4] == 0u, $"SPIR-V mode {mode} schema word must be 0");

            // Walk every SPIR-V instruction word-by-word and verify exact framing + required opcodes
            bool sawCapabilityShader = false, sawEntryPointGlCompute = false, sawFuncEnd = false;
            int pos = 5;
            while (pos < spirv.Length)
            {
                uint word = spirv[pos];
                int wc = (int)(word >> 16);
                ushort op = (ushort)(word & 0xFFFFu);
                Assert(wc >= 1 && pos + wc <= spirv.Length, $"SPIR-V mode {mode} corrupted instruction framing at word {pos} (wc={wc}, len={spirv.Length})");
                if (op == 17 && wc >= 2 && spirv[pos + 1] == 1) sawCapabilityShader = true; // OpCapability Shader
                if (op == 15 && wc >= 3 && spirv[pos + 1] == 5) sawEntryPointGlCompute = true; // OpEntryPoint GLCompute
                if (op == 56) sawFuncEnd = true; // OpFunctionEnd
                pos += wc;
            }
            Assert(pos == spirv.Length, $"SPIR-V mode {mode} did not terminate on exact word boundary");
            Assert(sawCapabilityShader && sawEntryPointGlCompute && sawFuncEnd,
                $"SPIR-V mode {mode} missing required ops (shader={sawCapabilityShader}, glCompute={sawEntryPointGlCompute}, fnEnd={sawFuncEnd})");
        }
    }

    private static void TestPatchGanLaplacianShiftAndBuckets()
    {
        var rng = new Random(2026);
        float[] RandArr(int n, float scale = 0.5f)
        {
            float[] a = new float[n];
            for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
            return a;
        }

        void CheckGrad(string label, float[] targetArr, float[] analGrad, Func<double> evalScalar, float eps = 1e-3f, double maxRel = 3e-2, double absTol = 2e-3)
        {
            int stride = Math.Max(1, targetArr.Length / 10);
            for (int idx = 0; idx < targetArr.Length; idx += stride)
            {
                float orig = targetArr[idx];
                targetArr[idx] = orig + eps;
                double fPlus = evalScalar();
                targetArr[idx] = orig - eps;
                double fMinus = evalScalar();
                targetArr[idx] = orig;

                double num = (fPlus - fMinus) / (2.0 * eps);
                double ana = analGrad[idx];
                double err = Math.Abs(num - ana);
                double denom = Math.Max(1.0, Math.Max(Math.Abs(num), Math.Abs(ana)));
                Assert(err <= absTol || (err / denom) <= maxRel,
                    $"{label}[{idx}] grad mismatch: analytical={ana:G6}, numerical={num:G6}, err={err:G4}");
            }
        }

        // 1. LeakyReLU finite-difference gradient check
        {
            float[] x = [-0.8f, -0.25f, 0.3f, 0.9f, -1.2f, 0.15f];
            float[] proj = RandArr(x.Length);
            float[] dX = NativeAutogradMath.LeakyReluBackward(x, proj, 0.2f);
            double Eval()
            {
                float[] y = NativeAutogradMath.LeakyReluForward(x, 0.2f);
                return Enumerable.Range(0, y.Length).Sum(i => (double)y[i] * proj[i]);
            }
            CheckGrad("LeakyRelu.dX", x, dX, Eval, eps: 1e-3f);
        }

        // 2. NativePatchDiscriminator Generator adversarial gradient & D.Parameters.Grad isolation
        {
            var disc = new NativePatchDiscriminator(seed: 99);
            int h = 16, w = 16;
            float[] fake = RandArr(3 * h * w, 0.5f);
            float[] real = RandArr(3 * h * w, 0.5f);

            // Seed D.Grad with a sentinel and verify GeneratorAdversarialForwardBackward leaves it untouched!
            disc.ZeroGrad();
            disc.Parameters[0].Grad[0] = 7.25f;
            float advW = 0.05f;
            _ = disc.GeneratorAdversarialForwardBackward(fake, h, w, advW, gradScale: 1.0f, out float[] dFake);
            Assert(MathF.Abs(disc.Parameters[0].Grad[0] - 7.25f) < 1e-6f && disc.Parameters[1].Grad.All(v => v == 0f),
                "GeneratorAdversarialForwardBackward must not mutate discriminator parameter gradients!");

            double EvalGenAdv()
            {
                float[] logits = disc.Forward(fake, h, w, out _);
                return advW * (-logits.Average());
            }
            CheckGrad("PatchGAN.GenAdv.dFake", fake, dFake, EvalGenAdv, eps: 1e-3f, maxRel: 4e-2, absTol: 2e-3);

            // Verify Hinge discriminator parameter gradients numerically
            disc.ZeroGrad();
            disc.HingeDiscriminatorStepBackward(real, fake, h, w, gradScale: 1.0f);
            double EvalHinge()
            {
                float[] rl = disc.Forward(real, h, w, out _);
                float[] fl = disc.Forward(fake, h, w, out _);
                double rL = rl.Average(v => Math.Max(0.0, 1.0 - v));
                double fL = fl.Average(v => Math.Max(0.0, 1.0 + v));
                return 0.5 * (rL + fL);
            }
            var headW = disc.Parameters.First(p => p.Name == "disc.head.weight");
            var c1W = disc.Parameters.First(p => p.Name == "disc.c1.weight");
            CheckGrad("PatchGAN.Hinge.headW", headW.Data, (float[])headW.Grad.Clone(), EvalHinge, eps: 1e-3f, maxRel: 4e-2, absTol: 2e-3);
            CheckGrad("PatchGAN.Hinge.c1W", c1W.Data, (float[])c1W.Grad.Clone(), EvalHinge, eps: 1e-3f, maxRel: 4e-2, absTol: 2e-3);
        }

        // 3. SD3 / FLUX Resolution-Dependent Timestep Shift invariants
        {
            Assert(MathF.Abs(NativeAutogradMath.ApplyResolutionTimestepShift(0.5f, 64) - 0.5f) < 1e-6f, "Shift should be identity at 64 tokens");
            Assert(MathF.Abs(NativeAutogradMath.ApplyResolutionTimestepShift(0.5f, 256) - 0.5f) < 1e-6f, "Shift should be identity at 256 tokens");
            float s1024 = NativeAutogradMath.ApplyResolutionTimestepShift(0.5f, 1024); // alpha=2 -> 2*0.5/(1+0.5) = 0.6667
            float s4096 = NativeAutogradMath.ApplyResolutionTimestepShift(0.5f, 4096); // alpha=4 -> 4*0.5/(1+1.5) = 0.8000
            Assert(MathF.Abs(s1024 - (2f / 3f)) < 1e-4f, $"Expected 0.6667 at 1024 tokens, got {s1024}");
            Assert(MathF.Abs(s4096 - 0.8f) < 1e-4f, $"Expected 0.8000 at 4096 tokens, got {s4096}");
            float prev = -1f;
            for (int i = 0; i <= 20; i++)
            {
                float cur = NativeAutogradMath.ApplyResolutionTimestepShift(i / 20f, 1024);
                Assert(cur > prev, $"Timestep shift must be strictly monotonic ({prev} -> {cur})");
                prev = cur;
            }
        }

        // 4. Area-preserving multi-aspect buckets + 16-ch Clean-Room preset check
        {
            var buckets = NativeImageDecoder.GetAspectBuckets(512, align: 16);
            Assert(buckets.Length >= 5, $"Expected >=5 aspect buckets at 512px, got {buckets.Length}");
            foreach (var (bw, bh) in buckets)
                Assert(bw % 16 == 0 && bh % 16 == 0, $"Aspect bucket {bw}x{bh} not aligned to 16");
            var (pw, ph) = NativeImageDecoder.SnapToAspectBucket(600, 900, 512, align: 16);
            Assert(ph > pw, $"Portrait 600x900 should snap to portrait bucket, got {pw}x{ph}");
            var (lw, lh) = NativeImageDecoder.SnapToAspectBucket(1200, 800, 512, align: 16);
            Assert(lw > lh, $"Landscape 1200x800 should snap to landscape bucket, got {lw}x{lh}");

            var p16 = DitBlueprint.CreatePreset(DitPreset.Small, FoundryMode.CleanRoomScratch, ComputeTarget.LocalGpuOrCpu, "cr16_test", cleanRoomVaeChannels: 16);
            Assert(p16.LatentChannels == 16 && p16.EnableVaePatchGan && p16.EnableAspectBucketing, "16-ch Clean-Room preset flags invalid");
        }
    }

    private static async Task TestCleanRoom16ChPrecacheAspectBucketEndToEndAsync(string root)
    {
        string projDir = Path.Combine(root, "cr16_precache_ar_proj");
        string rawDir = Path.Combine(root, "cr16_raw");
        string shardsDir = Path.Combine(projDir, "shards");
        Directory.CreateDirectory(rawDir);

        // 1. Create 6 mixed aspect-ratio synthetic PNGs (2 portrait 48x64, 2 landscape 64x48, 2 square 64x64)
        var rng = new Random(9876);
        (int W, int H, string Cap)[] specs =
        [
            (48, 64, "tall portrait crimson sphere on cobalt background"),
            (48, 64, "vertical portrait golden gradient with crisp edges"),
            (64, 48, "wide landscape emerald stripes on ivory background"),
            (64, 48, "horizontal landscape rainbow spectrum gradient"),
            (64, 64, "square centered cyan circle on navy background"),
            (64, 64, "square high contrast checkerboard pattern")
        ];
        for (int i = 0; i < specs.Length; i++)
        {
            var (w, h, cap) = specs[i];
            byte[] rgb = new byte[w * h * 3];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    int o = (y * w + x) * 3;
                    rgb[o + 0] = (byte)Math.Clamp((x * 255) / Math.Max(1, w - 1), 0, 255);
                    rgb[o + 1] = (byte)Math.Clamp((y * 255) / Math.Max(1, h - 1), 0, 255);
                    rgb[o + 2] = (byte)((i * 40 + 60) & 255);
                }
            string imgPath = Path.Combine(rawDir, $"ar_{i:D2}.png");
            NativePngWriter.WriteRgbPng(imgPath, w, h, rgb);
            File.WriteAllText(Path.ChangeExtension(imgPath, ".txt"), cap);
        }

        var shardSummary = await DatasetFoundry.CurateAndShardAsync(new DatasetFoundryOptions
        {
            InputDirectory = rawDir,
            OutputShardsDirectory = shardsDir,
            TargetResolution = 32,
            MinShortSide = 32,
            SamplesPerShard = 3
        });
        Assert(shardSummary.KeptSamples == 6, $"Expected 6 mixed-aspect images sharded, got {shardSummary.KeptSamples}");

        // 2. Initialize 16-ch Clean-Room project with PatchGAN + Aspect Bucketing ON
        var profile = DitBlueprint.CreatePreset(DitPreset.Micro, FoundryMode.CleanRoomScratch, ComputeTarget.LocalGpuOrCpu, "cr16_ar_demo", cleanRoomVaeChannels: 16) with
        {
            ProjectDir = projDir,
            RawImagesDir = rawDir,
            VaeBaseChannels = 8,
            VaeDownsampleFactor = 4,
            VaeLatentChannels = 16,
            VaeTrainSteps = 4,
            VaeLearningRate = 1e-3,
            EnableVaePatchGan = true,
            EnableAspectBucketing = true,
            CleanRoomVocabSize = 256,
            CleanRoomTextDim = 32,
            CleanRoomTextDepth = 1,
            CleanRoomTextHeads = 4,
            HiddenDim = 32,
            Depth = 2,
            NumHeads = 4,
            PatchSize = 2,
            MaxTextTokens = 16,
            ValidationEverySteps = 4,
            CheckpointEverySteps = 4,
            Stages =
            [
                new ProgressiveStageSpec
                {
                    Name = "stage1_32_cr16",
                    Resolution = 32,
                    Steps = 3,
                    MicroBatchSize = 2,
                    GradAccum = 1,
                    LearningRate = 1e-3
                }
            ]
        };
        ScratchDitEmitter.Emit(profile, projDir);

        // 3. Full pipeline (Phase 1 16-ch VAE + PatchGAN + Aspect Buckets -> Auto .dflat FP16 Pre-Cache -> Phase 2 DiT from .dflat cache!)
        var logs = new List<string>();
        int rcAll = await FoundryRuntime.RunTrainingAsync(new TrainingRunOptions
        {
            ProjectDirectory = projDir,
            Phase = "all",
            Stage = 1,
            Engine = TrainingEnginePreference.NativeCSharp,
            MaxStepsOverride = 3,
            BatchSizeOverride = 2
        }, new Progress<string>(l => { lock (logs) logs.Add(l); }));
        Assert(rcAll == 0, $"16-ch full pipeline failed with rc={rcAll}");

        string outDir = Path.Combine(projDir, "out");
        string cacheDir = NativeLatentCache.GetCacheDirectory(outDir, 32, aspectBucketing: true);
        string vaePath = Path.Combine(outDir, "cr16_ar_demo_vae.safetensors");
        Assert(NativeLatentCache.TryLoadValidManifest(cacheDir, vaePath, 32, aspectBucketing: true, out var manifest) && manifest is not null,
            "Auto-built .dflat FP16 latent cache manifest was missing or invalid");
        Assert(manifest!.LatentChannels == 16 && manifest.TotalSamples == 6 && manifest.HasFlipTwins && manifest.BucketCounts.Count >= 2,
            $"Unexpected .dflat manifest: ch={manifest.LatentChannels}, samples={manifest.TotalSamples}, flips={manifest.HasFlipTwins}, buckets={manifest.BucketCounts.Count}");
        Assert(logs.Any(l => l.Contains("Mounted FP16 .dflat latent cache", StringComparison.OrdinalIgnoreCase)),
            "Expected Phase 2 DiT to mount the auto-built .dflat FP16 latent cache");

        // 4. Generate rectangular PORTRAIT (24x40) and LANDSCAPE (40x24) PNGs natively in C# (Zero Python!)
        string portraitPng = await FoundryRuntime.RunGenerateAsync(new GenerateImageOptions
        {
            ProjectDirectory = projDir,
            Prompt = "tall portrait crimson sphere",
            Steps = 3,
            CfgScale = 3.0,
            Width = 24,
            Height = 40,
            Seed = 101
        });
        var pProbe = DatasetFoundry.ProbeImageFile(portraitPng);
        Assert(pProbe.IsStaticImage && pProbe.Width == 24 && pProbe.Height == 40,
            $"Expected 24x40 portrait PNG, got {pProbe.Width}x{pProbe.Height} ({pProbe.ErrorReason})");

        string landscapePng = await FoundryRuntime.RunGenerateAsync(new GenerateImageOptions
        {
            ProjectDirectory = projDir,
            Prompt = "wide landscape emerald stripes",
            Steps = 3,
            CfgScale = 3.0,
            Width = 40,
            Height = 24,
            Seed = 102
        });
        var lProbe = DatasetFoundry.ProbeImageFile(landscapePng);
        Assert(lProbe.IsStaticImage && lProbe.Width == 40 && lProbe.Height == 24,
            $"Expected 40x24 landscape PNG, got {lProbe.Width}x{lProbe.Height} ({lProbe.ErrorReason})");

        // 5. Package 16-ch model into HavenBundle + GGUF Q8_0
        string bundleSt = Path.Combine(outDir, "cr16_ar_demo_bundle.safetensors");
        string bundleGguf = Path.Combine(outDir, "cr16_ar_demo-q8_0.gguf");
        var pkg = ModelPackager.PackageProject(new ModelPackageOptions
        {
            ProjectDirectory = projDir,
            OutputSafeTensorsPath = bundleSt,
            OutputGgufPath = bundleGguf,
            GgufQuant = GgufQuantType.Q8_0
        });
        Assert(pkg.IncludedDit && pkg.IncludedVae && pkg.IncludedTextEncoder && File.Exists(bundleGguf),
            "Failed to package 16-ch Clean-Room model into HavenBundle + GGUF");
    }

    private static void WriteSyntheticSafeTensors(
        string path,
        Dictionary<string, (string Dtype, long[] Shape, float[] Values)> tensors,
        Dictionary<string, string>? metadata = null)
    {
        var hdr = new Dictionary<string, object>();
        if (metadata is not null && metadata.Count > 0) hdr["__metadata__"] = metadata;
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
