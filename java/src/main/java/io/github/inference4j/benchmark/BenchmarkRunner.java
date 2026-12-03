/*
 * Copyright 2026 the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package io.github.inference4j.benchmark;

import io.github.inference4j.benchmark.benchmarks.*;

import java.io.IOException;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.Supplier;

public class BenchmarkRunner {

    private static final Map<String, Supplier<Benchmark>> REGISTRY = new LinkedHashMap<>();

    static {
        REGISTRY.put("resnet", ResNetBenchmark::new);
        REGISTRY.put("efficientnet", EfficientNetBenchmark::new);
        REGISTRY.put("craft", CraftBenchmark::new);
        REGISTRY.put("clip", ClipBenchmark::new);
        REGISTRY.put("wav2vec2", Wav2Vec2Benchmark::new);
        REGISTRY.put("silero", SileroVadBenchmark::new);
        REGISTRY.put("sentence-embed", SentenceEmbedBenchmark::new);
        REGISTRY.put("reranker", RerankerBenchmark::new);
        REGISTRY.put("text-classify", TextClassifyBenchmark::new);
        // Vision
        REGISTRY.put("rtmo", RtmoBenchmark::new);
        REGISTRY.put("sam2", Sam2Benchmark::new);
        REGISTRY.put("ocr", OcrBenchmark::new);
        // Text
        REGISTRY.put("zero-shot", ZeroShotBenchmark::new);
        REGISTRY.put("prompt-injection", PromptInjectionBenchmark::new);
        REGISTRY.put("gliner", GlinerBenchmark::small);
        REGISTRY.put("gliner-pii", GlinerBenchmark::pii);
        REGISTRY.put("punctuation", PunctuationBenchmark::new);
        REGISTRY.put("marian", GenerationBenchmark::marian);
        REGISTRY.put("flan-t5", GenerationBenchmark::flanT5);
        REGISTRY.put("gpt2", GenerationBenchmark::gpt2);
        // Speech recognition
        REGISTRY.put("moonshine-tiny", () -> new MoonshineBenchmark("tiny"));
        REGISTRY.put("moonshine-small", () -> new MoonshineBenchmark("small"));
        // Text to speech
        for (String variant : new String[] {"sentence", "paragraph"}) {
            REGISTRY.put("kitten-" + variant, () -> new SpeechSynthesisBenchmark("kitten", variant));
            REGISTRY.put("kokoro-" + variant, () -> new SpeechSynthesisBenchmark("kokoro", variant));
            REGISTRY.put("phonemizer-" + variant, () -> new PhonemizerBenchmark(variant));
        }
    }

    public static void main(String[] args) {
        int warmup = 5;
        int runs = 50;
        double warmupSeconds = 2.0;
        String outputDir = "../results";
        String benchmarkName = "all";
        boolean json = false;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--warmup" -> warmup = Integer.parseInt(args[++i]);
                case "--runs" -> runs = Integer.parseInt(args[++i]);
                case "--warmup-seconds" -> warmupSeconds = Double.parseDouble(args[++i]);
                case "--output-dir" -> outputDir = args[++i];
                case "--benchmark" -> benchmarkName = args[++i];
                case "--json" -> json = true;
                default -> {
                    System.err.println("Unknown argument: " + args[i]);
                    printUsage();
                    System.exit(1);
                }
            }
        }

        Map<String, Supplier<Benchmark>> toRun;
        if ("all".equals(benchmarkName)) {
            toRun = REGISTRY;
        } else {
            Supplier<Benchmark> supplier = REGISTRY.get(benchmarkName);
            if (supplier == null) {
                System.err.printf("Unknown benchmark: %s%n", benchmarkName);
                System.err.printf("Available: %s%n", String.join(", ", REGISTRY.keySet()));
                System.exit(1);
                return;
            }
            toRun = Map.of(benchmarkName, supplier);
        }

        BenchmarkHarness.setMinWarmupSeconds(warmupSeconds);
        System.out.printf("Running %d benchmark(s) with at least %d warm-up runs and %.1f s of warm-up, "
                + "%d measured runs%n%n", toRun.size(), warmup, warmupSeconds, runs);

        Map<String, BenchmarkResult> results = new LinkedHashMap<>();
        Map<String, String> failures = new LinkedHashMap<>();

        for (var entry : toRun.entrySet()) {
            String name = entry.getKey();
            try {
                Benchmark benchmark = entry.getValue().get();
                System.out.printf("=== %s (%s) ===%n", benchmark.displayName(), name);

                BenchmarkResult result = benchmark.run(warmup, runs);
                results.put(name, result);

                BenchmarkHarness.saveResult(result, Path.of(outputDir));

                if (json) {
                    System.out.println(BenchmarkHarness.toJson(result));
                }

                String verification = benchmark.verify();
                System.out.println("  Verify: " + verification);
                System.out.println();
            } catch (Exception e) {
                System.err.printf("FAILED: %s - %s%n%n", name, e.getMessage());
                failures.put(name, e.getMessage());
            }
        }

        printSummary(results, failures);
    }

    private static void printSummary(Map<String, BenchmarkResult> results,
                                      Map<String, String> failures) {
        System.out.println("=== Summary ===");
        System.out.printf("%-20s %-12s %-12s %-12s%n", "Benchmark", "Load (ms)", "Median (ms)", "p95 (ms)");
        System.out.println("-".repeat(60));

        for (var entry : results.entrySet()) {
            BenchmarkResult r = entry.getValue();
            System.out.printf("%-20s %-12.1f %-12.3f %-12.3f%n",
                    entry.getKey(),
                    r.getLoadSeconds() * 1000,
                    r.getStatistics().medianSeconds() * 1000,
                    r.getStatistics().p95Seconds() * 1000);
        }

        if (!failures.isEmpty()) {
            System.out.println();
            System.out.println("Failed:");
            for (var entry : failures.entrySet()) {
                System.out.printf("  %s: %s%n", entry.getKey(), entry.getValue());
            }
        }
    }

    private static void printUsage() {
        System.err.println("Usage: BenchmarkRunner [options]");
        System.err.println("  --warmup N       Number of warmup runs (default: 5)");
        System.err.println("  --runs N         Number of measured runs (default: 50)");
        System.err.println("  --warmup-seconds S  Minimum warm-up time in seconds (default: 2)");
        System.err.println("  --output-dir DIR Output directory (default: ../results)");
        System.err.println("  --benchmark NAME Run specific benchmark (default: all)");
        System.err.println("  --json           Print JSON to stdout");
        System.err.printf("  Available benchmarks: %s%n", String.join(", ", REGISTRY.keySet()));
    }
}
