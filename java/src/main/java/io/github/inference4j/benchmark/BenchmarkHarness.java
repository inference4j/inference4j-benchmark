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

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.PropertyNamingStrategies;
import com.fasterxml.jackson.databind.SerializationFeature;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.time.ZoneOffset;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;
import java.util.function.Supplier;

public final class BenchmarkHarness {

    private static final ObjectMapper MAPPER = new ObjectMapper()
            .setPropertyNamingStrategy(PropertyNamingStrategies.SNAKE_CASE)
            .enable(SerializationFeature.INDENT_OUTPUT);

    private static volatile double minWarmupSeconds = 0;

    private BenchmarkHarness() {
    }

    /** Minimum warm-up time on top of the warm-up run count (default 0; the per-model runner sets 2 s). */
    public static void setMinWarmupSeconds(double seconds) {
        minWarmupSeconds = seconds;
    }

    public static <T> BenchmarkResult runBenchmark(BenchmarkConfig config,
                                                    Supplier<T> loadFn,
                                                    Consumer<T> inferFn) {
        System.out.printf("Loading %s...%n", config.modelName());
        long loadStart = System.nanoTime();
        T model = loadFn.get();
        double loadSeconds = round((System.nanoTime() - loadStart) / 1_000_000_000.0);
        System.out.printf("  Loaded in %.3f s%n", loadSeconds);

        // Warm-up: at least warmupRuns calls and at least minWarmupSeconds, so the JIT has compiled the
        // per-call Java code (tokenizers, pre- and postprocessing) even for millisecond-scale models
        System.out.printf("  Warming up (at least %d runs and %.1f s)...%n", config.warmupRuns(), minWarmupSeconds);
        int warmupDone = 0;
        long warmupEnd = System.nanoTime() + (long) (minWarmupSeconds * 1_000_000_000L);
        while (warmupDone < config.warmupRuns() || System.nanoTime() < warmupEnd) {
            inferFn.accept(model);
            warmupDone++;
        }
        System.out.printf("  Warm-up runs: %d%n", warmupDone);

        // Measured runs
        System.out.printf("  Measuring (%d runs)...%n", config.measuredRuns());
        List<RunResult> runs = new ArrayList<>();
        for (int i = 0; i < config.measuredRuns(); i++) {
            long start = System.nanoTime();
            inferFn.accept(model);
            double seconds = round((System.nanoTime() - start) / 1_000_000_000.0);
            runs.add(new RunResult(i + 1, seconds));
            System.out.printf("    Run %d: %.3f ms%n", i + 1, seconds * 1000);
        }

        // Close model if AutoCloseable
        if (model instanceof AutoCloseable closeable) {
            try {
                closeable.close();
            } catch (Exception e) {
                System.err.println("Warning: failed to close model: " + e.getMessage());
            }
        }

        Statistics statistics = computeStatistics(runs);
        Map<String, Object> metadata = collectMetadata();

        metadata.put("min_warmup_seconds", minWarmupSeconds);
        BenchmarkResult result = new BenchmarkResult(config, loadSeconds, runs, statistics, metadata);
        result.setWarmupRuns(warmupDone);

        System.out.printf("  Mean: %.3f ms | Trimmed mean: %.3f ms | Std: %.3f ms | Median: %.3f ms | p95: %.3f ms%n",
                statistics.meanSeconds() * 1000,
                statistics.trimmedMeanSeconds() * 1000,
                statistics.stdSeconds() * 1000,
                statistics.medianSeconds() * 1000,
                statistics.p95Seconds() * 1000);

        return result;
    }

    public static void saveResult(BenchmarkResult result, Path outputDir) throws IOException {
        Files.createDirectories(outputDir);
        String slug = result.getInference4jModelId().replace("/", "_");
        if (result.getVariant() != null) {
            slug += "-" + result.getVariant();
        }
        Path file = outputDir.resolve(slug + "_inference4j.json");
        MAPPER.writeValue(file.toFile(), result);
        System.out.printf("  Saved: %s%n", file);
    }

    public static String toJson(BenchmarkResult result) throws IOException {
        return MAPPER.writeValueAsString(result);
    }

    static Statistics computeStatistics(List<RunResult> runs) {
        double[] times = runs.stream().mapToDouble(RunResult::seconds).toArray();
        int n = times.length;

        double sum = 0;
        double min = Double.MAX_VALUE;
        double max = Double.MIN_VALUE;
        for (double t : times) {
            sum += t;
            if (t < min) min = t;
            if (t > max) max = t;
        }
        double mean = round(sum / n);

        // Trimmed mean: drop min and max if >= 3 runs
        double trimmedMean;
        if (n >= 3) {
            double trimmedSum = sum - min - max;
            trimmedMean = round(trimmedSum / (n - 2));
        } else {
            trimmedMean = mean;
        }

        // Sample standard deviation
        double std;
        if (n <= 1) {
            std = 0.0;
        } else {
            double variance = 0;
            for (double t : times) {
                variance += (t - (sum / n)) * (t - (sum / n));
            }
            std = round(Math.sqrt(variance / (n - 1)));
        }

        double[] sorted = times.clone();
        java.util.Arrays.sort(sorted);
        double median = n % 2 == 1 ? sorted[n / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
        // Nearest-rank percentile: the smallest value with at least 95% of the runs at or below it
        double p95 = sorted[Math.max(0, (int) Math.ceil(0.95 * n) - 1)];

        return new Statistics(mean, trimmedMean, std, round(min), round(max), round(median), round(p95));
    }

    private static Map<String, Object> collectMetadata() {
        Map<String, Object> metadata = new LinkedHashMap<>();
        metadata.put("java_version", System.getProperty("java.version"));
        metadata.put("java_vendor", System.getProperty("java.vendor"));
        metadata.put("jvm", System.getProperty("java.vm.name") + " " + System.getProperty("java.vm.version"));

        try {
            Class<?> ortEnv = Class.forName("ai.onnxruntime.OrtEnvironment");
            var method = ortEnv.getMethod("getApiVersion");
            metadata.put("onnxruntime_api_version", method.invoke(null).toString());
        } catch (Exception ignored) {
        }
        try {
            Package ort = Class.forName("ai.onnxruntime.OrtEnvironment").getPackage();
            if (ort != null && ort.getImplementationVersion() != null) {
                metadata.put("onnxruntime_version", ort.getImplementationVersion());
            }
        } catch (Exception ignored) {
        }
        String inference4jVersion = System.getProperty("inference4j.version");
        if (inference4jVersion == null) {
            try {
                Package pkg = Class.forName("io.github.inference4j.InferenceSession").getPackage();
                inference4jVersion = pkg != null ? pkg.getImplementationVersion() : null;
            } catch (Exception ignored) {
            }
        }
        if (inference4jVersion != null) {
            metadata.put("inference4j_version", inference4jVersion);
        }
        if (System.getProperty("inference4j.repository") != null) {
            metadata.put("inference4j_repository", System.getProperty("inference4j.repository"));
        }

        metadata.put("ort_intra_op_threads", Threads.INTRA_OP);
        metadata.put("ort_inter_op_threads", Threads.INTER_OP);
        metadata.putAll(SystemInfo.collect());
        metadata.put("timestamp", DateTimeFormatter.ISO_INSTANT.format(Instant.now().atOffset(ZoneOffset.UTC)));
        return metadata;
    }

    private static double round(double value) {
        return Math.round(value * 1_000_000.0) / 1_000_000.0;
    }
}
