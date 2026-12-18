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

package io.github.inference4j.benchmark.recognition;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import io.github.inference4j.benchmark.BenchmarkConfig;
import io.github.inference4j.benchmark.BenchmarkHarness;
import io.github.inference4j.benchmark.BenchmarkResult;
import io.github.inference4j.vision.RecognizedText;
import io.github.inference4j.vision.TextRecognizer;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Issue #128: one text line recognizer per JVM on IAM handwriting lines.
 *
 * <p>The lines are the RGB PNG files and {@code lines.json} that {@code python/iam128/make_subset.py} writes.
 * Read: every line through {@code recognize(image)}, text and confidence written to
 * {@code <out-dir>/<preset>_inference4j.json} for {@code python/iam128/evaluate.py}; the texts stay out of the
 * repository, as the lines do. Latency: {@code recognize(image)} cycling over the first {@code --latency-lines}
 * lines (preprocessing and decoding included, PNG decoding excluded), written to {@code ../results}.
 *
 * <pre>
 * ./gradlew runRecognizers --args="--preset trocr-small-handwritten --mode both --lines-dir DIR --out-dir DIR"
 * </pre>
 */
public final class RecognizerBenchmarkRunner {

    private static final ObjectMapper MAPPER = new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT);

    private RecognizerBenchmarkRunner() {
    }

    record Line(int index, int width, int height) {
    }

    public static void main(String[] args) throws IOException {
        String presetKey = null;
        String mode = "both";
        Path linesDir = null;
        Path outDir = null;
        Path outputDir = Path.of("../results");
        int warmup = 5;
        int runs = 50;
        int latencyLines = 10;
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--preset" -> presetKey = args[++i];
                case "--mode" -> mode = args[++i];
                case "--lines-dir" -> linesDir = Path.of(args[++i]);
                case "--out-dir" -> outDir = Path.of(args[++i]);
                case "--output-dir" -> outputDir = Path.of(args[++i]);
                case "--warmup" -> warmup = Integer.parseInt(args[++i]);
                case "--runs" -> runs = Integer.parseInt(args[++i]);
                case "--latency-lines" -> latencyLines = Integer.parseInt(args[++i]);
                default -> throw new IllegalArgumentException("Unknown argument: " + args[i]);
            }
        }
        if (presetKey == null || linesDir == null) {
            throw new IllegalArgumentException("--preset and --lines-dir are required");
        }
        RecognizerPreset preset = RecognizerPreset.byKey(presetKey);
        List<Line> lines = readLines(linesDir);

        if (mode.equals("read") || mode.equals("both")) {
            if (outDir == null) {
                throw new IllegalArgumentException("--out-dir is required to read the lines");
            }
            read(preset, lines, linesDir, outDir);
        }
        if (mode.equals("latency") || mode.equals("both")) {
            latency(preset, lines.subList(0, Math.min(latencyLines, lines.size())), linesDir, warmup, runs,
                    outputDir);
        }
    }

    private static void read(RecognizerPreset preset, List<Line> lines, Path linesDir, Path outDir)
            throws IOException {
        List<Map<String, Object>> results = new ArrayList<>();
        long start = System.nanoTime();
        try (TextRecognizer recognizer = preset.build()) {
            for (Line line : lines) {
                RecognizedText read = recognizer.recognize(image(linesDir, line));
                Map<String, Object> row = new LinkedHashMap<>();
                row.put("index", line.index());
                row.put("text", read.text());
                row.put("confidence", read.confidence());
                results.add(row);
            }
        }
        Files.createDirectories(outDir);
        Path out = outDir.resolve(preset.key + "_inference4j.json");
        MAPPER.writeValue(out.toFile(), results);
        System.out.printf("Read %s: %d lines, %.1f s -> %s%n", preset.key, lines.size(),
                (System.nanoTime() - start) / 1e9, out);
    }

    private static void latency(RecognizerPreset preset, List<Line> lines, Path linesDir, int warmup, int runs,
                                Path outputDir) throws IOException {
        List<BufferedImage> decoded = new ArrayList<>();
        for (Line line : lines) {
            decoded.add(image(linesDir, line));
        }
        BenchmarkConfig config = new BenchmarkConfig(
                preset.modelId,
                preset.preset,
                "text-recognition",
                String.format("IAM test lines, first %d of the sample cycled (%d-%d x %d px, decoded); timed: "
                                + "recognize(image) with the preset's defaults (resize, inference, decoding); PNG "
                                + "decoding excluded; ORT intra-op 4 / inter-op 1",
                        lines.size(), lines.stream().mapToInt(Line::width).min().orElse(0),
                        lines.stream().mapToInt(Line::width).max().orElse(0), lines.get(0).height()),
                "cpu",
                warmup,
                runs);
        int[] next = {0};
        BenchmarkResult result = BenchmarkHarness.runBenchmark(config, preset::build,
                (TextRecognizer recognizer) -> recognizer.recognize(decoded.get(next[0]++ % decoded.size())));
        BenchmarkHarness.saveResult(result, outputDir);
    }

    private static BufferedImage image(Path linesDir, Line line) throws IOException {
        Path file = linesDir.resolve("lines").resolve(String.format("%04d.png", line.index()));
        BufferedImage image = ImageIO.read(file.toFile());
        if (image == null) {
            throw new IOException("ImageIO could not decode " + file);
        }
        return image;
    }

    private static List<Line> readLines(Path linesDir) throws IOException {
        List<Line> lines = new ArrayList<>();
        for (JsonNode line : MAPPER.readTree(linesDir.resolve("lines.json").toFile())) {
            lines.add(new Line(line.get("index").asInt(), line.get("width").asInt(), line.get("height").asInt()));
        }
        return lines;
    }
}
