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

package io.github.inference4j.benchmark.detection;

import com.fasterxml.jackson.databind.ObjectMapper;
import io.github.inference4j.benchmark.BenchmarkConfig;
import io.github.inference4j.benchmark.BenchmarkHarness;
import io.github.inference4j.benchmark.BenchmarkResult;
import io.github.inference4j.vision.BoundingBox;
import io.github.inference4j.vision.Detection;
import io.github.inference4j.vision.ObjectDetector;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Issue #191: CPU latency and COCO detections for one object detector preset per JVM.
 *
 * <p>Latency: {@code detect(image)} with the preset's defaults (preprocessing and decoding included, JPEG decoding
 * excluded), cycling over the first {@code --latency-images} images of the subset. COCO: every image of the subset
 * with {@code --conf} and the reference IoU, at most 100 detections, written as COCO results JSON (category ids are
 * COCO-91 ids) for {@code python/coco191/evaluate.py}. Latency JSONs go to {@code ../results} (the repository
 * {@code results/} folder when run from {@code java/}).
 *
 * <pre>
 * ./gradlew runDetectors --args="--preset dfine-small --mode both --coco-dir DIR --list ../results/coco191/val2017-subset-500.tsv --dets-dir DIR"
 * </pre>
 */
public final class DetectorBenchmarkRunner {

    /** COCO-80 class index to COCO-91 category id. */
    static final int[] COCO80_TO_91 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
            23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53,
            54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85,
            86, 87, 88, 89, 90};

    private DetectorBenchmarkRunner() {
    }

    record Image(int id, String fileName) {
    }

    public static void main(String[] args) throws IOException {
        String presetKey = null;
        String mode = "both";
        Path cocoDir = null;
        Path list = null;
        Path detsDir = null;
        Path outputDir = Path.of("../results");
        int warmup = 10;
        int runs = 100;
        int latencyImages = 10;
        float conf = 0.025f;
        int maxDetections = 100;
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--preset" -> presetKey = args[++i];
                case "--mode" -> mode = args[++i];
                case "--coco-dir" -> cocoDir = Path.of(args[++i]);
                case "--list" -> list = Path.of(args[++i]);
                case "--dets-dir" -> detsDir = Path.of(args[++i]);
                case "--output-dir" -> outputDir = Path.of(args[++i]);
                case "--warmup" -> warmup = Integer.parseInt(args[++i]);
                case "--runs" -> runs = Integer.parseInt(args[++i]);
                case "--latency-images" -> latencyImages = Integer.parseInt(args[++i]);
                case "--conf" -> conf = Float.parseFloat(args[++i]);
                case "--max-det" -> maxDetections = Integer.parseInt(args[++i]);
                default -> throw new IllegalArgumentException("Unknown argument: " + args[i]);
            }
        }
        if (presetKey == null || cocoDir == null || list == null) {
            throw new IllegalArgumentException("--preset, --coco-dir and --list are required");
        }
        DetectorPreset preset = DetectorPreset.byKey(presetKey);
        List<Image> images = readList(list);
        Path imageDir = cocoDir.resolve("val2017");

        if (mode.equals("latency") || mode.equals("both")) {
            latency(preset, images.subList(0, Math.min(latencyImages, images.size())), imageDir, warmup, runs,
                    outputDir);
        }
        if (mode.equals("coco") || mode.equals("both")) {
            if (detsDir == null) {
                throw new IllegalArgumentException("--dets-dir is required for the COCO run");
            }
            coco(preset, images, imageDir, conf, maxDetections, detsDir);
        }
    }

    private static void latency(DetectorPreset preset, List<Image> images, Path imageDir, int warmup, int runs,
                                Path outputDir) throws IOException {
        List<BufferedImage> decoded = new ArrayList<>();
        for (Image image : images) {
            decoded.add(read(imageDir.resolve(image.fileName())));
        }
        BenchmarkConfig config = new BenchmarkConfig(
                preset.modelId,
                preset.preset,
                "object-detection",
                String.format("COCO val2017 subset, first %d images cycled (ids %d..%d), %dx%d input, "
                                + "preprocessing and decoding included, JPEG decoding excluded, preset defaults, "
                                + "ORT intra-op 4 / inter-op 1",
                        images.size(), images.get(0).id(), images.get(images.size() - 1).id(),
                        preset.inputSize, preset.inputSize),
                "cpu",
                warmup,
                runs);
        int[] next = {0};
        BenchmarkResult result = BenchmarkHarness.runBenchmark(config,
                () -> preset.build(DetectorPreset.DEFAULT_MAX_DETECTIONS),
                (ObjectDetector detector) -> detector.detect(decoded.get(next[0]++ % decoded.size())));
        BenchmarkHarness.saveResult(result, outputDir);
    }

    private static void coco(DetectorPreset preset, List<Image> images, Path imageDir, float conf,
                             int maxDetections, Path detsDir) throws IOException {
        List<Map<String, Object>> results = new ArrayList<>();
        List<String> failed = new ArrayList<>();
        long start = System.nanoTime();
        try (ObjectDetector detector = preset.build(maxDetections)) {
            for (Image image : images) {
                BufferedImage decoded;
                try {
                    decoded = read(imageDir.resolve(image.fileName()));
                } catch (IOException e) {
                    failed.add(image.fileName() + ": " + e.getMessage());
                    continue;
                }
                for (Detection d : detector.detect(decoded, conf, preset.referenceIou)) {
                    BoundingBox b = d.box();
                    Map<String, Object> row = new LinkedHashMap<>();
                    row.put("image_id", image.id());
                    row.put("category_id", COCO80_TO_91[d.classIndex()]);
                    row.put("bbox", new double[]{round(b.x1()), round(b.y1()), round(b.x2() - b.x1()),
                            round(b.y2() - b.y1())});
                    row.put("score", d.confidence());
                    results.add(row);
                }
            }
        } catch (Exception e) {
            throw new IOException(e);
        }
        Files.createDirectories(detsDir);
        Path out = detsDir.resolve(preset.key + "_inference4j.json");
        new ObjectMapper().writeValue(out.toFile(), results);
        System.out.printf("COCO %s: %d images, %d detections, %.1f s, conf %.3f, IoU %.2f, max %d -> %s%n",
                preset.key, images.size() - failed.size(), results.size(), (System.nanoTime() - start) / 1e9,
                conf, preset.referenceIou, maxDetections, out);
        if (!failed.isEmpty()) {
            System.out.println("Unreadable images: " + failed);
        }
    }

    private static BufferedImage read(Path path) throws IOException {
        BufferedImage image = ImageIO.read(path.toFile());
        if (image == null) {
            throw new IOException("ImageIO could not decode " + path);
        }
        return image;
    }

    private static List<Image> readList(Path list) throws IOException {
        List<Image> images = new ArrayList<>();
        for (String line : Files.readAllLines(list)) {
            if (line.isBlank()) {
                continue;
            }
            String[] parts = line.split("\t");
            images.add(new Image(Integer.parseInt(parts[0]), parts[1]));
        }
        return images;
    }

    private static double round(float value) {
        return Math.round(value * 1000.0) / 1000.0;
    }
}
