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

package io.github.inference4j.benchmark.benchmarks;

import io.github.inference4j.benchmark.*;
import io.github.inference4j.vision.Detection;
import io.github.inference4j.vision.YoloV8Detector;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.util.List;

public class YoloV8Benchmark implements Benchmark {

    private List<Detection> lastResult;

    @Override
    public String name() {
        return "yolov8";
    }

    @Override
    public String displayName() {
        return "YOLOv8n";
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        BufferedImage image = loadImage("/fixtures/cat.jpg");

        BenchmarkConfig config = new BenchmarkConfig(
                "inference4j/yolov8n",
                "YOLOv8n",
                "object-detection",
                "cat.jpg (640x640 letterboxed)",
                "cpu",
                warmupRuns,
                measuredRuns);

        return BenchmarkHarness.runBenchmark(config,
                () -> YoloV8Detector.builder().build(),
                model -> lastResult = model.detect(image));
    }

    @Override
    public String verify() {
        if (lastResult == null || lastResult.isEmpty()) {
            return "FAIL: no detections returned";
        }
        boolean hasCat = lastResult.stream()
                .anyMatch(d -> d.label().equalsIgnoreCase("cat"));
        if (hasCat) {
            return "PASS: detected cat (" + lastResult.size() + " total detections)";
        }
        return "FAIL: no cat detected, labels: " +
                lastResult.stream().map(Detection::label).distinct().toList();
    }

    private static BufferedImage loadImage(String resource) {
        try {
            return ImageIO.read(YoloV8Benchmark.class.getResourceAsStream(resource));
        } catch (IOException e) {
            throw new RuntimeException("Failed to load fixture: " + resource, e);
        }
    }
}
