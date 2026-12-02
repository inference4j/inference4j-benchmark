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
import io.github.inference4j.multimodal.ClipClassifier;
import io.github.inference4j.vision.Classification;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.util.List;

public class ClipBenchmark implements Benchmark {

    private static final List<String> LABELS = List.of("a photo of a cat", "a photo of a dog", "a photo of a car");

    private List<Classification> lastResult;

    @Override
    public String name() {
        return "clip";
    }

    @Override
    public String displayName() {
        return "CLIP ViT-B/32";
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        BufferedImage image = loadImage("/fixtures/cat.jpg");

        BenchmarkConfig config = new BenchmarkConfig(
                "inference4j/clip-vit-base-patch32",
                "CLIP ViT-B/32",
                "zero-shot-image-classification",
                "cat.jpg (decoded) + 3 candidate labels; timed: preprocessing, image encoder, text encoder, "
                        + "softmax; JPEG decoding excluded",
                "cpu",
                warmupRuns,
                measuredRuns);

        return BenchmarkHarness.runBenchmark(config,
                () -> ClipClassifier.builder().sessionOptions(Threads.PINNED).build(),
                model -> lastResult = model.classify(image, LABELS));
    }

    @Override
    public String verify() {
        if (lastResult == null || lastResult.isEmpty()) {
            return "FAIL: no classifications returned";
        }
        String topLabel = lastResult.get(0).label().toLowerCase();
        if (topLabel.contains("cat")) {
            return "PASS: top label = " + lastResult.get(0).label()
                    + " (confidence: " + String.format("%.3f", lastResult.get(0).confidence()) + ")";
        }
        return "FAIL: top label = " + lastResult.get(0).label() + " (expected cat)";
    }

    private static BufferedImage loadImage(String resource) {
        try {
            return ImageIO.read(ClipBenchmark.class.getResourceAsStream(resource));
        } catch (IOException e) {
            throw new RuntimeException("Failed to load fixture: " + resource, e);
        }
    }
}
