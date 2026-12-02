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
import io.github.inference4j.vision.Classification;
import io.github.inference4j.vision.EfficientNetClassifier;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.util.List;

public class EfficientNetBenchmark implements Benchmark {

    private List<Classification> lastResult;

    @Override
    public String name() {
        return "efficientnet";
    }

    @Override
    public String displayName() {
        return "EfficientNet-Lite4";
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        BufferedImage image = loadImage("/fixtures/cat.jpg");

        BenchmarkConfig config = new BenchmarkConfig(
                "inference4j/efficientnet-lite4",
                "EfficientNet-Lite4",
                "image-classification",
                "cat.jpg (decoded), 224x224 NHWC; timed: preprocessing, inference, top-5; JPEG decoding excluded",
                "cpu",
                warmupRuns,
                measuredRuns);

        return BenchmarkHarness.runBenchmark(config,
                () -> EfficientNetClassifier.builder().sessionOptions(Threads.PINNED).build(),
                model -> lastResult = model.classify(image));
    }

    @Override
    public String verify() {
        if (lastResult == null || lastResult.isEmpty()) {
            return "FAIL: no classifications returned";
        }
        String topLabel = lastResult.get(0).label().toLowerCase();
        if (topLabel.contains("tabby") || topLabel.contains("cat") || topLabel.contains("tiger")) {
            return "PASS: top label = " + lastResult.get(0).label();
        }
        return "FAIL: top label = " + lastResult.get(0).label() + " (expected cat-related)";
    }

    private static BufferedImage loadImage(String resource) {
        try {
            return ImageIO.read(EfficientNetBenchmark.class.getResourceAsStream(resource));
        } catch (IOException e) {
            throw new RuntimeException("Failed to load fixture: " + resource, e);
        }
    }
}
