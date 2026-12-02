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
import io.github.inference4j.vision.CraftTextDetector;
import io.github.inference4j.vision.TextRegion;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.util.List;

public class CraftBenchmark implements Benchmark {

    private List<TextRegion> lastResult;

    @Override
    public String name() {
        return "craft";
    }

    @Override
    public String displayName() {
        return "CRAFT MLT-25K";
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        BufferedImage image = loadImage("/fixtures/text.jpg");

        BenchmarkConfig config = new BenchmarkConfig(
                "inference4j/craft-mlt-25k",
                "CRAFT MLT-25K",
                "text-detection",
                "text.jpg 853x480 (decoded), resized to 1280x720, padded to 1280x736; timed: preprocessing, "
                        + "inference, box decoding; JPEG decoding excluded",
                "cpu",
                warmupRuns,
                measuredRuns);

        return BenchmarkHarness.runBenchmark(config,
                () -> CraftTextDetector.builder().sessionOptions(Threads.PINNED).build(),
                model -> lastResult = model.detect(image));
    }

    @Override
    public String verify() {
        if (lastResult == null || lastResult.isEmpty()) {
            return "FAIL: no text regions detected";
        }
        return "PASS: detected " + lastResult.size() + " text region(s)";
    }

    private static BufferedImage loadImage(String resource) {
        try {
            return ImageIO.read(CraftBenchmark.class.getResourceAsStream(resource));
        } catch (IOException e) {
            throw new RuntimeException("Failed to load fixture: " + resource, e);
        }
    }
}
