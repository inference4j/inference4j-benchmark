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
import io.github.inference4j.vision.Prompt;
import io.github.inference4j.vision.Sam2Segmenter;
import io.github.inference4j.vision.SegmentationMask;

import java.awt.image.BufferedImage;

public class Sam2Benchmark implements Benchmark {

    private SegmentationMask lastResult;

    @Override
    public String name() {
        return "sam2";
    }

    @Override
    public String displayName() {
        return "SAM 2.1 Hiera Tiny";
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        BufferedImage image = Inputs.image(Inputs.CAT_IMAGE);
        Prompt prompt = Prompt.point(Inputs.SAM2_POINT[0], Inputs.SAM2_POINT[1]);
        BenchmarkConfig config = new BenchmarkConfig(
                "inference4j/sam2.1-hiera-tiny",
                "SAM 2.1 Hiera Tiny",
                "promptable-segmentation",
                "cat.jpg 320x320 (decoded) + one foreground point; timed: encode (resize to 1024x1024, "
                        + "normalization, image encoder) and segment (prompt encoder + mask decoder, best mask "
                        + "upscaled to 320x320); JPEG decoding excluded",
                "cpu",
                warmupRuns,
                measuredRuns);
        return BenchmarkHarness.runBenchmark(config,
                () -> Sam2Segmenter.builder().sessionOptions(Threads.PINNED).build(),
                model -> lastResult = model.segment(model.encode(image), prompt));
    }

    @Override
    public String verify() {
        if (lastResult == null) {
            return "FAIL: no mask";
        }
        int area = 0;
        for (boolean[] row : lastResult.mask()) {
            for (boolean b : row) {
                area += b ? 1 : 0;
            }
        }
        double fraction = area / (double) (lastResult.width() * lastResult.height());
        String detail = String.format("mask %dx%d, %.1f%% of the image, score %.3f", lastResult.width(),
                lastResult.height(), fraction * 100, lastResult.score());
        return (fraction > 0.05 && fraction < 0.95 ? "PASS: " : "FAIL: ") + detail;
    }
}
