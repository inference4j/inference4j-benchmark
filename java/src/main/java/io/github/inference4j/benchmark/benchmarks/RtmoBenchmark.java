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
import io.github.inference4j.vision.Pose;
import io.github.inference4j.vision.RtmoPoseDetector;

import java.awt.image.BufferedImage;
import java.util.List;

public class RtmoBenchmark implements Benchmark {

    private List<Pose> lastResult;

    @Override
    public String name() {
        return "rtmo";
    }

    @Override
    public String displayName() {
        return "RTMO-s";
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        BufferedImage image = Inputs.image(Inputs.PERSON_IMAGE);
        BenchmarkConfig config = new BenchmarkConfig(
                "inference4j/rtmo-s-coco",
                "RTMO-s (COCO, 640x640)",
                "pose-estimation",
                "skier.jpg 640x425 (decoded), letterboxed to 640x640; timed: preprocessing, inference, score filter "
                        + "and rescaling; JPEG decoding excluded",
                "cpu",
                warmupRuns,
                measuredRuns);
        return BenchmarkHarness.runBenchmark(config,
                () -> RtmoPoseDetector.s().sessionOptions(Threads.PINNED).build(),
                model -> lastResult = model.detect(image));
    }

    @Override
    public String verify() {
        if (lastResult == null || lastResult.isEmpty()) {
            return "FAIL: no pose detected";
        }
        Pose pose = lastResult.get(0);
        return "PASS: " + lastResult.size() + " pose(s), first " + pose.person().box() + " score "
                + String.format("%.3f", pose.person().confidence()) + ", " + pose.keypoints().size() + " keypoints";
    }
}
