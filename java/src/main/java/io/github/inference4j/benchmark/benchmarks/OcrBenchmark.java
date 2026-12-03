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
import io.github.inference4j.vision.OcrPipeline;
import io.github.inference4j.vision.PaddleTextDetector;
import io.github.inference4j.vision.PaddleTextRecognizer;
import io.github.inference4j.vision.TextLine;

import java.awt.image.BufferedImage;
import java.util.List;
import java.util.stream.Collectors;

public class OcrBenchmark implements Benchmark {

    private List<TextLine> lastResult;

    @Override
    public String name() {
        return "ocr";
    }

    @Override
    public String displayName() {
        return "PP-OCRv6 tiny (det + rec)";
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        BufferedImage image = Inputs.image(Inputs.TEXT_IMAGE);
        BenchmarkConfig config = new BenchmarkConfig(
                "inference4j/pp-ocrv6-tiny-det",
                "PP-OCRv6 tiny OCR pipeline",
                "ocr",
                "text.jpg 853x480 (decoded); timed: OcrPipeline.read with the tiny detector and tiny recognizer "
                        + "(detection preprocessing, inference, box extraction, crop and recognition of every line, "
                        + "CTC decoding); JPEG decoding excluded",
                "cpu",
                warmupRuns,
                measuredRuns);
        BenchmarkResult result = BenchmarkHarness.runBenchmark(config,
                () -> OcrPipeline.builder()
                        .detector(PaddleTextDetector.tiny().sessionOptions(Threads.PINNED).build())
                        .recognizer(PaddleTextRecognizer.tiny().sessionOptions(Threads.PINNED).build())
                        .build(),
                model -> lastResult = model.read(image));
        result.setOutputMetrics(java.util.Map.of("lines", lastResult.size(),
                "output_text", lastResult.stream().map(TextLine::text).collect(Collectors.joining(" | "))));
        return result;
    }

    @Override
    public String verify() {
        if (lastResult == null || lastResult.isEmpty()) {
            return "FAIL: no text read";
        }
        return "PASS: " + lastResult.size() + " line(s): \"" + Inputs.truncate(
                lastResult.stream().map(TextLine::text).collect(Collectors.joining(" | ")), 80) + "\"";
    }
}
