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
import io.github.inference4j.nlp.DistilBertTextClassifier;
import io.github.inference4j.nlp.TextClassification;

import java.util.List;

public class TextClassifyBenchmark implements Benchmark {

    private static final String INPUT_TEXT = "I love this movie, it was absolutely fantastic!";

    private List<TextClassification> lastResult;

    @Override
    public String name() {
        return "text-classify";
    }

    @Override
    public String displayName() {
        return "DistilBERT SST-2";
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        BenchmarkConfig config = new BenchmarkConfig(
                "inference4j/distilbert-base-uncased-finetuned-sst-2-english",
                "DistilBERT SST-2",
                "text-classification",
                "8-word sentence; timed: tokenization, inference, softmax",
                "cpu",
                warmupRuns,
                measuredRuns);

        return BenchmarkHarness.runBenchmark(config,
                () -> DistilBertTextClassifier.builder().sessionOptions(Threads.PINNED).build(),
                model -> lastResult = model.classify(INPUT_TEXT));
    }

    @Override
    public String verify() {
        if (lastResult == null || lastResult.isEmpty()) {
            return "FAIL: no classifications returned";
        }
        String topLabel = lastResult.get(0).label();
        if ("POSITIVE".equalsIgnoreCase(topLabel)) {
            return "PASS: label = " + topLabel
                    + " (confidence: " + String.format("%.4f", lastResult.get(0).confidence()) + ")";
        }
        return "FAIL: top label = " + topLabel + " (expected POSITIVE)";
    }
}
