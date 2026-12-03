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
import io.github.inference4j.nlp.DebertaZeroShotClassifier;
import io.github.inference4j.nlp.TextClassification;

import java.util.List;

public class ZeroShotBenchmark implements Benchmark {

    private List<TextClassification> lastResult;

    @Override
    public String name() {
        return "zero-shot";
    }

    @Override
    public String displayName() {
        return "DeBERTa-v3-base zero-shot v2.0-c";
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        BenchmarkConfig config = new BenchmarkConfig(
                "inference4j/deberta-v3-base-zeroshot-v2.0-c",
                "DeBERTa-v3-base zero-shot v2.0-c",
                "zero-shot-classification",
                "13-word sentence + 3 candidate labels, template \"This text is about {}.\", single-label; timed: "
                        + "tokenization of 3 text/hypothesis pairs, inference, softmax over the entailment logits",
                "cpu",
                warmupRuns,
                measuredRuns);
        return BenchmarkHarness.runBenchmark(config,
                () -> DebertaZeroShotClassifier.base().sessionOptions(Threads.PINNED).build(),
                model -> lastResult = model.classify(Inputs.ZERO_SHOT_TEXT, Inputs.ZERO_SHOT_LABELS));
    }

    @Override
    public String verify() {
        if (lastResult == null || lastResult.isEmpty()) {
            return "FAIL: no classification";
        }
        TextClassification top = lastResult.get(0);
        String detail = "top label = " + top.label() + " (" + String.format("%.4f", top.confidence()) + "), all "
                + lastResult;
        return (top.label().equals("technology") ? "PASS: " : "FAIL: ") + detail;
    }
}
