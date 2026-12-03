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
import io.github.inference4j.nlp.GlinerEntityRecognizer;
import io.github.inference4j.nlp.NamedEntity;

import java.util.List;
import java.util.stream.Collectors;

/** GLiNER small v2.1 (general entities) or GLiNER PII base v1.0, with explicit labels. */
public class GlinerBenchmark implements Benchmark {

    private final boolean pii;
    private List<NamedEntity> lastResult;

    private GlinerBenchmark(boolean pii) {
        this.pii = pii;
    }

    public static GlinerBenchmark small() {
        return new GlinerBenchmark(false);
    }

    public static GlinerBenchmark pii() {
        return new GlinerBenchmark(true);
    }

    @Override
    public String name() {
        return pii ? "gliner-pii" : "gliner";
    }

    @Override
    public String displayName() {
        return pii ? "GLiNER PII base v1.0" : "GLiNER small v2.1";
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        String text = pii ? Inputs.PII_TEXT : Inputs.NER_TEXT;
        List<String> labels = pii ? Inputs.PII_LABELS : Inputs.NER_LABELS;
        BenchmarkConfig config = new BenchmarkConfig(
                pii ? "inference4j/gliner-pii-base-v1.0" : "inference4j/gliner-small-v2.1",
                displayName(),
                "named-entity-recognition",
                (pii ? "12-word sentence" : "17-word sentence") + " + 3 labels (" + String.join(", ", labels)
                        + "), threshold 0.5; timed: word splitting, tokenization, inference, span decoding and "
                        + "greedy overlap removal",
                "cpu",
                warmupRuns,
                measuredRuns);
        return BenchmarkHarness.runBenchmark(config,
                () -> (pii ? GlinerEntityRecognizer.pii() : GlinerEntityRecognizer.small())
                        .sessionOptions(Threads.PINNED).build(),
                model -> lastResult = model.recognize(text, labels));
    }

    @Override
    public String verify() {
        if (lastResult == null || lastResult.isEmpty()) {
            return "FAIL: no entities";
        }
        return "PASS: " + lastResult.stream()
                .map(e -> e.text() + "=" + e.label() + String.format("(%.2f)", e.score()))
                .collect(Collectors.joining(", "));
    }
}
