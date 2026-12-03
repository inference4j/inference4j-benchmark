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
import io.github.inference4j.nlp.PunctCapSegModel;

import java.util.List;

public class PunctuationBenchmark implements Benchmark {

    private List<String> lastResult;

    @Override
    public String name() {
        return "punctuation";
    }

    @Override
    public String displayName() {
        return "punctuation-fullstop-truecase-english";
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        BenchmarkConfig config = new BenchmarkConfig(
                "inference4j/punctuation-fullstop-truecase-english",
                "punctuation-fullstop-truecase-english",
                "punctuation-restoration",
                "23 lower-case words without punctuation; timed: tokenization, inference, punctuation, true-casing "
                        + "and sentence splitting",
                "cpu",
                warmupRuns,
                measuredRuns);
        return BenchmarkHarness.runBenchmark(config,
                () -> PunctCapSegModel.builder().sessionOptions(Threads.PINNED).build(),
                model -> lastResult = model.infer(Inputs.PUNCTUATION_TEXT));
    }

    @Override
    public String verify() {
        if (lastResult == null || lastResult.isEmpty()) {
            return "FAIL: no sentences";
        }
        return (lastResult.get(0).startsWith("Marie Curie") ? "PASS: " : "FAIL: ") + lastResult;
    }
}
