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
import io.github.inference4j.nlp.MiniLMSearchReranker;

public class RerankerBenchmark implements Benchmark {

    private static final String QUERY = "What is the capital of France?";
    private static final String DOCUMENT = "Paris is the capital and most populous city of France.";

    private float lastScore;

    @Override
    public String name() {
        return "reranker";
    }

    @Override
    public String displayName() {
        return "ms-marco-MiniLM-L-6-v2";
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        BenchmarkConfig config = new BenchmarkConfig(
                "inference4j/ms-marco-MiniLM-L-6-v2",
                "ms-marco-MiniLM-L-6-v2",
                "cross-encoder-reranking",
                "query + document pair; timed: tokenization, inference, sigmoid",
                "cpu",
                warmupRuns,
                measuredRuns);

        return BenchmarkHarness.runBenchmark(config,
                () -> MiniLMSearchReranker.builder().sessionOptions(Threads.PINNED).build(),
                model -> lastScore = model.score(QUERY, DOCUMENT));
    }

    @Override
    public String verify() {
        if (lastScore > 0.5f) {
            return "PASS: score = " + String.format("%.4f", lastScore) + " (> 0.5)";
        }
        return "FAIL: score = " + String.format("%.4f", lastScore) + " (expected > 0.5)";
    }
}
