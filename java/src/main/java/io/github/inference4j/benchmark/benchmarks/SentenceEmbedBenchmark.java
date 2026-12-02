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
import io.github.inference4j.nlp.SentenceTransformerEmbedder;

public class SentenceEmbedBenchmark implements Benchmark {

    private static final String INPUT_TEXT = "The quick brown fox jumps over the lazy dog nearby.";

    private float[] lastResult;

    @Override
    public String name() {
        return "sentence-embed";
    }

    @Override
    public String displayName() {
        return "all-MiniLM-L6-v2";
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        BenchmarkConfig config = new BenchmarkConfig(
                "inference4j/all-MiniLM-L6-v2",
                "all-MiniLM-L6-v2",
                "sentence-embeddings",
                "10-word sentence; timed: tokenization, inference, mean pooling, L2 normalization",
                "cpu",
                warmupRuns,
                measuredRuns);

        return BenchmarkHarness.runBenchmark(config,
                () -> SentenceTransformerEmbedder.builder()
                        .modelId("inference4j/all-MiniLM-L6-v2")
                        .normalize()
                        .sessionOptions(Threads.PINNED)
                        .build(),
                model -> lastResult = model.encode(INPUT_TEXT));
    }

    @Override
    public String verify() {
        if (lastResult == null || lastResult.length == 0) {
            return "FAIL: no embedding returned";
        }
        if (lastResult.length == 384) {
            return "PASS: embedding dimension = 384";
        }
        return "FAIL: expected 384 dimensions, got " + lastResult.length;
    }
}
