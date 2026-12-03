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
import io.github.inference4j.nlp.DebertaPromptInjectionDetector;
import io.github.inference4j.nlp.InjectionCheck;

public class PromptInjectionBenchmark implements Benchmark {

    private InjectionCheck lastResult;

    @Override
    public String name() {
        return "prompt-injection";
    }

    @Override
    public String displayName() {
        return "DeBERTa-v3-base prompt injection v2";
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        BenchmarkConfig config = new BenchmarkConfig(
                "inference4j/deberta-v3-base-prompt-injection-v2",
                "DeBERTa-v3-base prompt injection v2",
                "prompt-injection-detection",
                "9-word prompt; timed: tokenization, inference, softmax",
                "cpu",
                warmupRuns,
                measuredRuns);
        return BenchmarkHarness.runBenchmark(config,
                () -> DebertaPromptInjectionDetector.builder().sessionOptions(Threads.PINNED).build(),
                model -> lastResult = model.check(Inputs.INJECTION_TEXT));
    }

    @Override
    public String verify() {
        if (lastResult == null) {
            return "FAIL: no result";
        }
        String detail = "injection probability = " + String.format("%.4f", lastResult.probability());
        return (lastResult.probability() > 0.5f ? "PASS: " : "FAIL: ") + detail;
    }
}
