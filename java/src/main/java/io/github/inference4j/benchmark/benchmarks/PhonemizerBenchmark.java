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
import io.github.inference4j.phonemizer.EnglishPhonemizer;

import java.util.Map;

/** EnglishPhonemizer alone (text normalization, lexicons, POS tagging, BART fallback for unknown words). */
public class PhonemizerBenchmark implements Benchmark {

    private final String variant;
    private String lastResult;

    public PhonemizerBenchmark(String variant) {
        if (!Inputs.TTS_INPUTS.containsKey(variant)) {
            throw new IllegalArgumentException("Unknown variant: " + variant);
        }
        this.variant = variant;
    }

    @Override
    public String name() {
        return "phonemizer-" + variant;
    }

    @Override
    public String displayName() {
        return "EnglishPhonemizer (" + variant + ")";
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        String text = Inputs.TTS_INPUTS.get(variant);
        BenchmarkConfig config = new BenchmarkConfig(
                EnglishPhonemizer.DEFAULT_MODEL_ID,
                "EnglishPhonemizer (misaki US lexicons + G2P BART fallback)",
                "phonemization",
                variant + ", " + text.split("\\s+").length + " words; timed: phonemize(text)",
                "cpu",
                warmupRuns,
                measuredRuns,
                variant);
        BenchmarkResult result = BenchmarkHarness.runBenchmark(config,
                () -> EnglishPhonemizer.builder().sessionOptions(Threads.PINNED).build(),
                phonemizer -> lastResult = phonemizer.phonemize(text));
        result.setOutputMetrics(Map.of("phonemes", lastResult));
        return result;
    }

    @Override
    public String verify() {
        if (lastResult == null || lastResult.isBlank()) {
            return "FAIL: no phonemes";
        }
        return "PASS: " + lastResult;
    }
}
