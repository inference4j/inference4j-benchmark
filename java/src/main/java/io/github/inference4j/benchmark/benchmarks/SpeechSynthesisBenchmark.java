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

import io.github.inference4j.audio.KittenSynthesizer;
import io.github.inference4j.audio.KokoroSynthesizer;
import io.github.inference4j.audio.SpeechSynthesizer;
import io.github.inference4j.benchmark.*;
import io.github.inference4j.phonemizer.EnglishPhonemizer;
import io.github.inference4j.preprocessing.audio.AudioData;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.Supplier;

/**
 * Text to speech with the default voice and speed, one fixed input per variant ("sentence" or "paragraph").
 * Records the audio length of the last call, for the real-time factor.
 */
public class SpeechSynthesisBenchmark implements Benchmark {

    private final String model;
    private final String variant;
    private AudioData lastResult;

    public SpeechSynthesisBenchmark(String model, String variant) {
        if (!Inputs.TTS_INPUTS.containsKey(variant)) {
            throw new IllegalArgumentException("Unknown variant: " + variant);
        }
        this.model = model;
        this.variant = variant;
    }

    @Override
    public String name() {
        return model + "-" + variant;
    }

    @Override
    public String displayName() {
        return ("kitten".equals(model) ? "Kitten TTS 2 nano" : "Kokoro 82M v1.0") + " (" + variant + ")";
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        String text = Inputs.TTS_INPUTS.get(variant);
        boolean kitten = "kitten".equals(model);
        BenchmarkConfig config = new BenchmarkConfig(
                kitten ? "inference4j/kitten-tts-2-nano-en" : "inference4j/kokoro-82m-v1.0",
                kitten ? "Kitten TTS 2 nano (English)" : "Kokoro 82M v1.0",
                "text-to-speech",
                variant + ", " + text.split("\\s+").length + " words, default voice and speed; timed: text "
                        + "normalization, phonemization (EnglishPhonemizer), chunking, inference per chunk, trimming "
                        + "and joining the audio",
                "cpu",
                warmupRuns,
                measuredRuns,
                variant);
        Supplier<SpeechSynthesizer> loader = () -> {
            EnglishPhonemizer phonemizer = EnglishPhonemizer.builder().sessionOptions(Threads.PINNED).build();
            return kitten
                    ? KittenSynthesizer.nano().phonemizer(phonemizer).sessionOptions(Threads.PINNED).build()
                    : KokoroSynthesizer.builder().phonemizer(phonemizer).sessionOptions(Threads.PINNED).build();
        };
        BenchmarkResult result = BenchmarkHarness.runBenchmark(config, loader,
                synthesizer -> lastResult = synthesizer.synthesize(text));
        Map<String, Object> output = new LinkedHashMap<>();
        output.put("audio_seconds", lastResult.samples().length / (double) lastResult.sampleRate());
        output.put("sample_rate", lastResult.sampleRate());
        result.setOutputMetrics(output);
        return result;
    }

    @Override
    public String verify() {
        if (lastResult == null || lastResult.samples().length == 0) {
            return "FAIL: no audio";
        }
        return String.format("PASS: %.2f s of audio at %d Hz", lastResult.samples().length
                / (double) lastResult.sampleRate(), lastResult.sampleRate());
    }
}
