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

import io.github.inference4j.audio.MoonshineRecognizer;
import io.github.inference4j.audio.Transcription;
import io.github.inference4j.benchmark.*;
import io.github.inference4j.preprocessing.audio.AudioData;

import java.util.Map;

/** Moonshine streaming (tiny or small), one call on the whole 11 s clip. */
public class MoonshineBenchmark implements Benchmark {

    private final String size;
    private Transcription lastResult;

    public MoonshineBenchmark(String size) {
        this.size = size;
    }

    @Override
    public String name() {
        return "moonshine-" + size;
    }

    @Override
    public String displayName() {
        return "Moonshine streaming " + size;
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        AudioData audio = Inputs.audio(Inputs.SPEECH_16K);
        BenchmarkConfig config = new BenchmarkConfig(
                "inference4j/moonshine-streaming-" + size + "-en",
                displayName(),
                "automatic-speech-recognition",
                "speech-16k.wav, 11 s, decoded 16 kHz mono samples; timed: frontend, encoder, adapter, "
                        + "cross-attention KV, greedy decoding loop, detokenization; WAV decoding excluded",
                "cpu",
                warmupRuns,
                measuredRuns);
        BenchmarkResult result = BenchmarkHarness.runBenchmark(config,
                () -> MoonshineRecognizer.builder().modelId("inference4j/moonshine-streaming-" + size + "-en")
                        .sessionOptions(Threads.PINNED).build(),
                model -> lastResult = model.transcribe(audio.samples(), audio.sampleRate()));
        result.setOutputMetrics(Map.of(
                "audio_seconds", audio.samples().length / (double) audio.sampleRate(),
                "output_text", lastResult.text()));
        return result;
    }

    @Override
    public String verify() {
        if (lastResult == null || lastResult.text() == null || lastResult.text().isBlank()) {
            return "FAIL: no transcription returned";
        }
        return "PASS: \"" + lastResult.text() + "\"";
    }
}
