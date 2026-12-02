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

import io.github.inference4j.audio.SileroVadDetector;
import io.github.inference4j.audio.VoiceSegment;
import io.github.inference4j.benchmark.*;
import io.github.inference4j.preprocessing.audio.AudioData;
import io.github.inference4j.preprocessing.audio.AudioLoader;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.List;

public class SileroVadBenchmark implements Benchmark {

    private List<VoiceSegment> lastResult;

    @Override
    public String name() {
        return "silero";
    }

    @Override
    public String displayName() {
        return "Silero VAD";
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        // Decoded 16 kHz mono samples, as on the Python side: WAV decoding stays out of the timed span
        AudioData audio = AudioLoader.load(extractFixture("/fixtures/speech-16k.wav", ".wav"));

        BenchmarkConfig config = new BenchmarkConfig(
                "inference4j/silero-vad",
                "Silero VAD",
                "voice-activity-detection",
                "speech-16k.wav, 11 s, decoded 16 kHz mono samples; timed: 512-sample windows through the "
                        + "model, segment extraction; WAV decoding excluded",
                "cpu",
                warmupRuns,
                measuredRuns);

        return BenchmarkHarness.runBenchmark(config,
                () -> SileroVadDetector.builder().sessionOptions(Threads.PINNED).build(),
                model -> lastResult = model.detect(audio.samples(), audio.sampleRate()));
    }

    @Override
    public String verify() {
        if (lastResult == null || lastResult.isEmpty()) {
            return "FAIL: no voice segments detected";
        }
        return "PASS: detected " + lastResult.size() + " voice segment(s)";
    }

    private static Path extractFixture(String resource, String suffix) {
        try {
            Path temp = Files.createTempFile("benchmark-", suffix);
            temp.toFile().deleteOnExit();
            try (InputStream in = SileroVadBenchmark.class.getResourceAsStream(resource)) {
                Files.copy(in, temp, StandardCopyOption.REPLACE_EXISTING);
            }
            return temp;
        } catch (IOException e) {
            throw new RuntimeException("Failed to extract fixture: " + resource, e);
        }
    }
}
