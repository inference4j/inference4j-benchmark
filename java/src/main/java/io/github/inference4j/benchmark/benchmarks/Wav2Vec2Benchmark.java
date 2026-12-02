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

import io.github.inference4j.audio.Transcription;
import io.github.inference4j.audio.Wav2Vec2Recognizer;
import io.github.inference4j.benchmark.*;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;

public class Wav2Vec2Benchmark implements Benchmark {

    private Transcription lastResult;

    @Override
    public String name() {
        return "wav2vec2";
    }

    @Override
    public String displayName() {
        return "Wav2Vec2 Base 960h";
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        Path audioPath = extractFixture("/fixtures/speech.wav", ".wav");

        BenchmarkConfig config = new BenchmarkConfig(
                "inference4j/wav2vec2-base-960h",
                "Wav2Vec2 Base 960h",
                "automatic-speech-recognition",
                "speech.wav (16kHz mono)",
                "cpu",
                warmupRuns,
                measuredRuns);

        return BenchmarkHarness.runBenchmark(config,
                () -> Wav2Vec2Recognizer.builder().build(),
                model -> lastResult = model.transcribe(audioPath));
    }

    @Override
    public String verify() {
        if (lastResult == null || lastResult.text() == null || lastResult.text().isBlank()) {
            return "FAIL: no transcription returned";
        }
        return "PASS: transcribed " + lastResult.text().split("\\s+").length + " words: \""
                + truncate(lastResult.text(), 60) + "\"";
    }

    private static Path extractFixture(String resource, String suffix) {
        try {
            Path temp = Files.createTempFile("benchmark-", suffix);
            temp.toFile().deleteOnExit();
            try (InputStream in = Wav2Vec2Benchmark.class.getResourceAsStream(resource)) {
                Files.copy(in, temp, StandardCopyOption.REPLACE_EXISTING);
            }
            return temp;
        } catch (IOException e) {
            throw new RuntimeException("Failed to extract fixture: " + resource, e);
        }
    }

    private static String truncate(String s, int maxLen) {
        return s.length() <= maxLen ? s : s.substring(0, maxLen) + "...";
    }
}
