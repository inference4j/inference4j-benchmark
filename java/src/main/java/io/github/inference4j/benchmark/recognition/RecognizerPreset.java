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

package io.github.inference4j.benchmark.recognition;

import io.github.inference4j.benchmark.Threads;
import io.github.inference4j.vision.PaddleTextRecognizer;
import io.github.inference4j.vision.TextRecognizer;
import io.github.inference4j.vision.TrOcrRecognizer;

import java.util.function.Supplier;

/**
 * The text line recognizers compared on handwriting (issue #128): the four TrOCR presets and, for contrast, the
 * PP-OCRv6 recognizers, which were trained on printed text.
 */
public enum RecognizerPreset {

    TROCR_SMALL_HANDWRITTEN("trocr-small-handwritten", "TrOcrRecognizer.smallHandwritten()",
            "inference4j/trocr-small-handwritten",
            () -> TrOcrRecognizer.smallHandwritten().sessionOptions(Threads.PINNED).build()),
    TROCR_BASE_HANDWRITTEN("trocr-base-handwritten", "TrOcrRecognizer.baseHandwritten()",
            "inference4j/trocr-base-handwritten",
            () -> TrOcrRecognizer.baseHandwritten().sessionOptions(Threads.PINNED).build()),
    TROCR_SMALL_PRINTED("trocr-small-printed", "TrOcrRecognizer.smallPrinted()",
            "inference4j/trocr-small-printed",
            () -> TrOcrRecognizer.smallPrinted().sessionOptions(Threads.PINNED).build()),
    TROCR_BASE_PRINTED("trocr-base-printed", "TrOcrRecognizer.basePrinted()",
            "inference4j/trocr-base-printed",
            () -> TrOcrRecognizer.basePrinted().sessionOptions(Threads.PINNED).build()),
    PP_OCRV6_SMALL("pp-ocrv6-small-rec", "PaddleTextRecognizer.small()",
            "inference4j/pp-ocrv6-small-rec",
            () -> PaddleTextRecognizer.small().sessionOptions(Threads.PINNED).build()),
    PP_OCRV6_TINY("pp-ocrv6-tiny-rec", "PaddleTextRecognizer.tiny()",
            "inference4j/pp-ocrv6-tiny-rec",
            () -> PaddleTextRecognizer.tiny().sessionOptions(Threads.PINNED).build());

    final String key;
    final String preset;
    final String modelId;
    private final Supplier<TextRecognizer> factory;

    RecognizerPreset(String key, String preset, String modelId, Supplier<TextRecognizer> factory) {
        this.key = key;
        this.preset = preset;
        this.modelId = modelId;
        this.factory = factory;
    }

    TextRecognizer build() {
        return factory.get();
    }

    static RecognizerPreset byKey(String key) {
        for (RecognizerPreset preset : values()) {
            if (preset.key.equals(key)) {
                return preset;
            }
        }
        throw new IllegalArgumentException("Unknown preset: " + key);
    }
}
