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

package io.github.inference4j.benchmark.detection;

import ai.onnxruntime.OrtSession;
import io.github.inference4j.session.SessionConfigurer;
import io.github.inference4j.vision.DetrDetector;
import io.github.inference4j.vision.ObjectDetector;
import io.github.inference4j.vision.PicoDetDetector;
import io.github.inference4j.vision.Yolo26Detector;
import io.github.inference4j.vision.YoloV8Detector;
import io.github.inference4j.vision.YoloXDetector;

import java.util.function.Function;

/**
 * The object detector presets of the inference4j docs "Choose a model" table (issue #191).
 *
 * <p>{@code referenceIou} is the NMS IoU threshold of the Python reference pipeline, used for the COCO run so both
 * sides suppress with the same threshold; it is ignored by the NMS-free models. The latency run uses each preset's
 * defaults.
 */
public enum DetectorPreset {
    DFINE_NANO("dfine-nano", "DetrDetector.dfineNano()", "inference4j/dfine-nano-coco", 640, 0f,
            max -> DetrDetector.dfineNano().sessionOptions(Threads.FOUR).maxDetections(max).build()),
    DFINE_SMALL("dfine-small", "DetrDetector.dfineSmall()", "inference4j/dfine-small-coco", 640, 0f,
            max -> DetrDetector.dfineSmall().sessionOptions(Threads.FOUR).maxDetections(max).build()),
    DFINE_MEDIUM("dfine-medium", "DetrDetector.dfineMedium()", "inference4j/dfine-medium-coco", 640, 0f,
            max -> DetrDetector.dfineMedium().sessionOptions(Threads.FOUR).maxDetections(max).build()),
    DFINE_LARGE("dfine-large", "DetrDetector.dfineLarge()", "inference4j/dfine-large-coco", 640, 0f,
            max -> DetrDetector.dfineLarge().sessionOptions(Threads.FOUR).maxDetections(max).build()),
    RTDETR_V2("rtdetr-v2", "DetrDetector.rtDetrV2()", "inference4j/rtdetr-v2-r18vd", 640, 0f,
            max -> DetrDetector.rtDetrV2().sessionOptions(Threads.FOUR).maxDetections(max).build()),
    YOLOX_NANO("yolox-nano", "YoloXDetector.nano()", "inference4j/yolox-nano", 416, 0.45f,
            max -> YoloXDetector.nano().sessionOptions(Threads.FOUR).maxDetections(max).build()),
    YOLOX_TINY("yolox-tiny", "YoloXDetector.tiny()", "inference4j/yolox-tiny", 416, 0.45f,
            max -> YoloXDetector.tiny().sessionOptions(Threads.FOUR).maxDetections(max).build()),
    YOLOX_S("yolox-s", "YoloXDetector.s()", "inference4j/yolox-s", 640, 0.45f,
            max -> YoloXDetector.s().sessionOptions(Threads.FOUR).maxDetections(max).build()),
    PICODET_S("picodet-s", "PicoDetDetector.s()", "inference4j/picodet-s", 416, 0.6f,
            max -> PicoDetDetector.s().sessionOptions(Threads.FOUR).maxDetections(max).build()),
    PICODET_M("picodet-m", "PicoDetDetector.m()", "inference4j/picodet-m", 416, 0.6f,
            max -> PicoDetDetector.m().sessionOptions(Threads.FOUR).maxDetections(max).build()),
    YOLO26N("yolo26n", "Yolo26Detector.builder()", "inference4j/yolo26n", 640, 0f,
            max -> Yolo26Detector.builder().sessionOptions(Threads.FOUR).maxDetections(max).build()),
    YOLOV8N("yolov8n", "YoloV8Detector.builder()", "inference4j/yolov8n", 640, 0.7f,
            max -> YoloV8Detector.builder().sessionOptions(Threads.FOUR).maxDetections(max).build());

    /** Four intra-op threads, one inter-op thread, as in the Python reference. */
    static final class Threads {
        static final SessionConfigurer FOUR = (OrtSession.SessionOptions options) -> {
            options.setIntraOpNumThreads(4);
            options.setInterOpNumThreads(1);
        };
    }

    /** The builders' default {@code maxDetections}. */
    static final int DEFAULT_MAX_DETECTIONS = 300;

    final String key;
    final String preset;
    final String modelId;
    final int inputSize;
    final float referenceIou;
    private final Function<Integer, ObjectDetector> factory;

    DetectorPreset(String key, String preset, String modelId, int inputSize, float referenceIou,
                   Function<Integer, ObjectDetector> factory) {
        this.key = key;
        this.preset = preset;
        this.modelId = modelId;
        this.inputSize = inputSize;
        this.referenceIou = referenceIou;
        this.factory = factory;
    }

    ObjectDetector build(int maxDetections) {
        return factory.apply(maxDetections);
    }

    static DetectorPreset byKey(String key) {
        for (DetectorPreset p : values()) {
            if (p.key.equals(key)) {
                return p;
            }
        }
        throw new IllegalArgumentException("Unknown preset: " + key);
    }
}
