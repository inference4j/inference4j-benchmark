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

package io.github.inference4j.benchmark.profile;

import io.github.inference4j.InferenceSession;
import io.github.inference4j.Tensor;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import io.github.inference4j.audio.SileroVadDetector;
import io.github.inference4j.audio.Wav2Vec2Recognizer;
import io.github.inference4j.benchmark.Threads;
import io.github.inference4j.model.HuggingFaceModelSource;
import io.github.inference4j.model.ResolvedModel;
import io.github.inference4j.multimodal.ClipClassifier;
import io.github.inference4j.multimodal.ClipImageEncoder;
import io.github.inference4j.multimodal.ClipTextEncoder;
import io.github.inference4j.preprocessing.audio.AudioData;
import io.github.inference4j.preprocessing.audio.AudioLoader;
import io.github.inference4j.preprocessing.audio.AudioTransformPipeline;
import io.github.inference4j.preprocessing.image.ImageTransformPipeline;
import io.github.inference4j.preprocessing.image.Interpolation;
import io.github.inference4j.processing.MathOps;
import io.github.inference4j.session.SessionConfigurer;
import io.github.inference4j.vision.ResNetClassifier;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Diagnostics for the per-model results: splits the public API call of a few tasks into preprocessing,
 * {@code session.run} and postprocessing (rebuilt from the library's public building blocks with the same
 * settings the task uses), compares the library's default thread settings with the pinned 4 / 1, and measures
 * the cost of the path-based audio API (WAV decoding and resampling). Prints medians; writes no result files.
 *
 * <pre>./gradlew runProfile --args="resnet clip wav2vec2"</pre>
 */
public final class StageProfile {

    private static final int WARMUP = 5;
    private static final int RUNS = 30;

    /** inference4j's defaults when no session options are given: every logical core, intra-op and inter-op. */
    private static final SessionConfigurer LIBRARY_DEFAULT = options -> {
    };

    private StageProfile() {
    }

    public static void main(String[] args) throws Exception {
        List<String> targets = args.length == 0 ? List.of("resnet", "clip", "wav2vec2") : List.of(args);
        System.out.printf("Logical cores: %d, warmup %d, runs %d, medians in ms%n%n",
                Runtime.getRuntime().availableProcessors(), WARMUP, RUNS);
        for (String target : targets) {
            switch (target) {
                case "resnet" -> resnet();
                case "clip" -> clip();
                case "wav2vec2" -> wav2vec2();
                case "silero" -> silero();
                default -> System.err.println("Unknown target: " + target);
            }
            System.out.println();
        }
    }

    private static void resnet() throws IOException {
        BufferedImage image = image("/fixtures/cat.jpg");
        System.out.println("== ResNet-50");
        try (ResNetClassifier model = ResNetClassifier.builder().sessionOptions(LIBRARY_DEFAULT).build()) {
            report("classify(), library default threads", () -> model.classify(image));
        }
        try (ResNetClassifier model = ResNetClassifier.builder().sessionOptions(Threads.PINNED).build()) {
            report("classify(), 4 intra-op / 1 inter-op", () -> model.classify(image));
        }
        // Stages, with the pipeline ResNetClassifier builds for a 224x224 NCHW input
        ImageTransformPipeline pipeline = ImageTransformPipeline.builder()
                .resize(224, 224).centerCrop(224, 224)
                .mean(new float[]{0.485f, 0.456f, 0.406f}).std(new float[]{0.229f, 0.224f, 0.225f})
                .build();
        try (ResolvedModel files = open("inference4j/resnet50-v1-7", "model.onnx");
             InferenceSession session = InferenceSession.create(files, "model.onnx", Threads.PINNED)) {
            Tensor input = pipeline.process(image);
            report("  preprocessing (resize, normalize, tensor)", () -> pipeline.process(image));
            report("  session.run", () -> session.run(Map.of("data", input)));
            float[] logits = session.run(Map.of("data", input)).values().iterator().next().toFloats();
            report("  postprocessing (softmax, top-5)", () -> MathOps.topK(MathOps.softmax(logits), 5));
        }
    }

    private static void clip() throws IOException {
        BufferedImage image = image("/fixtures/cat.jpg");
        List<String> labels = List.of("a photo of a cat", "a photo of a dog", "a photo of a car");
        System.out.println("== CLIP ViT-B/32");
        try (ClipClassifier model = ClipClassifier.builder().sessionOptions(LIBRARY_DEFAULT).build()) {
            report("classify(), library default threads", () -> model.classify(image, labels));
        }
        try (ClipClassifier model = ClipClassifier.builder().sessionOptions(Threads.PINNED).build()) {
            report("classify(), 4 intra-op / 1 inter-op", () -> model.classify(image, labels));
        }
        ImageTransformPipeline pipeline = ImageTransformPipeline.builder()
                .interpolation(Interpolation.BICUBIC).resize(224, 224).centerCrop(224, 224)
                .mean(new float[]{0.48145466f, 0.4578275f, 0.40821073f})
                .std(new float[]{0.26862954f, 0.26130258f, 0.27577711f})
                .build();
        try (ResolvedModel files = open("inference4j/clip-vit-base-patch32", "vision_model.onnx");
             InferenceSession vision = InferenceSession.create(files, "vision_model.onnx", Threads.PINNED);
             ClipTextEncoder text = ClipTextEncoder.builder().sessionOptions(Threads.PINNED).build();
             ClipImageEncoder imageEncoder = ClipImageEncoder.builder().sessionOptions(Threads.PINNED).build()) {
            Tensor input = pipeline.process(image);
            report("  image preprocessing (bicubic resize, normalize)", () -> pipeline.process(image));
            report("  vision session.run", () -> vision.run(Map.of("pixel_values", input)));
            report("  image encoder total (encode)", () -> imageEncoder.encode(image));
            report("  text encoder, 1 label (tokenize, run, L2)", () -> text.encode(labels.get(0)));
            report("  text encoder, 3 labels", () -> labels.forEach(text::encode));
        }
    }

    private static void wav2vec2() throws IOException {
        Path original = fixture("/fixtures/speech.wav");
        Path decoded16k = fixture("/fixtures/speech-16k.wav");
        AudioData audio = AudioLoader.load(decoded16k);
        System.out.println("== Wav2Vec2 Base 960h");
        try (Wav2Vec2Recognizer model = Wav2Vec2Recognizer.builder().sessionOptions(LIBRARY_DEFAULT).build()) {
            report("transcribe(samples), library default threads",
                    () -> model.transcribe(audio.samples(), audio.sampleRate()));
            report("transcribe(Path speech.wav 44.1 kHz stereo), library default threads",
                    () -> model.transcribe(original));
        }
        try (Wav2Vec2Recognizer model = Wav2Vec2Recognizer.builder().sessionOptions(Threads.PINNED).build()) {
            report("transcribe(samples), 4 intra-op / 1 inter-op",
                    () -> model.transcribe(audio.samples(), audio.sampleRate()));
            report("transcribe(Path speech.wav 44.1 kHz stereo), 4 / 1", () -> model.transcribe(original));
        }
        AudioTransformPipeline resample = AudioTransformPipeline.builder().resample(16000).build();
        AudioTransformPipeline normalize = AudioTransformPipeline.builder().normalize().build();
        report("  AudioLoader.load(speech.wav) (decode, downmix)", () -> AudioLoader.load(original));
        AudioData raw = AudioLoader.load(original);
        report("  resample 44.1 kHz -> 16 kHz", () -> resample.transform(raw));
        report("  normalize", () -> normalize.transform(audio));
        float[] samples = normalize.transform(audio).samples();
        Tensor input = Tensor.fromFloats(samples, new long[]{1, samples.length});
        try (ResolvedModel files = open("inference4j/wav2vec2-base-960h", "model.onnx");
             InferenceSession session = InferenceSession.create(files, "model.onnx", Threads.PINNED)) {
            report("  session.run", () -> session.run(Map.of("input_values", input)));
            Tensor logits = session.run(Map.of("input_values", input)).values().iterator().next();
            long[] shape = logits.shape();
            float[] values = logits.toFloats();
            report("  CTC greedy decode", () -> MathOps.ctcGreedyDecode(values, (int) shape[1], (int) shape[2], 0));
        }
    }

    /** One Silero window (576 samples with context, state, sample rate) per call, 344 calls per detect(). */
    private static void silero() throws IOException, OrtException {
        AudioData audio = AudioLoader.load(fixture("/fixtures/speech-16k.wav"));
        System.out.println("== Silero VAD");
        try (SileroVadDetector model = SileroVadDetector.builder().sessionOptions(Threads.PINNED).build()) {
            report("detect(samples), 4 / 1", () -> model.detect(audio.samples(), audio.sampleRate()));
            report("probabilities(samples) only, 4 / 1", () -> model.probabilities(audio.samples(), audio.sampleRate()));
        }
        float[] window = Arrays.copyOfRange(audio.samples(), 16000, 16000 + 576);
        float[] state = new float[2 * 128];
        try (ResolvedModel files = open("inference4j/silero-vad", "model.onnx");
             InferenceSession session = InferenceSession.create(files, "model.onnx", Threads.PINNED)) {
            report("  one window via InferenceSession.run (x344)", () -> {
                for (int i = 0; i < 344; i++) {
                    Map<String, Tensor> inputs = new LinkedHashMap<>();
                    inputs.put("input", Tensor.fromFloats(window, new long[]{1, 576}));
                    inputs.put("state", Tensor.fromFloats(state, new long[]{2, 1, 128}));
                    inputs.put("sr", Tensor.fromLongs(new long[]{16000}, new long[]{}));
                    session.run(inputs);
                }
            });
            OrtEnvironment env = OrtEnvironment.getEnvironment();
            try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
                options.setIntraOpNumThreads(Threads.INTRA_OP);
                options.setInterOpNumThreads(Threads.INTER_OP);
                options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
                try (OrtSession raw = env.createSession(files.file("model.onnx").toString(), options)) {
                    report("  one window via ORT Java API directly (x344)", () -> {
                        for (int i = 0; i < 344; i++) {
                            rawSileroCall(env, raw, window, state);
                        }
                    });
                }
            }
        }
    }

    private static void rawSileroCall(OrtEnvironment env, OrtSession session, float[] window, float[] state) {
        try (OnnxTensor input = OnnxTensor.createTensor(env, direct(window), new long[]{1, 576});
             OnnxTensor h = OnnxTensor.createTensor(env, direct(state), new long[]{2, 1, 128});
             OnnxTensor sr = OnnxTensor.createTensor(env, LongBuffer.wrap(new long[]{16000}), new long[]{});
             OrtSession.Result result = session.run(Map.of("input", input, "state", h, "sr", sr))) {
            ((OnnxTensor) result.get(0)).getFloatBuffer();
            ((OnnxTensor) result.get(1)).getFloatBuffer();
        } catch (OrtException e) {
            throw new IllegalStateException(e);
        }
    }

    private static FloatBuffer direct(float[] values) {
        FloatBuffer buffer = ByteBuffer.allocateDirect(values.length * Float.BYTES).order(ByteOrder.nativeOrder())
                .asFloatBuffer();
        buffer.put(values).flip();
        return buffer;
    }

    private static void report(String label, Runnable action) {
        for (int i = 0; i < WARMUP; i++) {
            action.run();
        }
        double[] times = new double[RUNS];
        for (int i = 0; i < RUNS; i++) {
            long start = System.nanoTime();
            action.run();
            times[i] = (System.nanoTime() - start) / 1e6;
        }
        Arrays.sort(times);
        System.out.printf("  %-70s %9.3f%n", label, (times[RUNS / 2 - 1] + times[RUNS / 2]) / 2);
    }

    private static ResolvedModel open(String repo, String file) {
        return HuggingFaceModelSource.defaultInstance().open(repo, List.of(file));
    }

    private static BufferedImage image(String resource) throws IOException {
        try (InputStream in = StageProfile.class.getResourceAsStream(resource)) {
            return ImageIO.read(in);
        }
    }

    private static Path fixture(String resource) throws IOException {
        Path temp = Files.createTempFile("profile-", ".wav");
        temp.toFile().deleteOnExit();
        try (InputStream in = StageProfile.class.getResourceAsStream(resource)) {
            Files.copy(in, temp, StandardCopyOption.REPLACE_EXISTING);
        }
        return temp;
    }
}
