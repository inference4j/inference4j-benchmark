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
import io.github.inference4j.generation.GenerationResult;
import io.github.inference4j.nlp.FlanT5TextGenerator;
import io.github.inference4j.nlp.MarianTranslator;
import io.github.inference4j.nlp.OnnxTextGenerator;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.Function;
import java.util.function.Supplier;

/**
 * Greedy generation: Marian translation, Flan-T5 summarization, GPT-2 completion. Records the generated token
 * count of the last call, for tokens per second.
 */
public class GenerationBenchmark implements Benchmark {

    private final String name;
    private final String displayName;
    private final String modelId;
    private final String taskType;
    private final String inputDescription;
    private final Supplier<AutoCloseable> loader;
    private final Function<AutoCloseable, GenerationResult> call;
    private GenerationResult lastResult;

    private GenerationBenchmark(String name, String displayName, String modelId, String taskType,
                                String inputDescription, Supplier<AutoCloseable> loader,
                                Function<AutoCloseable, GenerationResult> call) {
        this.name = name;
        this.displayName = displayName;
        this.modelId = modelId;
        this.taskType = taskType;
        this.inputDescription = inputDescription;
        this.loader = loader;
        this.call = call;
    }

    public static GenerationBenchmark marian() {
        return new GenerationBenchmark("marian", "opus-mt-en-de", "inference4j/opus-mt-en-de", "translation",
                "15-word English sentence to German, greedy, stops at EOS; timed: tokenization, encoder, decoder "
                        + "loop with KV cache, detokenization",
                () -> MarianTranslator.builder().modelId("inference4j/opus-mt-en-de")
                        .sessionOptions(Threads.PINNED).build(),
                m -> ((MarianTranslator) m).translate(Inputs.TRANSLATION_TEXT, token -> { }));
    }

    public static GenerationBenchmark flanT5() {
        return new GenerationBenchmark("flan-t5", "Flan-T5 small", "inference4j/flan-t5-small", "summarization",
                "4-sentence paragraph (51 words), \"summarize: \" prefix, greedy, stops at EOS; timed: "
                        + "tokenization, encoder, decoder loop with KV cache, detokenization",
                () -> FlanT5TextGenerator.flanT5Small().sessionOptions(Threads.PINNED).build(),
                m -> ((FlanT5TextGenerator) m).summarize(Inputs.SUMMARIZATION_TEXT, token -> { }));
    }

    public static GenerationBenchmark gpt2() {
        return new GenerationBenchmark("gpt2", "GPT-2 (124M)", "inference4j/gpt2", "text-generation",
                "6-token prompt, greedy, " + Inputs.GPT2_MAX_NEW_TOKENS + " new tokens; timed: tokenization, "
                        + "prefill, decoding loop with KV cache, detokenization",
                () -> OnnxTextGenerator.gpt2().maxNewTokens(Inputs.GPT2_MAX_NEW_TOKENS)
                        .sessionOptions(Threads.PINNED).build(),
                m -> ((OnnxTextGenerator) m).generate(Inputs.GPT2_PROMPT));
    }

    @Override
    public String name() {
        return name;
    }

    @Override
    public String displayName() {
        return displayName;
    }

    @Override
    public BenchmarkResult run(int warmupRuns, int measuredRuns) {
        BenchmarkConfig config = new BenchmarkConfig(modelId, displayName, taskType, inputDescription, "cpu",
                warmupRuns, measuredRuns);
        BenchmarkResult result = BenchmarkHarness.runBenchmark(config, loader, m -> lastResult = call.apply(m));
        Map<String, Object> output = new LinkedHashMap<>();
        output.put("generated_tokens", lastResult.generatedTokens());
        output.put("prompt_tokens", lastResult.promptTokens());
        output.put("output_text", lastResult.text());
        result.setOutputMetrics(output);
        return result;
    }

    @Override
    public String verify() {
        if (lastResult == null || lastResult.text().isBlank()) {
            return "FAIL: no text generated";
        }
        return "PASS: " + lastResult.generatedTokens() + " tokens (prompt " + lastResult.promptTokens() + "): \""
                + lastResult.text() + "\"";
    }
}
