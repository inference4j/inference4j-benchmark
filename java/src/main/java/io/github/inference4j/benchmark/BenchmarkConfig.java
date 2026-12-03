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

package io.github.inference4j.benchmark;

/**
 * What one benchmark measures. {@code variant} names a second input for the same model (for example
 * {@code "sentence"} and {@code "paragraph"}); it is part of the result file name, or {@code null}.
 */
public record BenchmarkConfig(
        String inference4jModelId,
        String modelName,
        String taskType,
        String inputDescription,
        String device,
        int warmupRuns,
        int measuredRuns,
        String variant) {

    public BenchmarkConfig(String inference4jModelId, String modelName, String taskType, String inputDescription,
                           String device, int warmupRuns, int measuredRuns) {
        this(inference4jModelId, modelName, taskType, inputDescription, device, warmupRuns, measuredRuns, null);
    }
}
