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

import com.fasterxml.jackson.annotation.JsonInclude;

import java.util.List;
import java.util.Map;

@JsonInclude(JsonInclude.Include.NON_NULL)
public class BenchmarkResult {

    private String inference4jModelId;
    private String framework;
    private String modelName;
    private String taskType;
    private String device;
    private String inputDescription;
    private double loadSeconds;
    private int warmupRuns;
    private int measuredRuns;
    private List<RunResult> runs;
    private Statistics statistics;
    private Map<String, Object> metadata;
    private String variant;
    private Map<String, Object> outputMetrics;

    public BenchmarkResult() {
    }

    public BenchmarkResult(BenchmarkConfig config, double loadSeconds,
                           List<RunResult> runs, Statistics statistics,
                           Map<String, Object> metadata) {
        this.inference4jModelId = config.inference4jModelId();
        this.framework = "inference4j";
        this.modelName = config.modelName();
        this.taskType = config.taskType();
        this.device = config.device();
        this.inputDescription = config.inputDescription();
        this.loadSeconds = loadSeconds;
        this.warmupRuns = config.warmupRuns();
        this.measuredRuns = config.measuredRuns();
        this.runs = runs;
        this.statistics = statistics;
        this.metadata = metadata;
        this.variant = config.variant();
    }

    public String getInference4jModelId() { return inference4jModelId; }
    public void setInference4jModelId(String inference4jModelId) { this.inference4jModelId = inference4jModelId; }

    public String getFramework() { return framework; }
    public void setFramework(String framework) { this.framework = framework; }

    public String getModelName() { return modelName; }
    public void setModelName(String modelName) { this.modelName = modelName; }

    public String getTaskType() { return taskType; }
    public void setTaskType(String taskType) { this.taskType = taskType; }

    public String getDevice() { return device; }
    public void setDevice(String device) { this.device = device; }

    public String getInputDescription() { return inputDescription; }
    public void setInputDescription(String inputDescription) { this.inputDescription = inputDescription; }

    public double getLoadSeconds() { return loadSeconds; }
    public void setLoadSeconds(double loadSeconds) { this.loadSeconds = loadSeconds; }

    public int getWarmupRuns() { return warmupRuns; }
    public void setWarmupRuns(int warmupRuns) { this.warmupRuns = warmupRuns; }

    public int getMeasuredRuns() { return measuredRuns; }
    public void setMeasuredRuns(int measuredRuns) { this.measuredRuns = measuredRuns; }

    public List<RunResult> getRuns() { return runs; }
    public void setRuns(List<RunResult> runs) { this.runs = runs; }

    public Statistics getStatistics() { return statistics; }
    public void setStatistics(Statistics statistics) { this.statistics = statistics; }

    public Map<String, Object> getMetadata() { return metadata; }
    public void setMetadata(Map<String, Object> metadata) { this.metadata = metadata; }

    /** A second input for the same model, part of the file name; {@code null} when there is only one. */
    public String getVariant() { return variant; }
    public void setVariant(String variant) { this.variant = variant; }

    /** What one call produced (generated tokens, audio seconds), for throughput and real-time factor. */
    public Map<String, Object> getOutputMetrics() { return outputMetrics; }
    public void setOutputMetrics(Map<String, Object> outputMetrics) { this.outputMetrics = outputMetrics; }
}
