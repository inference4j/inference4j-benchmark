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

import java.io.IOException;
import java.lang.management.ManagementFactory;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;

/**
 * Host description recorded in every result: CPU model, core counts, RAM and OS. The keys match
 * {@code python/harness.py}, so results from both sides can be checked for the same machine.
 */
final class SystemInfo {

    private SystemInfo() {
    }

    static Map<String, Object> collect() {
        Map<String, Object> info = new LinkedHashMap<>();
        String os = System.getProperty("os.name");
        info.put("os", os + " " + System.getProperty("os.version"));
        info.put("arch", System.getProperty("os.arch"));
        info.put("logical_cores", Runtime.getRuntime().availableProcessors());
        if (os.startsWith("Mac")) {
            put(info, "cpu_model", sysctl("machdep.cpu.brand_string"));
            putInt(info, "physical_cores", sysctl("hw.physicalcpu"));
            putInt(info, "performance_cores", sysctl("hw.perflevel0.physicalcpu"));
            putInt(info, "efficiency_cores", sysctl("hw.perflevel1.physicalcpu"));
        } else if (os.startsWith("Linux")) {
            put(info, "cpu_model", linuxCpuModel());
        }
        if (ManagementFactory.getOperatingSystemMXBean() instanceof com.sun.management.OperatingSystemMXBean bean) {
            info.put("ram_gb", Math.round(bean.getTotalMemorySize() / (1024.0 * 1024 * 1024)));
        }
        return info;
    }

    private static void put(Map<String, Object> info, String key, String value) {
        if (value != null && !value.isBlank()) {
            info.put(key, value.strip());
        }
    }

    private static void putInt(Map<String, Object> info, String key, String value) {
        if (value != null && !value.isBlank()) {
            try {
                info.put(key, Integer.parseInt(value.strip()));
            } catch (NumberFormatException ignored) {
            }
        }
    }

    private static String sysctl(String name) {
        try {
            Process process = new ProcessBuilder(List.of("sysctl", "-n", name)).redirectErrorStream(true).start();
            String out = new String(process.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
            if (!process.waitFor(5, TimeUnit.SECONDS) || process.exitValue() != 0) {
                return null;
            }
            return out;
        } catch (IOException e) {
            return null;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return null;
        }
    }

    private static String linuxCpuModel() {
        try {
            for (String line : Files.readAllLines(Path.of("/proc/cpuinfo"))) {
                if (line.startsWith("model name")) {
                    return line.substring(line.indexOf(':') + 1);
                }
            }
        } catch (IOException ignored) {
        }
        return null;
    }
}
