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

import ai.onnxruntime.OrtSession;
import io.github.inference4j.session.SessionConfigurer;

/**
 * ONNX Runtime thread settings shared by every benchmark, the same on the Python side:
 * {@value #INTRA_OP} intra-op threads, {@value #INTER_OP} inter-op thread.
 */
public final class Threads {

    public static final int INTRA_OP = 4;
    public static final int INTER_OP = 1;

    public static final SessionConfigurer PINNED = (OrtSession.SessionOptions options) -> {
        options.setIntraOpNumThreads(INTRA_OP);
        options.setInterOpNumThreads(INTER_OP);
    };

    private Threads() {
    }
}
