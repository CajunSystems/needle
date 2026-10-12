package dev.needle.api.model;

import java.time.Duration;
import java.util.List;

/** Per-query record of what each pipeline stage did; makes relevance debuggable. */
public record Trace(List<Stage> stages) {

    public Trace {
        stages = List.copyOf(stages);
    }

    public Duration total() {
        return stages.stream().map(Stage::elapsed).reduce(Duration.ZERO, Duration::plus);
    }

    /**
     * @param name stage name, e.g. {@code rewrite}, {@code embed} (query embedding), {@code lexical},
     *             {@code semantic}, {@code fusion}, {@code rerank}; a deep search records {@code searchN} (new
     *             passages found in round N) and {@code judgeN} (passages kept after it)
     */
    public record Stage(String name, Duration elapsed, int resultCount) {}
}
