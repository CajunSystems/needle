package dev.needle.cli;

import dev.needle.core.Needle;
import dev.needle.embed.HttpReranker;
import picocli.CommandLine.Option;

/** Optional reranking stage, shared by commands that search. */
final class RerankerOptions {

    enum Kind { none, http }

    static final int DEFAULT_DEPTH = 50;
    static final String DEFAULT_KEY_ENV = "RERANK_API_KEY";

    @Option(names = "--reranker", defaultValue = "none",
            description = "none, or http (a Cohere/Jina/vLLM-style /rerank endpoint). Default: ${DEFAULT-VALUE}")
    Kind kind;

    @Option(names = "--rerank-url", description = "Full rerank endpoint, e.g. https://api.jina.ai/v1/rerank")
    String url;

    @Option(names = "--rerank-model", description = "Reranker model name, e.g. jina-reranker-v2-base-multilingual")
    String model;

    @Option(names = "--rerank-key-env",
            description = "Environment variable holding the API key (default: " + DEFAULT_KEY_ENV + ")")
    String keyEnv;

    @Option(names = "--rerank-depth",
            description = "Fused candidates sent to the reranker (default: " + DEFAULT_DEPTH + "); each costs reranker time")
    Integer depth;

    boolean enabled() {
        return kind != Kind.none;
    }

    /**
     * Fails fast on inconsistent flags: reranker settings without {@code --reranker http} would otherwise be
     * silently ignored, leaving a user to conclude that reranking made no difference.
     */
    void validate() {
        if (kind == Kind.none) {
            if (url != null || model != null || keyEnv != null || depth != null) {
                throw new IllegalArgumentException("--rerank-url/--rerank-model/--rerank-key-env/--rerank-depth "
                        + "have no effect without --reranker http");
            }
            return;
        }
        if (url == null || model == null) {
            throw new IllegalArgumentException("--reranker http requires --rerank-url and --rerank-model");
        }
        if (depth != null && depth < 1) {
            throw new IllegalArgumentException("--rerank-depth must be >= 1");
        }
    }

    /** Validates, then configures the reranker (and its depth) on the builder, if one is requested. */
    Needle.Builder apply(Needle.Builder builder) {
        validate();
        if (!enabled()) {
            return builder;
        }
        String envName = keyEnv == null ? DEFAULT_KEY_ENV : keyEnv;
        String key = System.getenv(envName);
        if (key == null || key.isBlank()) {
            System.err.println("warning: $" + envName + " is not set; sending rerank requests without an API key "
                    + "(fine for a local server, a 401 otherwise)");
        }
        return builder
                .reranker(HttpReranker.builder().url(url).model(model).apiKey(key).build())
                .rerankDepth(depth == null ? DEFAULT_DEPTH : depth);
    }
}
