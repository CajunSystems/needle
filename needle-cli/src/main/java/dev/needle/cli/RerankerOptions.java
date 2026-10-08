package dev.needle.cli;

import dev.needle.api.spi.Reranker;
import dev.needle.embed.HttpReranker;
import picocli.CommandLine.Option;

/** Optional reranking stage, shared by commands that search. */
final class RerankerOptions {

    enum Kind { none, http }

    @Option(names = "--reranker", defaultValue = "none",
            description = "none, or http (a Cohere/Jina/vLLM-style /rerank endpoint). Default: ${DEFAULT-VALUE}")
    Kind kind;

    @Option(names = "--rerank-url", description = "Full rerank endpoint, e.g. https://api.jina.ai/v1/rerank")
    String url;

    @Option(names = "--rerank-model", description = "Reranker model name, e.g. jina-reranker-v2-base-multilingual")
    String model;

    @Option(names = "--rerank-key-env", defaultValue = "RERANK_API_KEY",
            description = "Environment variable holding the API key (default: ${DEFAULT-VALUE})")
    String keyEnv;

    @Option(names = "--rerank-depth", defaultValue = "50",
            description = "Fused candidates sent to the reranker (default: ${DEFAULT-VALUE}); each costs reranker time")
    int depth;

    boolean enabled() {
        return kind != Kind.none;
    }

    /** The configured reranker, or the no-op one. */
    Reranker build() {
        if (kind == Kind.none) {
            return Reranker.noop();
        }
        if (url == null || model == null) {
            throw new IllegalArgumentException("--reranker http requires --rerank-url and --rerank-model");
        }
        return HttpReranker.builder().url(url).model(model).apiKey(System.getenv(keyEnv)).build();
    }
}
