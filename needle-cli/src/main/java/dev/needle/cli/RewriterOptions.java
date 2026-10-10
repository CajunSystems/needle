package dev.needle.cli;

import dev.needle.anthropic.AnthropicQueryRewriter;
import dev.needle.api.spi.QueryRewriter;
import picocli.CommandLine.Option;

/** Optional query rewriting stage, shared by commands that search. */
final class RewriterOptions {

    enum Kind { none, anthropic }

    @Option(names = "--rewriter", defaultValue = "none",
            description = "none, or anthropic (Claude rewrites each query before searching; needs ANTHROPIC_API_KEY "
                    + "and adds an API call per query). Default: ${DEFAULT-VALUE}")
    Kind kind;

    @Option(names = "--rewrite-model",
            description = "Claude model for --rewriter anthropic (default: " + AnthropicQueryRewriter.DEFAULT_MODEL
                    + ", fast and cheap; " + AnthropicQueryRewriter.OPUS + " rewrites better but is slower and costs more)")
    String model;

    @Option(names = "--rewrite-corpus",
            description = "What the index contains, e.g. \"the uv Python package manager docs\"; helps the model "
                    + "use the documents' vocabulary")
    String corpus;

    @Option(names = "--rewrite-queries",
            description = "Alternative queries per search, at most (default: 3)")
    Integer maxQueries;

    @Option(names = "--no-rewrite-hyde",
            description = "Do not also search a hypothetical answer written by the model")
    boolean noHyde;

    private AnthropicQueryRewriter built;

    /** Environment lookup; replaced in tests. */
    java.util.function.Function<String, String> env = System::getenv;

    boolean enabled() {
        return kind != Kind.none;
    }

    /** Fails fast on settings that would otherwise be silently ignored. */
    void validate() {
        if (kind == Kind.none && (model != null || corpus != null || maxQueries != null || noHyde)) {
            throw new IllegalArgumentException("--rewrite-* options have no effect without --rewriter anthropic");
        }
        if (maxQueries != null && maxQueries < 0) {
            throw new IllegalArgumentException("--rewrite-queries must be >= 0");
        }
        if (maxQueries != null && maxQueries == 0 && noHyde) {
            throw new IllegalArgumentException("--rewrite-queries 0 with --no-rewrite-hyde leaves nothing to rewrite");
        }
        // Checked here, before an embedder download: without a key the API answers 401, which reads like a bad key.
        if (kind == Kind.anthropic && !AnthropicQueryRewriter.hasEnvKey(env)) {
            throw new IllegalArgumentException("--rewriter anthropic needs an API key: set ANTHROPIC_API_KEY");
        }
    }

    /** The configured rewriter, or null for none. Call {@link #release()} when finished. */
    QueryRewriter build() {
        validate();
        if (!enabled()) {
            return null;
        }
        AnthropicQueryRewriter.Builder b = AnthropicQueryRewriter.builder().corpus(corpus).hypotheticalAnswer(!noHyde);
        if (model != null) {
            b.model(model);
        }
        if (maxQueries != null) {
            b.maxQueries(maxQueries);
        }
        built = b.build();
        return built;
    }

    void release() {
        if (built != null) {
            built.close();
            built = null;
        }
    }
}
