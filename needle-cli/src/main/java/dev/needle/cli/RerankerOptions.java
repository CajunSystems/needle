package dev.needle.cli;

import dev.needle.api.spi.Reranker;
import dev.needle.core.Needle;
import dev.needle.embed.HttpReranker;
import dev.needle.onnx.OnnxReranker;
import dev.needle.onnx.OnnxRerankerModel;
import java.nio.file.Path;
import picocli.CommandLine.Option;

/** Optional reranking stage, shared by commands that search. */
final class RerankerOptions {

    enum Kind { none, onnx, http }

    static final int DEFAULT_DEPTH = 50;
    static final String DEFAULT_KEY_ENV = "RERANK_API_KEY";

    @Option(names = "--reranker", defaultValue = "none",
            description = "none, onnx (a cross-encoder in-process, no API key), or http (a Cohere/Jina/vLLM-style "
                    + "/rerank endpoint). Default: ${DEFAULT-VALUE}")
    Kind kind;

    @Option(names = "--rerank-onnx-model",
            description = "Model for --reranker onnx (default: " + OnnxRerankerModel.DEFAULT_ID + ")")
    String onnxModel;

    @Option(names = "--rerank-onnx-model-dir",
            description = "Load the --reranker onnx model from this directory instead of downloading it")
    Path onnxModelDir;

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

    /** The reranker {@link #apply} built, if it holds native resources to release. */
    private AutoCloseable built;

    boolean enabled() {
        return kind != Kind.none;
    }

    /**
     * Fails fast on inconsistent flags: settings for a reranker that is not selected would otherwise be
     * silently ignored, leaving a user to conclude that reranking made no difference.
     */
    void validate() {
        boolean httpFlags = url != null || model != null || keyEnv != null;
        boolean onnxFlags = onnxModel != null || onnxModelDir != null;
        if (kind == Kind.none && (httpFlags || onnxFlags || depth != null)) {
            throw new IllegalArgumentException("--rerank-* options have no effect without --reranker onnx|http");
        }
        if (kind != Kind.http && httpFlags) {
            throw new IllegalArgumentException("--rerank-url/--rerank-model/--rerank-key-env only apply to "
                    + "--reranker http");
        }
        if (kind != Kind.onnx && onnxFlags) {
            throw new IllegalArgumentException("--rerank-onnx-model/--rerank-onnx-model-dir only apply to "
                    + "--reranker onnx");
        }
        if (kind == Kind.http && (url == null || model == null)) {
            throw new IllegalArgumentException("--reranker http requires --rerank-url and --rerank-model");
        }
        if (kind == Kind.onnx && onnxModel != null) {
            OnnxRerankerModel.byId(onnxModel); // an unknown id names the known ones before any download
        }
        if (depth != null && depth < 1) {
            throw new IllegalArgumentException("--rerank-depth must be >= 1");
        }
    }

    /**
     * Validates, then configures the reranker (and its depth) on the builder, if one is requested. Call
     * {@link #release()} when finished: an ONNX reranker holds a native session.
     */
    Needle.Builder apply(Needle.Builder builder) {
        validate();
        if (!enabled()) {
            return builder;
        }
        return builder.reranker(build()).rerankDepth(depth == null ? DEFAULT_DEPTH : depth);
    }

    private Reranker build() {
        if (kind == Kind.onnx) {
            OnnxReranker.Builder b = OnnxReranker.builder()
                    .model(onnxModel == null ? OnnxRerankerModel.DEFAULT_ID : onnxModel);
            if (onnxModelDir != null) {
                b.modelDir(onnxModelDir);
            }
            OnnxReranker reranker = b.build();
            built = reranker;
            return reranker;
        }
        String envName = keyEnv == null ? DEFAULT_KEY_ENV : keyEnv;
        String key = System.getenv(envName);
        if (key == null || key.isBlank()) {
            System.err.println("warning: $" + envName + " is not set; sending rerank requests without an API key "
                    + "(fine for a local server, a 401 otherwise)");
        }
        return HttpReranker.builder().url(url).model(model).apiKey(key).build();
    }

    /** Releases the reranker's native resources, if it holds any; a no-op otherwise. */
    void release() {
        if (built != null) {
            try {
                built.close();
            } catch (Exception e) {
                System.err.println("warning: could not release the reranker: " + e.getMessage());
            }
            built = null;
        }
    }
}
