package dev.needle.cli;

import dev.needle.api.spi.Embedder;
import dev.needle.core.index.LuceneIndex;
import dev.needle.embed.HashingEmbedder;
import dev.needle.embed.OpenAiCompatibleEmbedder;
import dev.needle.onnx.OnnxEmbedder;
import dev.needle.onnx.OnnxModel;
import java.nio.file.Path;
import picocli.CommandLine.Option;

/** Options shared by commands that touch the index. Index and query must use the same embedder. */
final class EmbedderOptions {

    enum Kind { hashing, onnx, openai, none }

    @Option(names = {"-i", "--index"}, defaultValue = ".needle", description = "Index directory (default: ${DEFAULT-VALUE})")
    Path indexDir;

    @Option(names = "--embedder", defaultValue = "hashing",
            description = "hashing (offline, lexical-ish), onnx (real semantics in-process, no API key), "
                    + "openai (any OpenAI-compatible server), none (BM25 only). Default: ${DEFAULT-VALUE}")
    Kind kind;

    @Option(names = "--onnx-model", defaultValue = OnnxModel.DEFAULT_ID,
            description = "Model for --embedder onnx. Default: ${DEFAULT-VALUE}")
    String onnxModel;

    @Option(names = "--onnx-model-dir",
            description = "Load the ONNX model from this directory instead of downloading it "
                    + "(for air-gapped machines). Must contain the model and vocabulary files.")
    Path onnxModelDir;

    @Option(names = "--embed-url", defaultValue = "https://api.openai.com/v1",
            description = "Base URL for --embedder openai, e.g. http://localhost:11434/v1 for Ollama")
    String url;

    @Option(names = "--embed-model", defaultValue = "text-embedding-3-small", description = "Embedding model name")
    String model;

    @Option(names = "--embed-dims",
            description = "Vector size to request/use (max 1024). Defaults to 1024 for OpenAI text-embedding-3-* "
                    + "models (their native size exceeds Lucene's limit); otherwise probed from the server.")
    Integer dims;

    @Option(names = "--embed-key-env", defaultValue = "OPENAI_API_KEY",
            description = "Environment variable holding the API key")
    String keyEnv;

    /**
     * Fails fast on flags that the chosen embedder ignores, which would otherwise leave a user wondering
     * why an option made no difference.
     */
    void validate() {
        if (kind != Kind.onnx && onnxModelDir != null) {
            throw new IllegalArgumentException("--onnx-model-dir has no effect without --embedder onnx");
        }
        if (kind == Kind.onnx && dims != null) {
            throw new IllegalArgumentException("--embed-dims has no effect with --embedder onnx: the model "
                    + "determines its own vector size (" + OnnxModel.byId(onnxModel).dimensions() + " for "
                    + onnxModel + ")");
        }
    }

    /** The explicit size, or 1024 for OpenAI v3 models (which can shorten vectors), else unknown. */
    Integer effectiveDims() {
        if (dims != null) {
            return dims;
        }
        if (kind == Kind.openai && model.startsWith("text-embedding-3")) {
            return LuceneIndex.MAX_VECTOR_DIMENSIONS;
        }
        return null;
    }

    /**
     * Builds the embedder, or null for {@code --embedder none}. Pass the result to
     * {@link #release(Embedder)} when finished: an ONNX embedder holds a native session.
     */
    Embedder build() {
        validate();
        Integer dims = effectiveDims();
        return switch (kind) {
            case none -> null;
            case hashing -> dims == null ? new HashingEmbedder() : new HashingEmbedder(dims);
            case onnx -> {
                var b = OnnxEmbedder.builder().model(onnxModel);
                if (onnxModelDir != null) {
                    b.modelDir(onnxModelDir);
                }
                yield b.build();
            }
            case openai -> {
                var b = OpenAiCompatibleEmbedder.builder().baseUrl(url).model(model).apiKey(System.getenv(keyEnv));
                if (dims != null) {
                    b.dimensions(dims);
                }
                yield b.build();
            }
        };
    }

    /** Releases native resources for embedders that hold them; a no-op for the rest. */
    static void release(Embedder embedder) {
        if (embedder instanceof AutoCloseable closeable) {
            try {
                closeable.close();
            } catch (Exception e) {
                // Nothing useful is left to do at shutdown, and the real result is already printed.
                System.err.println("warning: could not release the embedder: " + e.getMessage());
            }
        }
    }
}
