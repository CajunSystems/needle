package dev.needle.cli;

import dev.needle.api.spi.Embedder;
import dev.needle.core.index.LuceneIndex;
import dev.needle.embed.HashingEmbedder;
import dev.needle.embed.OpenAiCompatibleEmbedder;
import java.nio.file.Path;
import picocli.CommandLine.Option;

/** Options shared by commands that touch the index. Index and query must use the same embedder. */
final class EmbedderOptions {

    enum Kind { hashing, openai, none }

    @Option(names = {"-i", "--index"}, defaultValue = ".needle", description = "Index directory (default: ${DEFAULT-VALUE})")
    Path indexDir;

    @Option(names = "--embedder", defaultValue = "hashing",
            description = "hashing (offline, lexical-ish), openai (any OpenAI-compatible server), none (BM25 only). "
                    + "Default: ${DEFAULT-VALUE}")
    Kind kind;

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

    Embedder build() {
        Integer dims = effectiveDims();
        return switch (kind) {
            case none -> null;
            case hashing -> dims == null ? new HashingEmbedder() : new HashingEmbedder(dims);
            case openai -> {
                var b = OpenAiCompatibleEmbedder.builder().baseUrl(url).model(model).apiKey(System.getenv(keyEnv));
                if (dims != null) {
                    b.dimensions(dims);
                }
                yield b.build();
            }
        };
    }
}
