package dev.needle.spring;

import dev.needle.api.spi.Embedder;
import dev.needle.api.spi.Reranker;
import dev.needle.ingest.FileParser;
import java.util.List;
import org.springframework.util.ClassUtils;

/**
 * The optional Needle modules, reached only through these methods: a class from a module that is absent is
 * never loaded, and a setting that needs it fails with the dependency to add.
 */
final class OptionalModules {

    static final String ONNX = "dev.needle.onnx.OnnxEmbedder";
    static final String EMBED = "dev.needle.embed.HashingEmbedder";
    static final String TIKA = "dev.needle.tika.TikaFileParser";

    private OptionalModules() {}

    /** Checked against the application's class loader (the context's), not the starter's own. */
    static boolean present(String className, ClassLoader loader) {
        return ClassUtils.isPresent(className, loader);
    }

    static void require(String className, String setting, String artifact, ClassLoader loader) {
        if (!present(className, loader)) {
            throw new IllegalStateException(setting + " needs dev.needle:" + artifact + " on the classpath; add it "
                    + "as a dependency, or choose another setting");
        }
    }

    static Embedder embedder(NeedleProperties p, ClassLoader loader) {
        return switch (resolvedEmbedder(p, loader)) {
            case ONNX -> {
                require(ONNX, "needle.embedder=onnx", "needle-onnx", loader);
                yield Onnx.embedder(p.getOnnx().getModel());
            }
            case OPENAI -> {
                require(EMBED, "needle.embedder=openai", "needle-embed", loader);
                yield Embed.openAi(p.getOpenai());
            }
            case HASHING -> {
                require(EMBED, "needle.embedder=hashing", "needle-embed", loader);
                yield Embed.hashing();
            }
            default -> null;
        };
    }

    /**
     * Refuses settings that would have no effect, so a typo or a missing module is noticed rather than the
     * application quietly running some other way (keyword search instead of the model it names).
     *
     * @param embedderFromProperties whether the embedder is built from these properties (no application bean)
     * @param rerankerFromProperties whether the reranker is
     */
    static void refuseIneffective(NeedleProperties p, ClassLoader loader, boolean embedderFromProperties,
            boolean rerankerFromProperties) {
        if (!embedderFromProperties && p.getEmbedder() != NeedleProperties.EmbedderKind.AUTO) {
            throw new IllegalStateException("needle.embedder has no effect: the application defines its own "
                    + "Embedder bean");
        }
        if (!rerankerFromProperties && p.getReranker() != NeedleProperties.RerankerKind.NONE) {
            throw new IllegalStateException("needle.reranker has no effect: the application defines its own "
                    + "Reranker bean");
        }
        NeedleProperties.EmbedderKind kind = resolvedEmbedder(p, loader);
        if (p.getOnnx().getModel() != null && (!embedderFromProperties || kind != NeedleProperties.EmbedderKind.ONNX)) {
            throw new IllegalStateException("needle.onnx.model has no effect: " + (!embedderFromProperties
                    ? "the application defines its own Embedder bean"
                    : p.getEmbedder() == NeedleProperties.EmbedderKind.AUTO
                            ? "needle.embedder=auto uses ONNX only when dev.needle:needle-onnx is on the classpath"
                            : "needle.embedder is " + kind.name().toLowerCase(java.util.Locale.ROOT)));
        }
        if (p.getOnnx().getRerankerModel() != null
                && (!rerankerFromProperties || p.getReranker() != NeedleProperties.RerankerKind.ONNX)) {
            throw new IllegalStateException("needle.onnx.reranker-model has no effect: " + (!rerankerFromProperties
                    ? "the application defines its own Reranker bean" : "set needle.reranker=onnx"));
        }
        NeedleProperties.OpenAi o = p.getOpenai();
        NeedleProperties.OpenAi defaults = new NeedleProperties.OpenAi();
        boolean openAiSet = o.getApiKey() != null || o.getDimensions() != null || !o.getUrl().equals(defaults.getUrl())
                || !o.getModel().equals(defaults.getModel());
        if (openAiSet && (!embedderFromProperties || kind != NeedleProperties.EmbedderKind.OPENAI)) {
            throw new IllegalStateException("needle.openai.* has no effect: " + (!embedderFromProperties
                    ? "the application defines its own Embedder bean" : "set needle.embedder=openai"));
        }
    }

    /** AUTO resolved against the classpath. */
    static NeedleProperties.EmbedderKind resolvedEmbedder(NeedleProperties p, ClassLoader loader) {
        if (p.getEmbedder() != NeedleProperties.EmbedderKind.AUTO) {
            return p.getEmbedder();
        }
        return present(ONNX, loader) ? NeedleProperties.EmbedderKind.ONNX : NeedleProperties.EmbedderKind.NONE;
    }

    static Reranker reranker(NeedleProperties p, ClassLoader loader) {
        if (p.getReranker() == NeedleProperties.RerankerKind.NONE) {
            return null;
        }
        require(ONNX, "needle.reranker=onnx", "needle-onnx", loader);
        return Onnx.reranker(p.getOnnx().getRerankerModel());
    }

    /** Tika's parser when needle-tika is present (PDF, Office, ...), otherwise text formats only. */
    static List<FileParser> parsers(ClassLoader loader) {
        return present(TIKA, loader) ? List.of(Tika.parser()) : List.of();
    }

    private static final class Onnx {
        static Embedder embedder(String model) {
            dev.needle.onnx.OnnxEmbedder.Builder b = dev.needle.onnx.OnnxEmbedder.builder();
            if (model != null) {
                b.model(model);
            }
            return b.build();
        }

        static Reranker reranker(String model) {
            dev.needle.onnx.OnnxReranker.Builder b = dev.needle.onnx.OnnxReranker.builder();
            if (model != null) {
                b.model(model);
            }
            return b.build();
        }
    }

    private static final class Embed {
        static Embedder openAi(NeedleProperties.OpenAi o) {
            String key = o.getApiKey() != null ? o.getApiKey() : System.getenv("OPENAI_API_KEY");
            dev.needle.embed.OpenAiCompatibleEmbedder.Builder b = dev.needle.embed.OpenAiCompatibleEmbedder.builder()
                    .baseUrl(o.getUrl()).model(o.getModel()).apiKey(key);
            if (o.getDimensions() != null) {
                b.dimensions(o.getDimensions());
            } else if (o.getModel().startsWith("text-embedding-3")) {
                // As the CLI does: these models can shorten their vectors, and their full size (1536, 3072) is
                // more than the index takes.
                b.dimensions(dev.needle.core.index.LuceneIndex.MAX_VECTOR_DIMENSIONS);
            }
            return b.build();
        }

        static Embedder hashing() {
            return new dev.needle.embed.HashingEmbedder();
        }
    }

    private static final class Tika {
        static FileParser parser() {
            return dev.needle.tika.TikaFileParser.builder().build();
        }
    }
}
