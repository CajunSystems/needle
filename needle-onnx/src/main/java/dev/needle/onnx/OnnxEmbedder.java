package dev.needle.onnx;

import dev.needle.api.spi.Embedder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Embedder that runs a sentence-transformer model in this JVM with ONNX Runtime: no API key, no sidecar
 * process and no network call at query time.
 *
 * <p>Weights are fetched once by {@link ModelCache} and then read from disk. The pooling strategy and
 * query prefix come from {@link OnnxModel}, because getting either wrong degrades ranking quality
 * without producing an error.
 *
 * <p>Thread-safe: {@code OrtSession.run} is safe to call concurrently, and nothing else here is mutable
 * after construction. {@link #close()} releases the native session; a closed embedder cannot be reused.
 * Needle does not close embedders it was given, so whoever builds one owns it.
 */
public final class OnnxEmbedder implements Embedder, AutoCloseable {

    /** Documents per inference call. Larger batches amortise less than they cost in peak memory. */
    public static final int DEFAULT_BATCH_SIZE = 16;

    private final OnnxModel model;
    private final BertSession bert;
    private final int batchSize;
    private final int maxTokens;

    private OnnxEmbedder(Builder b) {
        this.model = b.model;
        this.batchSize = b.batchSize;
        this.maxTokens = b.maxTokens == 0 ? b.model.maxTokens() : Math.min(b.maxTokens, b.model.maxTokens());
        this.bert = BertSession.load(b.model, b.model.onnxPath(), b.model.vocabPath(), b.model.lowercase(),
                b.modelDir, b.cache, b.threads);
    }

    public static Builder builder() {
        return new Builder();
    }

    /** Fetches (if needed) and loads the default model, {@link OnnxModel#BGE_SMALL_EN_V15}. */
    public static OnnxEmbedder createDefault() {
        return builder().build();
    }

    public OnnxModel model() {
        return model;
    }

    @Override
    public int dimensions() {
        return model.dimensions();
    }

    @Override
    public String fingerprint() {
        // Everything that changes the vectors: OnnxModel is a public record, so two models can share an id.
        return "onnx:" + model.id() + "@" + model.revision() + ":" + model.pooling().name().toLowerCase(java.util.Locale.ROOT)
                + ":lower=" + model.lowercase() + ":q=" + model.queryPrefix() + ":max=" + maxTokens;
    }

    @Override
    public float[] embedQuery(String query) {
        return infer(List.of(model.queryPrefix() + query)).get(0);
    }

    @Override
    public List<float[]> embedDocuments(List<String> texts) {
        if (texts.isEmpty()) {
            return List.of();
        }
        List<float[]> out = new ArrayList<>(texts.size());
        for (int from = 0; from < texts.size(); from += batchSize) {
            out.addAll(infer(texts.subList(from, Math.min(from + batchSize, texts.size()))));
        }
        return out;
    }

    private List<float[]> infer(List<String> texts) {
        WordPieceTokenizer.Batch batch = bert.tokenizer().encodeBatch(texts, maxTokens);
        Object value = bert.run(batch.inputIds(), batch.attentionMask(), null);
        if (!(value instanceof float[][][] tokenVectors)) {
            throw new ModelException("Expected the model's first output to be "
                    + "[batch][tokens][hidden] floats, got " + value.getClass().getSimpleName());
        }
        return Pooler.pool(tokenVectors, batch.attentionMask(), model.pooling(), model.dimensions(), model.id());
    }

    @Override
    public void close() {
        bert.close();
    }

    public static final class Builder {
        private OnnxModel model = OnnxModel.BGE_SMALL_EN_V15;
        private Path modelDir;
        private ModelCache cache;
        private int batchSize = DEFAULT_BATCH_SIZE;
        private int threads;
        private int maxTokens;

        public Builder model(OnnxModel model) {
            this.model = model;
            return this;
        }

        /** Looks up a shipped model by short id, e.g. {@code bge-small-en-v1.5}. */
        public Builder model(String id) {
            return model(OnnxModel.byId(id));
        }

        /**
         * Loads weights from this directory instead of the cache, for air-gapped deployments. The
         * directory may hold the files flat or in the repo's own layout.
         */
        public Builder modelDir(Path modelDir) {
            this.modelDir = modelDir;
            return this;
        }

        public Builder cache(ModelCache cache) {
            this.cache = cache;
            return this;
        }

        public Builder batchSize(int batchSize) {
            if (batchSize < 1) {
                throw new IllegalArgumentException("batchSize must be >= 1: " + batchSize);
            }
            this.batchSize = batchSize;
            return this;
        }

        /** Intra-op threads for ONNX Runtime; 0 uses {@code $NEEDLE_ONNX_THREADS}, else one per core. */
        public Builder threads(int threads) {
            this.threads = threads;
            return this;
        }

        /** Caps tokens per text; never exceeds the model's own limit. Shorter is faster. */
        public Builder maxTokens(int maxTokens) {
            if (maxTokens < 2) {
                throw new IllegalArgumentException("maxTokens must leave room for [CLS] and [SEP]: " + maxTokens);
            }
            this.maxTokens = maxTokens;
            return this;
        }

        public OnnxEmbedder build() {
            if (modelDir != null && cache != null) {
                throw new IllegalArgumentException("Set either modelDir or cache, not both");
            }
            return new OnnxEmbedder(this);
        }
    }
}
