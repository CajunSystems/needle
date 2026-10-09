package dev.needle.onnx;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import dev.needle.api.spi.Embedder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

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

    private static final String INPUT_IDS = "input_ids";
    private static final String ATTENTION_MASK = "attention_mask";
    private static final String TOKEN_TYPE_IDS = "token_type_ids";

    private final OnnxModel model;
    private final WordPieceTokenizer tokenizer;
    private final OrtEnvironment environment;
    private final OrtSession session;
    private final Set<String> inputNames;
    private final int batchSize;
    private final int maxTokens;

    private OnnxEmbedder(Builder b) {
        this.model = b.model;
        this.batchSize = b.batchSize;
        this.maxTokens = b.maxTokens == 0 ? b.model.maxTokens() : Math.min(b.maxTokens, b.model.maxTokens());

        Path onnx;
        Path vocab;
        if (b.modelDir != null) {
            onnx = resolveLocal(b.modelDir, b.model.onnxPath());
            vocab = resolveLocal(b.modelDir, b.model.vocabPath());
        } else {
            ModelCache cache = b.cache != null ? b.cache : new ModelCache();
            cache.ensure(b.model);
            onnx = cache.resolve(b.model, b.model.onnxPath());
            vocab = cache.resolve(b.model, b.model.vocabPath());
        }

        this.tokenizer = WordPieceTokenizer.fromVocab(vocab, b.model.lowercase());
        this.environment = OrtEnvironment.getEnvironment();
        this.session = openSession(environment, onnx, b.threads);
        this.inputNames = session.getInputNames();
        if (!inputNames.contains(INPUT_IDS) || !inputNames.contains(ATTENTION_MASK)) {
            // The caller never receives an embedder to close, so the ~130 MB session must be released here.
            closeQuietly(session);
            throw new ModelException("ONNX model " + onnx + " does not look like a BERT encoder; expected inputs "
                    + INPUT_IDS + " and " + ATTENTION_MASK + ", found " + inputNames);
        }
    }

    private static OrtSession openSession(OrtEnvironment environment, Path onnx, int threads) {
        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            if (threads > 0) {
                options.setIntraOpNumThreads(threads);
            }
            return environment.createSession(onnx.toString(), options);
        } catch (OrtException e) {
            throw new ModelException("Cannot load ONNX model " + onnx + ": " + e.getMessage(), e);
        }
    }

    private static void closeQuietly(OrtSession session) {
        try {
            session.close();
        } catch (OrtException ignored) {
            // Already failing with a more useful message.
        }
    }

    private static Path resolveLocal(Path dir, String repoPath) {
        Path flat = dir.resolve(ModelCache.fileName(repoPath));
        if (Files.isRegularFile(flat)) {
            return flat;
        }
        Path nested = dir.resolve(repoPath);
        if (Files.isRegularFile(nested)) {
            return nested;
        }
        throw new ModelException("Model directory " + dir + " has neither " + flat.getFileName()
                + " nor " + repoPath);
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
        WordPieceTokenizer.Batch batch = tokenizer.encodeBatch(texts, maxTokens);
        Map<String, OnnxTensor> inputs = new LinkedHashMap<>(4);
        try {
            inputs.put(INPUT_IDS, OnnxTensor.createTensor(environment, batch.inputIds()));
            inputs.put(ATTENTION_MASK, OnnxTensor.createTensor(environment, batch.attentionMask()));
            if (inputNames.contains(TOKEN_TYPE_IDS)) {
                // All zeros: Needle encodes single texts, never sentence pairs, but BERT graphs often
                // declare the input anyway.
                inputs.put(TOKEN_TYPE_IDS, OnnxTensor.createTensor(environment,
                        new long[batch.size()][batch.width()]));
            }
            try (OrtSession.Result result = session.run(inputs)) {
                Object value = result.get(0).getValue();
                if (!(value instanceof float[][][] tokenVectors)) {
                    throw new ModelException("Expected the model's first output to be "
                            + "[batch][tokens][hidden] floats, got " + value.getClass().getSimpleName());
                }
                return Pooler.pool(tokenVectors, batch.attentionMask(), model.pooling(),
                        model.dimensions(), model.id());
            }
        } catch (OrtException e) {
            throw new ModelException("Inference failed: " + e.getMessage(), e);
        } finally {
            inputs.values().forEach(OnnxTensor::close);
        }
    }

    @Override
    public void close() {
        try {
            session.close();
        } catch (OrtException e) {
            throw new ModelException("Cannot release ONNX session: " + e.getMessage(), e);
        }
        // OrtEnvironment is a shared singleton; other embedders may still need it, so it is not closed.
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

        /** Intra-op threads for ONNX Runtime; 0 leaves its default (one per core). */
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
