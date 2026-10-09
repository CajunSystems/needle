package dev.needle.onnx;

import dev.needle.api.model.Hit;
import dev.needle.api.spi.Reranker;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.IntStream;

/**
 * Reranker that runs a cross-encoder in this JVM with ONNX Runtime: each candidate is read together with
 * the query, which a bi-encoder (embedding) model never does, with no API key and no network call.
 *
 * <p>Cost grows with the number of candidates times their length, so {@code rerankDepth} on the
 * {@code Needle} builder is the main latency knob; {@link Builder#maxTokens} is the other.
 *
 * <p>Scores are the model's raw logits (its declared activation is the identity), so they are only
 * comparable within one result list. Thread-safe; {@link #close()} releases the native session. Needle
 * does not close rerankers it was given, so whoever builds one owns it.
 */
public final class OnnxReranker implements Reranker, AutoCloseable {

    /** Pairs per inference call. */
    public static final int DEFAULT_BATCH_SIZE = 16;

    private static final String STAGE = "rerank";

    private final OnnxRerankerModel model;
    private final BertSession bert;
    private final int batchSize;
    private final int maxTokens;

    private OnnxReranker(Builder b) {
        this.model = b.model;
        this.batchSize = b.batchSize;
        this.maxTokens = b.maxTokens == 0 ? b.model.maxTokens() : Math.min(b.maxTokens, b.model.maxTokens());
        this.bert = BertSession.load(b.model, b.model.onnxPath(), b.model.vocabPath(), b.model.lowercase(),
                b.modelDir, b.cache, b.threads);
    }

    public static Builder builder() {
        return new Builder();
    }

    /** Fetches (if needed) and loads the default model, {@link OnnxRerankerModel#MS_MARCO_MINILM_L6_V2}. */
    public static OnnxReranker createDefault() {
        return builder().build();
    }

    public OnnxRerankerModel model() {
        return model;
    }

    @Override
    public List<Hit> rerank(String query, List<Hit> candidates, int limit) {
        if (candidates.isEmpty() || limit < 1) {
            return List.of();
        }
        float[] scores = score(query, candidates.stream().map(h -> h.chunk().text()).toList());
        // Stable on ties: the earlier fused rank wins, as with the HTTP reranker.
        List<Integer> order = IntStream.range(0, scores.length).boxed()
                .sorted(Comparator.<Integer>comparingDouble(i -> scores[i]).reversed()
                        .thenComparing(Comparator.naturalOrder()))
                .limit(limit)
                .toList();
        List<Hit> out = new ArrayList<>(order.size());
        for (int i : order) {
            Hit original = candidates.get(i);
            Map<String, Integer> ranks = new LinkedHashMap<>(original.stageRanks());
            ranks.put(STAGE, out.size() + 1);
            out.add(new Hit(original.chunk(), scores[i], ranks));
        }
        return out;
    }

    /** Relevance of each passage to the query, in input order; higher is more relevant. */
    public float[] score(String query, List<String> passages) {
        float[] scores = new float[passages.size()];
        int[] queryIds = bert.tokenizer().tokenize(query); // once, not once per batch
        for (int from = 0; from < passages.size(); from += batchSize) {
            List<String> slice = passages.subList(from, Math.min(from + batchSize, passages.size()));
            WordPieceTokenizer.PairBatch batch = bert.tokenizer().encodePairBatch(queryIds, slice, maxTokens);
            Object value = bert.run(batch.inputIds(), batch.attentionMask(), batch.tokenTypeIds());
            if (!(value instanceof float[][] logits) || logits.length != slice.size()
                    || (logits.length > 0 && logits[0].length != 1)) {
                throw new ModelException("Expected the reranker's first output to be [batch][1] floats (one "
                        + "relevance logit per pair), got " + describe(value) + "; " + model.id()
                        + " may not be a single-label cross-encoder");
            }
            for (int i = 0; i < logits.length; i++) {
                // Sorting puts NaN above every real score, so one bad logit would take rank 1.
                if (!Float.isFinite(logits[i][0])) {
                    throw new ModelException(model.id() + " produced a non-finite score (" + logits[i][0]
                            + ") for passage " + (from + i) + "; the model or its input is broken");
                }
                scores[from + i] = logits[i][0];
            }
        }
        return scores;
    }

    private static String describe(Object value) {
        if (value instanceof float[][] matrix) {
            return "[" + matrix.length + "][" + (matrix.length == 0 ? 0 : matrix[0].length) + "] floats";
        }
        return value.getClass().getSimpleName();
    }

    @Override
    public void close() {
        bert.close();
    }

    public static final class Builder {
        private OnnxRerankerModel model = OnnxRerankerModel.MS_MARCO_MINILM_L6_V2;
        private Path modelDir;
        private ModelCache cache;
        private int batchSize = DEFAULT_BATCH_SIZE;
        private int threads;
        private int maxTokens;

        public Builder model(OnnxRerankerModel model) {
            this.model = model;
            return this;
        }

        /** Looks up a shipped reranker by short id, e.g. {@code ms-marco-MiniLM-L6-v2}. */
        public Builder model(String id) {
            return model(OnnxRerankerModel.byId(id));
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

        /**
         * Caps tokens per query-passage pair; never exceeds the model's own limit. Shorter is faster but
         * the reranker then only reads the start of long passages.
         */
        public Builder maxTokens(int maxTokens) {
            if (maxTokens < 3) {
                throw new IllegalArgumentException("maxTokens must leave room for [CLS] and two [SEP]: " + maxTokens);
            }
            this.maxTokens = maxTokens;
            return this;
        }

        public OnnxReranker build() {
            if (modelDir != null && cache != null) {
                throw new IllegalArgumentException("Set either modelDir or cache, not both");
            }
            return new OnnxReranker(this);
        }
    }
}
