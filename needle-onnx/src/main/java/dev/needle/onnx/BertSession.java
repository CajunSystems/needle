package dev.needle.onnx;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;

/**
 * A BERT-family ONNX graph plus its WordPiece vocabulary, fetched through {@link ModelCache} or read from
 * a local directory. Shared by {@link OnnxEmbedder} and {@link OnnxReranker}, which differ only in what
 * they feed the graph and how they read its output.
 *
 * <p>Thread-safe: {@code OrtSession.run} may be called concurrently.
 */
final class BertSession implements AutoCloseable {

    private static final String INPUT_IDS = "input_ids";
    private static final String ATTENTION_MASK = "attention_mask";
    private static final String TOKEN_TYPE_IDS = "token_type_ids";

    private final WordPieceTokenizer tokenizer;
    private final OrtEnvironment environment;
    private final OrtSession session;
    private final Set<String> inputNames;

    private BertSession(WordPieceTokenizer tokenizer, OrtEnvironment environment, OrtSession session) {
        this.tokenizer = tokenizer;
        this.environment = environment;
        this.session = session;
        this.inputNames = session.getInputNames();
    }

    /**
     * @param modelDir a directory holding the files flat or in the repo's layout, or null for the cache
     * @param cache    the cache to use when {@code modelDir} is null, or null for the default cache
     * @param threads  intra-op threads for ONNX Runtime; 0 means {@code $NEEDLE_ONNX_THREADS} if set, else
     *                 ONNX Runtime's default of one per core
     */
    static BertSession load(HubModel model, String onnxPath, String vocabPath, boolean lowercase,
            Path modelDir, ModelCache cache, int threads) {
        // Resolved before any I/O, so a bad NEEDLE_ONNX_THREADS fails without waiting on a download.
        int resolvedThreads = threads > 0 ? threads : threadsFromEnvironment();
        Path onnx;
        Path vocab;
        if (modelDir != null) {
            onnx = resolveLocal(modelDir, onnxPath);
            vocab = resolveLocal(modelDir, vocabPath);
        } else {
            ModelCache c = cache != null ? cache : new ModelCache();
            c.ensure(model);
            onnx = c.resolve(model, onnxPath);
            vocab = c.resolve(model, vocabPath);
        }

        WordPieceTokenizer tokenizer = WordPieceTokenizer.fromVocab(vocab, lowercase);
        OrtEnvironment environment = OrtEnvironment.getEnvironment();
        OrtSession session = openSession(environment, onnx, resolvedThreads);
        Set<String> inputs = session.getInputNames();
        if (!inputs.contains(INPUT_IDS) || !inputs.contains(ATTENTION_MASK)) {
            // The caller never receives an object to close, so the session must be released here.
            closeQuietly(session);
            throw new ModelException("ONNX model " + onnx + " does not look like a BERT encoder; expected inputs "
                    + INPUT_IDS + " and " + ATTENTION_MASK + ", found " + inputs);
        }
        return new BertSession(tokenizer, environment, session);
    }

    /**
     * Every core is ONNX Runtime's default, which is fastest but keeps a laptop's fans running for a whole
     * indexing job; {@code NEEDLE_ONNX_THREADS} caps it without code changes.
     */
    private static int threadsFromEnvironment() {
        String value = System.getenv("NEEDLE_ONNX_THREADS");
        if (value == null || value.isBlank()) {
            return 0;
        }
        try {
            int threads = Integer.parseInt(value.strip());
            if (threads < 1) {
                throw new NumberFormatException();
            }
            return threads;
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException("NEEDLE_ONNX_THREADS must be a positive integer, got '" + value + "'");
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

    WordPieceTokenizer tokenizer() {
        return tokenizer;
    }

    /**
     * Runs the graph and returns its first output, copied into Java arrays.
     *
     * @param tokenTypeIds segment ids, or null for all zeros (single texts). Only sent if the graph
     *                     declares the input, so the zeros are not even allocated otherwise.
     */
    Object run(long[][] inputIds, long[][] attentionMask, long[][] tokenTypeIds) {
        Map<String, OnnxTensor> inputs = new LinkedHashMap<>(4);
        try {
            inputs.put(INPUT_IDS, OnnxTensor.createTensor(environment, inputIds));
            inputs.put(ATTENTION_MASK, OnnxTensor.createTensor(environment, attentionMask));
            if (inputNames.contains(TOKEN_TYPE_IDS)) {
                long[][] types = tokenTypeIds != null ? tokenTypeIds
                        : new long[inputIds.length][inputIds.length == 0 ? 0 : inputIds[0].length];
                inputs.put(TOKEN_TYPE_IDS, OnnxTensor.createTensor(environment, types));
            }
            try (OrtSession.Result result = session.run(inputs)) {
                return result.get(0).getValue();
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
        // OrtEnvironment is a shared singleton; other sessions may still need it, so it is not closed.
    }
}
