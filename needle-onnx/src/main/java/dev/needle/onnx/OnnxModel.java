package dev.needle.onnx;

import java.util.List;
import java.util.Map;

/**
 * A sentence-embedding model in ONNX form, pinned to one Hugging Face commit.
 *
 * <p>Pinning the revision (rather than a branch) and the SHA-256 of every file means a given Needle
 * version always embeds with the same weights. That matters more here than elsewhere: an index is only
 * searchable by the model that wrote it, so weights silently changing under a branch would corrupt
 * results for every existing index.
 *
 * @param queryPrefix prepended to queries only. Asymmetric models are trained this way and lose
 *                    noticeable recall without it; it must not be applied to documents.
 * @param sha256      file path within the repo to its expected digest
 */
public record OnnxModel(
        String id,
        String repo,
        String revision,
        String onnxPath,
        String vocabPath,
        int dimensions,
        Pooling pooling,
        String queryPrefix,
        boolean lowercase,
        int maxTokens,
        Map<String, String> sha256) implements HubModel {

    /**
     * Default: 384 dimensions, 33M parameters, CLS pooling, strong on MTEB retrieval for its size, and
     * small enough that a first-time download is tolerable. 384 also sits well inside Lucene's 1024
     * dimension ceiling.
     */
    public static final OnnxModel BGE_SMALL_EN_V15 = new OnnxModel(
            "bge-small-en-v1.5",
            "BAAI/bge-small-en-v1.5",
            "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
            "onnx/model.onnx",
            "vocab.txt",
            384,
            Pooling.CLS,
            "Represent this sentence for searching relevant passages: ",
            true,
            512,
            Map.of(
                    "onnx/model.onnx", "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
                    "vocab.txt", "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"));

    /** Short id of the model used when none is named. */
    public static final String DEFAULT_ID = "bge-small-en-v1.5";

    private static final List<OnnxModel> KNOWN = List.of(BGE_SMALL_EN_V15);

    public OnnxModel {
        if (dimensions < 1) {
            throw new IllegalArgumentException("dimensions must be positive: " + dimensions);
        }
        if (maxTokens < 2) {
            throw new IllegalArgumentException("maxTokens must leave room for [CLS] and [SEP]: " + maxTokens);
        }
        sha256 = Map.copyOf(sha256);
    }

    /** Looks up a shipped model by its short id, e.g. {@code bge-small-en-v1.5}. */
    public static OnnxModel byId(String id) {
        return KNOWN.stream()
                .filter(m -> m.id.equals(id))
                .findFirst()
                .orElseThrow(() -> new IllegalArgumentException(
                        "Unknown ONNX model '" + id + "'; known models: " + ids()));
    }

    public static List<String> ids() {
        return KNOWN.stream().map(OnnxModel::id).toList();
    }

    /** The repo-relative files needed to embed: the graph and its vocabulary. */
    @Override
    public List<String> files() {
        return List.of(onnxPath, vocabPath);
    }
}
