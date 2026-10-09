package dev.needle.onnx;

import java.util.List;
import java.util.Map;

/**
 * A cross-encoder in ONNX form, pinned to one Hugging Face commit. Unlike an embedding model it never
 * writes anything into the index, so changing it needs no re-indexing; the pin is there so a given Needle
 * version always ranks the same way.
 *
 * @param sha256 file path within the repo to its expected digest
 */
public record OnnxRerankerModel(
        String id,
        String repo,
        String revision,
        String onnxPath,
        String vocabPath,
        boolean lowercase,
        int maxTokens,
        Map<String, String> sha256) implements HubModel {

    /**
     * Default: 22M parameters (6 layers, 384 wide), trained on MS MARCO passage ranking, ~91 MB. The
     * standard small cross-encoder; it shares bge-small's WordPiece vocabulary, so the pure-Java tokenizer
     * covers it. Multilingual rerankers (bge-reranker, Jina v2) use SentencePiece and would need another
     * tokenizer.
     */
    public static final OnnxRerankerModel MS_MARCO_MINILM_L6_V2 = new OnnxRerankerModel(
            "ms-marco-MiniLM-L6-v2",
            "cross-encoder/ms-marco-MiniLM-L6-v2",
            "233902d25c440f23af6f7d6e94d2946bac0bee0a",
            "onnx/model.onnx",
            "vocab.txt",
            true,
            512,
            Map.of(
                    "onnx/model.onnx", "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
                    "vocab.txt", "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"));

    /** Short id of the model used when none is named. */
    public static final String DEFAULT_ID = "ms-marco-MiniLM-L6-v2";

    private static final List<OnnxRerankerModel> KNOWN = List.of(MS_MARCO_MINILM_L6_V2);

    public OnnxRerankerModel {
        if (maxTokens < 3) {
            throw new IllegalArgumentException("maxTokens must leave room for [CLS] and two [SEP]: " + maxTokens);
        }
        sha256 = Map.copyOf(sha256);
    }

    /** Looks up a shipped reranker by its short id, e.g. {@code ms-marco-MiniLM-L6-v2}. */
    public static OnnxRerankerModel byId(String id) {
        return KNOWN.stream()
                .filter(m -> m.id.equals(id))
                .findFirst()
                .orElseThrow(() -> new IllegalArgumentException(
                        "Unknown ONNX reranker '" + id + "'; known rerankers: " + ids()));
    }

    public static List<String> ids() {
        return KNOWN.stream().map(OnnxRerankerModel::id).toList();
    }

    /** The repo-relative files needed to score: the graph and its vocabulary. */
    @Override
    public List<String> files() {
        return List.of(onnxPath, vocabPath);
    }
}
