package dev.needle.onnx;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import dev.needle.api.model.Chunk;
import dev.needle.api.model.Hit;
import java.nio.file.Files;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;

/**
 * End-to-end inference against the real cross-encoder. Skipped unless it is already cached (see
 * {@link OnnxEmbedderTest} for why); run once with {@code --reranker onnx}, or set
 * {@code NEEDLE_ONNX_TEST=download}.
 */
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
class OnnxRerankerTest {

    private static final OnnxRerankerModel MODEL = OnnxRerankerModel.MS_MARCO_MINILM_L6_V2;

    private static final String QUERY = "how do I rotate API keys";
    private static final List<String> PASSAGES = List.of(
            "To rotate an API key, create a new key in the admin console, deploy it, then revoke the old key.",
            "Simmer the tomato sauce for twenty minutes, stirring occasionally.",
            "API keys authenticate requests to the service.");

    /**
     * Logits from onnxruntime (Python) on the same pinned graph, fed ids from the reference tokenizer. A
     * match proves tokenization, segment ids and padding all agree, not just the ranking.
     */
    private static final float[] REFERENCE_LOGITS = {8.701804f, -11.228102f, -0.596513f};

    private OnnxReranker reranker;

    @BeforeAll
    void load() {
        ModelCache cache = new ModelCache();
        boolean cached = MODEL.files().stream()
                .allMatch(file -> Files.isRegularFile(cache.resolve(MODEL, file)));
        assumeTrue(cached || "download".equals(System.getenv("NEEDLE_ONNX_TEST")),
                () -> "reranker not cached under " + cache.directoryFor(MODEL)
                        + "; run once with --reranker onnx, or set NEEDLE_ONNX_TEST=download");
        reranker = OnnxReranker.builder().model(MODEL).build();
    }

    @AfterAll
    void release() {
        if (reranker != null) {
            reranker.close();
        }
    }

    private static Hit hit(String id, String text, int fusedRank) {
        return new Hit(new Chunk(id, id, 0, text, Map.of()), 1.0 / fusedRank, Map.of("fusion", fusedRank));
    }

    @Test
    void matchesTheReferenceLogits() {
        assertArrayEquals(REFERENCE_LOGITS, reranker.score(QUERY, PASSAGES), 1e-3f);
    }

    @Test
    void batchBoundariesDoNotChangeScores() {
        // Padding a pair next to a longer one must not move its score: the mask has to hide the padding.
        try (OnnxReranker oneAtATime = OnnxReranker.builder().model(MODEL).batchSize(1).build()) {
            assertArrayEquals(reranker.score(QUERY, PASSAGES), oneAtATime.score(QUERY, PASSAGES), 1e-4f);
        }
    }

    @Test
    void reordersByRelevanceAndRecordsTheRerankRank() {
        List<Hit> fused = List.of(
                hit("cooking", PASSAGES.get(1), 1),
                hit("auth", PASSAGES.get(2), 2),
                hit("rotation", PASSAGES.get(0), 3));

        List<Hit> ranked = reranker.rerank(QUERY, fused, 2);

        assertEquals(List.of("rotation", "auth"), ranked.stream().map(h -> h.chunk().docId()).toList());
        assertEquals(Map.of("fusion", 3, "rerank", 1), ranked.get(0).stageRanks());
        assertEquals(REFERENCE_LOGITS[0], ranked.get(0).score(), 1e-3);
    }

    @Test
    void handlesNoCandidates() {
        assertEquals(List.of(), reranker.rerank(QUERY, List.of(), 10));
    }

    @Test
    void truncatesLongPassagesInsteadOfFailing() {
        String longPassage = "API key rotation. ".repeat(400); // well past 512 tokens
        float[] scores = reranker.score(QUERY, List.of(longPassage));
        assertTrue(Float.isFinite(scores[0]));
    }
}
