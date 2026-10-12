package dev.needle.api.model;

import java.util.Map;

/**
 * A scored search result.
 *
 * @param chunk      the matching passage
 * @param score      the score of the stage that produced this hit (BM25, cosine, RRF, ...);
 *                   only comparable within one result list
 * @param stageRanks 1-based rank of this chunk in each retriever that returned it,
 *                   e.g. {@code {lexical=2, semantic=7}} - useful for explaining relevance
 * @param context    the chunk with the text around it, when the request asked for {@link HitContext};
 *                   null otherwise
 */
public record Hit(Chunk chunk, double score, Map<String, Integer> stageRanks, String context) {

    public Hit {
        stageRanks = stageRanks == null ? Map.of() : Map.copyOf(stageRanks);
    }

    public Hit(Chunk chunk, double score, Map<String, Integer> stageRanks) {
        this(chunk, score, stageRanks, null);
    }

    public Hit withScore(double newScore) {
        return new Hit(chunk, newScore, stageRanks, context);
    }

    public Hit withContext(String text) {
        return new Hit(chunk, score, stageRanks, text);
    }

    /** The text to read for this hit: its context if one was requested, else the chunk's own text. */
    public String text() {
        return context != null ? context : chunk.text();
    }
}
