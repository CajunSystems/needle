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
 */
public record Hit(Chunk chunk, double score, Map<String, Integer> stageRanks) {

    public Hit {
        stageRanks = stageRanks == null ? Map.of() : Map.copyOf(stageRanks);
    }

    public Hit withScore(double newScore) {
        return new Hit(chunk, newScore, stageRanks);
    }
}
