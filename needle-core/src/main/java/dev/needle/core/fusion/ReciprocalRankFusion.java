package dev.needle.core.fusion;

import dev.needle.api.model.Hit;
import dev.needle.api.spi.Fuser;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Reciprocal Rank Fusion: {@code score(d) = sum_i weight_i / (k + rank_i(d))}.
 * Rank-based, so it needs no score normalisation between BM25 and cosine similarity.
 */
public final class ReciprocalRankFusion implements Fuser {

    public static final int DEFAULT_K = 60;

    /** The list of pages that the best candidates link to (see {@code SearchRequest.followLinks}). */
    public static final String LINKS = "links";

    /**
     * Default weights: the {@code links} list at 0.25, every retriever at 1. Linked pages should join the
     * results, not displace what matched the query; on the uv docs sets, weight 1 lowered recall@1 and
     * 0.25 raised nDCG@10 for HYBRID on both (chosen on those sets, so treat the size of the gain as
     * optimistic).
     */
    public static final Map<String, Double> DEFAULT_WEIGHTS = Map.of(LINKS, 0.25);

    private final int k;
    private final Map<String, Double> weights;

    public ReciprocalRankFusion() {
        this(DEFAULT_K, DEFAULT_WEIGHTS);
    }

    /**
     * @param weights per-list weights, laid over {@link #DEFAULT_WEIGHTS} (so {@code links} stays at 0.25
     *                unless given here); lists named in neither default to 1.0
     */
    public ReciprocalRankFusion(int k, Map<String, Double> weights) {
        if (k < 1) {
            throw new IllegalArgumentException("k must be >= 1");
        }
        this.k = k;
        Map<String, Double> merged = new HashMap<>(DEFAULT_WEIGHTS);
        merged.putAll(weights);
        this.weights = Map.copyOf(merged);
    }

    @Override
    public List<Hit> fuse(Map<String, List<Hit>> rankedLists, int limit) {
        Map<String, Hit> byChunk = new LinkedHashMap<>();
        Map<String, Double> scores = new HashMap<>();
        Map<String, Map<String, Integer>> ranks = new HashMap<>();

        rankedLists.forEach((name, hits) -> {
            double weight = weights.getOrDefault(name, 1.0);
            int rank = 1;
            for (Hit hit : hits) {
                String id = hit.chunk().id();
                byChunk.putIfAbsent(id, hit);
                scores.merge(id, weight / (k + rank), Double::sum);
                ranks.computeIfAbsent(id, x -> new LinkedHashMap<>()).put(name, rank);
                rank++;
            }
        });

        List<Hit> fused = new ArrayList<>(byChunk.size());
        byChunk.forEach((id, hit) -> fused.add(new Hit(hit.chunk(), scores.get(id), ranks.get(id))));
        // Ties (identical RRF scores) are broken by chunk id so results are deterministic.
        fused.sort(Comparator.comparingDouble(Hit::score).reversed()
                .thenComparing(h -> h.chunk().id()));
        return fused.size() <= limit ? fused : List.copyOf(fused.subList(0, limit));
    }
}
