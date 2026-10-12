package dev.needle.eval;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import java.util.List;
import java.util.Map;

/**
 * Result of evaluating one search configuration.
 *
 * @param metrics mean metric values keyed like {@code recall@5}, {@code ndcg@10}, {@code mrr@10}
 */
public record EvalReport(String label, int queryCount, Map<String, Double> metrics,
                         double latencyP50Ms, double latencyP95Ms, List<QueryResult> queries) {

    private static final ObjectMapper JSON = new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT);

    /**
     * @param ranked  distinct document ids, best first, truncated to the largest k
     * @param metrics this query's metric values: the report's keys, except {@code answer@k} for a query without answers
     */
    public record QueryResult(String id, String query, List<String> ranked, Map<String, Double> metrics,
                              double latencyMs) {}

    /** Queries with no relevant document anywhere in the evaluated depth: the first place to look. */
    public List<QueryResult> misses() {
        String key = maxHitKey();
        return queries.stream().filter(q -> q.metrics().getOrDefault(key, 0.0) == 0.0).toList();
    }

    private String maxHitKey() {
        return metrics.keySet().stream().filter(k -> k.startsWith("hit@"))
                .max(java.util.Comparator.comparingInt(k -> Integer.parseInt(k.substring(4)))).orElse("hit@0");
    }

    /** Pretty-printed JSON array of the given reports. */
    public static String toJson(List<EvalReport> reports) {
        try {
            return JSON.writeValueAsString(reports);
        } catch (com.fasterxml.jackson.core.JsonProcessingException e) {
            throw new IllegalStateException(e);
        }
    }
}
