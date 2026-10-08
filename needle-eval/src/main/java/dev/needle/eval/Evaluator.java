package dev.needle.eval;

import dev.needle.api.model.Hit;
import dev.needle.api.model.SearchMode;
import dev.needle.api.model.SearchRequest;
import dev.needle.api.model.SearchResult;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Runs labelled queries through any search function and reports recall, nDCG, MRR and latency.
 * Judgments are per document, so chunk hits are collapsed to their document (first, i.e. best,
 * occurrence wins) before scoring.
 */
public final class Evaluator {

    /** Anything that answers a {@link SearchRequest}; e.g. {@code needle::search}. */
    @FunctionalInterface
    public interface Searcher {
        SearchResult search(SearchRequest request);
    }

    /** Over-fetch factor so several chunks of one document cannot crowd out other documents. */
    private static final int CHUNK_OVERFETCH = 5;

    private final List<Integer> ks;
    private final int warmupRuns;

    /** @param ks cut-offs to report, e.g. {@code [1, 5, 10]} */
    public Evaluator(List<Integer> ks) {
        this(ks, 0);
    }

    /** @param warmupRuns untimed passes over the queries first, so JIT and caches don't skew latency */
    public Evaluator(List<Integer> ks, int warmupRuns) {
        if (ks.isEmpty() || ks.stream().anyMatch(k -> k < 1)) {
            throw new IllegalArgumentException("ks must be non-empty positive integers");
        }
        this.ks = ks.stream().distinct().sorted().toList();
        this.warmupRuns = warmupRuns;
    }

    public EvalReport run(String label, Searcher searcher, List<EvalQuery> queries, SearchMode mode) {
        if (queries.isEmpty()) {
            throw new IllegalArgumentException("no queries to evaluate");
        }
        int maxK = ks.get(ks.size() - 1);
        for (int w = 0; w < warmupRuns; w++) {
            queries.forEach(q -> searcher.search(request(q, maxK, mode)));
        }

        List<EvalReport.QueryResult> results = new ArrayList<>();
        List<Double> latencies = new ArrayList<>();
        for (EvalQuery q : queries) {
            long start = System.nanoTime();
            SearchResult result = searcher.search(request(q, maxK, mode));
            double ms = (System.nanoTime() - start) / 1e6;
            latencies.add(ms);

            List<String> ranked = distinctDocs(result, maxK);
            results.add(new EvalReport.QueryResult(q.id(), q.query(), ranked, score(ranked, q), ms));
        }

        Map<String, Double> means = new LinkedHashMap<>();
        for (String key : results.get(0).metrics().keySet()) {
            means.put(key, results.stream().mapToDouble(r -> r.metrics().get(key)).average().orElse(0));
        }
        Collections.sort(latencies);
        return new EvalReport(label, queries.size(), means, percentile(latencies, 50), percentile(latencies, 95),
                results);
    }

    private SearchRequest request(EvalQuery q, int maxK, SearchMode mode) {
        return SearchRequest.of(q.query()).withTopK(maxK * CHUNK_OVERFETCH).withMode(mode);
    }

    private static List<String> distinctDocs(SearchResult result, int limit) {
        Set<String> docs = new LinkedHashSet<>();
        for (Hit hit : result.hits()) {
            docs.add(hit.chunk().docId());
            if (docs.size() == limit) {
                break;
            }
        }
        return List.copyOf(docs);
    }

    private Map<String, Double> score(List<String> ranked, EvalQuery q) {
        Map<String, Double> m = new LinkedHashMap<>();
        for (int k : ks) {
            m.put("recall@" + k, Metrics.recall(ranked, q, k));
        }
        for (int k : ks) {
            m.put("ndcg@" + k, Metrics.ndcg(ranked, q, k));
        }
        for (int k : ks) {
            m.put("mrr@" + k, Metrics.mrr(ranked, q, k));
        }
        for (int k : ks) {
            m.put("hit@" + k, Metrics.hit(ranked, q, k));
        }
        return m;
    }

    /** Nearest-rank percentile of an ascending list. */
    private static double percentile(List<Double> sorted, int p) {
        int idx = (int) Math.ceil(p / 100.0 * sorted.size()) - 1;
        return sorted.get(Math.max(0, Math.min(sorted.size() - 1, idx)));
    }
}
