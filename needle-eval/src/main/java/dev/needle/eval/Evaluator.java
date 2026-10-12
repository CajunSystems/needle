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
 * Runs labelled queries through any search function and reports recall, nDCG, MRR and latency, plus
 * {@code answer@k} (the share of a query's answer phrases found in the returned text) for queries that list
 * answers; see {@link Metrics#answerCoverage}.
 * Judgments are per document, so chunk hits are collapsed to their document (first, i.e. best,
 * occurrence wins) before scoring. Each query is one document-level top-k search ({@code k} = the
 * largest cut-off), so the measured latency includes any deeper retrieval the searcher needed to find
 * enough distinct documents, and a reranker runs exactly once per measured query.
 */
public final class Evaluator {

    /** Anything that answers a {@link SearchRequest}; e.g. {@code needle::search}. */
    @FunctionalInterface
    public interface Searcher {
        SearchResult search(SearchRequest request);
    }

    private final List<Integer> ks;
    private final int warmupRuns;

    /** @param ks cut-offs to report, e.g. {@code [1, 5, 10]} */
    public Evaluator(List<Integer> ks) {
        this(ks, 0);
    }

    /**
     * @param warmupRuns untimed passes over the queries before measuring, so JIT, class loading and page
     *                   cache don't inflate the first configuration measured. Applied per {@link #run}.
     */
    public Evaluator(List<Integer> ks, int warmupRuns) {
        if (warmupRuns < 0) {
            throw new IllegalArgumentException("warmupRuns must be >= 0");
        }
        if (ks.isEmpty() || ks.stream().anyMatch(k -> k < 1)) {
            throw new IllegalArgumentException("ks must be non-empty positive integers");
        }
        this.ks = ks.stream().distinct().sorted().toList();
        this.warmupRuns = warmupRuns;
    }

    /** Runs with whatever reranker the searcher is configured with (if any). */
    public EvalReport run(String label, Searcher searcher, List<EvalQuery> queries, SearchMode mode) {
        return run(label, searcher, queries, mode, true);
    }

    /**
     * @param rerank whether requests ask the searcher to apply its reranker; running the same searcher
     *               with {@code false} and {@code true} compares the reranker against the baseline on one
     *               index snapshot
     */
    public EvalReport run(String label, Searcher searcher, List<EvalQuery> queries, SearchMode mode,
                          boolean rerank) {
        if (queries.isEmpty()) {
            throw new IllegalArgumentException("no queries to evaluate");
        }
        int maxK = ks.get(ks.size() - 1);
        for (int w = 0; w < warmupRuns; w++) {
            queries.forEach(q -> searcher.search(request(q, maxK, mode, rerank)));
        }

        List<EvalReport.QueryResult> results = new ArrayList<>();
        List<Double> latencies = new ArrayList<>();
        for (EvalQuery q : queries) {
            // One document-level top-k search per query: the searcher retrieves deeper internally if chunks
            // of a few documents crowd the page, and runs its reranker once. What is timed is what is scored.
            long start = System.nanoTime();
            SearchResult result = searcher.search(request(q, maxK, mode, rerank));
            double ms = (System.nanoTime() - start) / 1e6;
            latencies.add(ms);

            List<Hit> best = bestPerDocument(result, maxK);
            List<String> ranked = best.stream().map(h -> h.chunk().docId()).toList();
            List<String> texts = best.stream().map(Hit::text).toList();   // with context, if requested
            results.add(new EvalReport.QueryResult(q.id(), q.query(), ranked, score(ranked, texts, q), ms));
        }

        // answer@k exists only for queries with answers, so each metric is averaged over the queries that have it.
        // Fixed key order (recall, ndcg, mrr, hit, answer), whichever query happens to come first.
        Map<String, Double> means = new LinkedHashMap<>();
        boolean anyAnswers = queries.stream().anyMatch(q -> !q.answers().isEmpty());
        for (String family : anyAnswers ? List.of("recall", "ndcg", "mrr", "hit", "chars", "answer")
                : List.of("recall", "ndcg", "mrr", "hit", "chars")) {
            ks.forEach(k -> means.put(family + "@" + k, 0.0));
        }
        means.replaceAll((key, zero) -> results.stream().filter(r -> r.metrics().containsKey(key))
                .mapToDouble(r -> r.metrics().get(key)).average().orElse(0));
        Collections.sort(latencies);
        return new EvalReport(label, queries.size(), means, percentile(latencies, 50), percentile(latencies, 95),
                results);
    }

    private SearchRequest request(EvalQuery q, int topK, SearchMode mode, boolean rerank) {
        return SearchRequest.of(q.query()).withTopK(topK).withMode(mode).withRerank(rerank)
                .withGroupByDocument(true);
    }

    /**
     * The first (best) hit of each document, up to {@code limit} documents. Requests ask for grouping, but
     * a {@link Searcher} can be any function, so the collapse is done here regardless.
     */
    private static List<Hit> bestPerDocument(SearchResult result, int limit) {
        Set<String> docs = new LinkedHashSet<>();
        List<Hit> best = new ArrayList<>();
        for (Hit hit : result.hits()) {
            if (docs.add(hit.chunk().docId())) {
                best.add(hit);
                if (best.size() == limit) {
                    break;
                }
            }
        }
        return best;
    }

    private Map<String, Double> score(List<String> ranked, List<String> texts, EvalQuery q) {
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
        for (int k : ks) {
            // How much text the top k return: more context finds more answers, so read answer@k against it.
            m.put("chars@" + k, (double) texts.subList(0, Math.min(k, texts.size())).stream().mapToInt(String::length).sum());
        }
        if (!q.answers().isEmpty()) {
            int[] firstRanks = Metrics.firstRanks(texts, q.answers());   // normalised once, for every k
            for (int k : ks) {
                m.put("answer@" + k, Metrics.answerCoverage(firstRanks, k));
            }
        }
        return m;
    }

    /** Nearest-rank percentile of an ascending list. */
    private static double percentile(List<Double> sorted, int p) {
        int idx = (int) Math.ceil(p / 100.0 * sorted.size()) - 1;
        return sorted.get(Math.max(0, Math.min(sorted.size() - 1, idx)));
    }
}
