package dev.needle.eval;

import java.util.List;

/** Standard ranking metrics over a ranked list of distinct document ids. */
public final class Metrics {

    private Metrics() {}

    /** Share of the relevant documents found in the top k. */
    public static double recall(List<String> ranked, EvalQuery q, int k) {
        long relevant = q.relevance().values().stream().filter(g -> g > 0).count();
        return (double) hits(ranked, q, k) / relevant;
    }

    /**
     * Share of the answer phrases that appear within a single one of the top k results (a phrase split
     * across two results does not count). Matching uses {@link #normalize}.
     *
     * @param texts   the text each result returns, in rank order
     * @param answers at least one phrase, each non-empty after normalising
     */
    public static double answerCoverage(List<String> texts, List<String> answers, int k) {
        return answerCoverage(firstRanks(texts, answers), k);
    }

    /**
     * For each answer, the 0-based rank of the first result whose text contains it, or
     * {@link Integer#MAX_VALUE} if none does; computing this once serves every cut-off.
     */
    static int[] firstRanks(List<String> texts, List<String> answers) {
        if (answers.isEmpty()) {
            throw new IllegalArgumentException("no answers to look for");
        }
        List<String> normalized = texts.stream().map(Metrics::normalize).toList();
        return answers.stream().map(Metrics::normalize).mapToInt(a -> {
            for (int i = 0; i < normalized.size(); i++) {
                if (normalized.get(i).contains(a)) {
                    return i;
                }
            }
            return Integer.MAX_VALUE;
        }).toArray();
    }

    static double answerCoverage(int[] firstRanks, int k) {
        return (double) java.util.Arrays.stream(firstRanks).filter(r -> r < k).count() / firstRanks.length;
    }

    /**
     * How answer phrases and result text are compared: Markdown links reduced to their text, backslash
     * escapes and emphasis/code markers ({@code *}, {@code _}, {@code `}) dropped, case and runs of
     * whitespace ignored. Dropping {@code _} also joins identifiers ({@code uv_build} becomes
     * {@code uvbuild}) on both sides, which is harmless for matching.
     */
    public static String normalize(String text) {
        String s = text.replaceAll("!?\\[([^\\]]*)]\\([^)]*\\)", "$1")   // [text](url) and ![alt](src) -> text
                .replaceAll("\\\\(\\p{Punct})", "$1");                 // \# \* ... -> # * ...
        return s.toLowerCase(java.util.Locale.ROOT).replaceAll("[*_`]", "").replaceAll("\\s+", " ").strip();
    }

    /** 1 if any relevant document appears in the top k, else 0. */
    public static double hit(List<String> ranked, EvalQuery q, int k) {
        return hits(ranked, q, k) > 0 ? 1.0 : 0.0;
    }

    /** Reciprocal rank of the first relevant document within the top k (0 if none). */
    public static double mrr(List<String> ranked, EvalQuery q, int k) {
        for (int i = 0; i < Math.min(k, ranked.size()); i++) {
            if (q.relevance().getOrDefault(ranked.get(i), 0) > 0) {
                return 1.0 / (i + 1);
            }
        }
        return 0.0;
    }

    /** Normalised discounted cumulative gain with gain {@code 2^grade - 1}. */
    public static double ndcg(List<String> ranked, EvalQuery q, int k) {
        double dcg = 0;
        for (int i = 0; i < Math.min(k, ranked.size()); i++) {
            dcg += gain(q.relevance().getOrDefault(ranked.get(i), 0), i);
        }
        List<Integer> ideal = q.relevance().values().stream().sorted((a, b) -> b - a).limit(k).toList();
        double idcg = 0;
        for (int i = 0; i < ideal.size(); i++) {
            idcg += gain(ideal.get(i), i);
        }
        return idcg == 0 ? 0 : dcg / idcg;
    }

    private static double gain(int grade, int zeroBasedRank) {
        return (Math.pow(2, grade) - 1) / (Math.log(zeroBasedRank + 2) / Math.log(2));
    }

    private static long hits(List<String> ranked, EvalQuery q, int k) {
        return ranked.stream().limit(k).filter(d -> q.relevance().getOrDefault(d, 0) > 0).count();
    }
}
