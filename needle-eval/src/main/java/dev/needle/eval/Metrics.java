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
     * Share of the answer phrases that appear in the text of the top k results. Matching ignores case,
     * runs of whitespace and Markdown emphasis/code markers ({@code *}, {@code _}, {@code `}).
     *
     * @param texts the text each result returns, in rank order
     */
    public static double answerCoverage(List<String> texts, List<String> answers, int k) {
        String haystack = normalize(String.join("\n", texts.subList(0, Math.min(k, texts.size()))));
        long found = answers.stream().filter(a -> haystack.contains(normalize(a))).count();
        return (double) found / answers.size();
    }

    static String normalize(String text) {
        return text.toLowerCase(java.util.Locale.ROOT).replaceAll("[*_`]", "").replaceAll("\\s+", " ").strip();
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
