package dev.needle.eval;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class MetricsTest {

    private static EvalQuery binary(String... relevant) {
        Map<String, Integer> rel = new java.util.LinkedHashMap<>();
        for (String d : relevant) {
            rel.put(d, 1);
        }
        return new EvalQuery("q", "text", rel);
    }

    @Test
    void recallAndHit() {
        EvalQuery q = binary("a", "b", "c", "d");
        List<String> ranked = List.of("a", "x", "b", "y");
        assertEquals(0.25, Metrics.recall(ranked, q, 1), 1e-12);
        assertEquals(0.5, Metrics.recall(ranked, q, 4), 1e-12);
        assertEquals(0.0, Metrics.hit(List.of("x", "y"), q, 2), 1e-12);
        assertEquals(1.0, Metrics.hit(ranked, q, 1), 1e-12);
    }

    @Test
    void mrrUsesTheFirstRelevantWithinK() {
        EvalQuery q = binary("b");
        List<String> ranked = List.of("x", "y", "b");
        assertEquals(1.0 / 3, Metrics.mrr(ranked, q, 3), 1e-12);
        assertEquals(0.0, Metrics.mrr(ranked, q, 2), 1e-12);
    }

    @Test
    void ndcgBinary() {
        EvalQuery q = binary("a", "b");
        // dcg = 1/log2(2) + 1/log2(4) = 1.5; ideal = 1 + 1/log2(3)
        double expected = 1.5 / (1 + 1 / (Math.log(3) / Math.log(2)));
        assertEquals(expected, Metrics.ndcg(List.of("a", "x", "b"), q, 3), 1e-12);
        assertEquals(1.0, Metrics.ndcg(List.of("a", "b"), q, 3), 1e-12);
    }

    @Test
    void ndcgGradedRewardsPuttingTheBestFirst() {
        EvalQuery q = new EvalQuery("q", "t", Map.of("a", 2, "b", 1));
        double log23 = Math.log(3) / Math.log(2);
        double dcg = 1 + 3 / log23; // b first (gain 1), then a (gain 3)
        double idcg = 3 + 1 / log23;
        assertEquals(dcg / idcg, Metrics.ndcg(List.of("b", "a"), q, 2), 1e-12);
        assertEquals(1.0, Metrics.ndcg(List.of("a", "b"), q, 2), 1e-12);
    }

    @Test
    void answerCoverageIgnoresCaseWhitespaceAndMarkdownMarkers() {
        List<String> texts = List.of("Run `uv sync --locked`\nin CI.", "Set **UV_FROZEN** to skip it.");
        List<String> answers = List.of("uv sync --locked in ci", "uv_frozen", "uv lock --check");

        assertEquals(1.0 / 3, Metrics.answerCoverage(texts, answers, 1), 1e-9);
        assertEquals(2.0 / 3, Metrics.answerCoverage(texts, answers, 2), 1e-9);
        assertEquals(2.0 / 3, Metrics.answerCoverage(texts, answers, 10), 1e-9, "k beyond the results");
    }

    @Test
    void aPhraseMustBeInOneResultNotSplitAcrossTwo() {
        List<String> texts = List.of("first doc ends with run uv sync", "--locked in CI starts the second");
        assertEquals(0.0, Metrics.answerCoverage(texts, List.of("uv sync --locked"), 2), 1e-9);
    }

    @Test
    void markdownLinksAndEscapesDoNotBreakAPhrase() {
        List<String> texts = List.of("Create it with the [`uv python pin`](../cli.md#pin) command. Use \\# for comments.");
        assertEquals(1.0, Metrics.answerCoverage(texts,
                List.of("create it with the uv python pin command", "use # for comments"), 1), 1e-9);
    }

    @Test
    void noAnswersIsAnError() {
        org.junit.jupiter.api.Assertions.assertThrows(IllegalArgumentException.class,
                () -> Metrics.answerCoverage(List.of("text"), List.of(), 1));
    }
}
