package dev.needle.eval;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.needle.api.model.Chunk;
import dev.needle.api.model.Hit;
import dev.needle.api.model.SearchMode;
import dev.needle.api.model.SearchRequest;
import dev.needle.api.model.SearchResult;
import dev.needle.api.model.Trace;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class EvaluatorTest {

    private static SearchResult result(String... docIds) {
        List<Hit> hits = new ArrayList<>();
        for (int i = 0; i < docIds.length; i++) {
            hits.add(new Hit(new Chunk(docIds[i] + "#" + i, docIds[i], i, "t", Map.of()), 1.0, Map.of()));
        }
        return new SearchResult(hits, new Trace(List.of()));
    }

    @Test
    void collapsesChunksToDocumentsAndAveragesMetrics() {
        List<EvalQuery> queries = List.of(
                new EvalQuery("q1", "first", Map.of("a", 1)),
                new EvalQuery("q2", "second", Map.of("b", 1)));
        // q1: doc a appears twice (chunks) then x; q2: b is ranked 2nd after one x-chunk
        Evaluator.Searcher searcher = req -> req.query().equals("first")
                ? result("a", "a", "x")
                : result("x", "b");

        EvalReport report = new Evaluator(List.of(1, 2)).run("t", searcher, queries, SearchMode.HYBRID);

        assertEquals(2, report.queryCount());
        assertEquals(List.of("a", "x"), report.queries().get(0).ranked());
        assertEquals((1.0 + 0.0) / 2, report.metrics().get("recall@1"), 1e-12);
        assertEquals(1.0, report.metrics().get("recall@2"), 1e-12);
        assertEquals((1.0 + 0.5) / 2, report.metrics().get("mrr@2"), 1e-12);
        assertTrue(report.misses().isEmpty());
        assertTrue(report.latencyP95Ms() >= report.latencyP50Ms());
        assertTrue(report.toJson().contains("\"recall@1\""));
    }

    @Test
    void passesModeAndOverfetchesChunks() {
        List<SearchRequest> seen = new ArrayList<>();
        new Evaluator(List.of(3)).run("t", req -> {
            seen.add(req);
            return result("a");
        }, List.of(new EvalQuery("q", "x", Map.of("a", 1))), SearchMode.LEXICAL);
        assertEquals(SearchMode.LEXICAL, seen.get(0).mode());
        assertEquals(15, seen.get(0).topK());
    }

    @Test
    void reportsMissesAndWarmupIsNotMeasured() {
        int[] calls = {0};
        EvalReport report = new Evaluator(List.of(1), 2).run("t", req -> {
            calls[0]++;
            return result("nope");
        }, List.of(new EvalQuery("q", "x", Map.of("a", 1))), SearchMode.HYBRID);
        assertEquals(3, calls[0]);
        assertEquals(1, report.misses().size());
    }

    @Test
    void loadsBinaryAndGradedJsonl(@TempDir Path dir) throws Exception {
        Path f = Files.writeString(dir.resolve("q.jsonl"), """
                {"id": "a", "query": "one", "relevant": ["d1", "d2"]}

                {"query": "two", "relevant": {"d3": 2, "d4": 1}}
                """);
        List<EvalQuery> qs = EvalQuery.loadJsonl(f);
        assertEquals(2, qs.size());
        assertEquals(Map.of("d1", 1, "d2", 1), qs.get(0).relevance());
        assertEquals("3", qs.get(1).id()); // defaults to the (1-based) line number
        assertEquals(2, qs.get(1).relevance().get("d3"));
    }

    @Test
    void badInputNamesTheFileAndLine(@TempDir Path dir) throws Exception {
        Path f = Files.writeString(dir.resolve("q.jsonl"), "{\"query\": \"x\", \"relevant\": []}\n");
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class, () -> EvalQuery.loadJsonl(f));
        assertTrue(e.getMessage().contains("q.jsonl:1") && e.getMessage().contains("no relevant"), e.getMessage());

        Path g = Files.writeString(dir.resolve("g.jsonl"), "{\"relevant\": [\"a\"]}\n");
        assertTrue(assertThrows(IllegalArgumentException.class, () -> EvalQuery.loadJsonl(g))
                .getMessage().contains("missing \"query\""));
    }
}
