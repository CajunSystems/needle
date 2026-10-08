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
        assertTrue(EvalReport.toJson(List.of(report)).startsWith("[") && EvalReport.toJson(List.of(report)).contains("\"recall@1\""));
    }

    @Test
    void timesAnOrdinaryTopKQueryWithTheRequestedMode() {
        List<SearchRequest> seen = new ArrayList<>();
        new Evaluator(List.of(1, 3)).run("t", req -> {
            seen.add(req);
            return result("a", "b", "c");
        }, List.of(new EvalQuery("q", "x", Map.of("a", 1))), SearchMode.LEXICAL);
        assertEquals(1, seen.size(), "enough distinct documents: no deeper (untimed) retrieval needed");
        assertEquals(SearchMode.LEXICAL, seen.get(0).mode());
        assertEquals(3, seen.get(0).topK(), "latency must be measured on top-k = max k, not an inflated pool");
    }

    @Test
    void looksDeeperWhenFewDocumentsFillThePage() {
        // Document "a" owns the first 30 chunks; b, c, d follow. A fixed small page would see only "a".
        List<String> chunkDocs = new ArrayList<>();
        for (int i = 0; i < 30; i++) {
            chunkDocs.add("a");
        }
        chunkDocs.addAll(List.of("b", "c", "d"));
        List<Integer> requestedSizes = new ArrayList<>();

        EvalReport report = new Evaluator(List.of(3)).run("t", req -> {
            requestedSizes.add(req.topK());
            return result(chunkDocs.subList(0, Math.min(req.topK(), chunkDocs.size())).toArray(new String[0]));
        }, List.of(new EvalQuery("q", "x", Map.of("d", 1))), SearchMode.HYBRID);

        assertEquals(List.of("a", "b", "c"), report.queries().get(0).ranked());
        assertEquals(3, requestedSizes.get(0));
        assertTrue(requestedSizes.size() > 1 && requestedSizes.get(1) > 3, requestedSizes.toString());
        assertEquals(0.0, report.metrics().get("recall@3"), 1e-12); // d is rank 4 of 4 distinct docs
    }

    @Test
    void stopsDeepeningWhenTheIndexIsExhausted() {
        int[] calls = {0};
        EvalReport report = new Evaluator(List.of(5)).run("t", req -> {
            calls[0]++;
            return result("a", "a", "b"); // only two distinct documents exist
        }, List.of(new EvalQuery("q", "x", Map.of("a", 1))), SearchMode.HYBRID);
        assertEquals(List.of("a", "b"), report.queries().get(0).ranked());
        assertEquals(1, calls[0], "fewer hits than requested means nothing more to fetch");
    }

    @Test
    void rejectsNegativeWarmup() {
        assertThrows(IllegalArgumentException.class, () -> new Evaluator(List.of(1), -1));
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
                .getMessage().contains("\"query\" must be a non-empty string"));
    }

    @Test
    void strictParsingRejectsSilentlyWrongInput(@TempDir Path dir) throws Exception {
        String[] bad = {
                "{\"query\": \"x\", \"relevant\": {\"a.md\": \"high\"}}",   // non-numeric grade
                "{\"query\": \"x\", \"relevant\": {\"a.md\": 1.9}}",          // fractional grade
                "{\"query\": \"x\", \"relevant\": [5]}",                        // non-string id
                "{\"query\": \"x\", \"relevant\": [{\"id\": \"a\"}]}",      // object entry
                "{\"query\": 5, \"relevant\": [\"a\"]}",                        // non-string query
                "{\"query\": \"  \", \"relevant\": [\"a\"]}",                 // blank query
                "[\"not an object\"]"};
        for (String line : bad) {
            Path f = Files.writeString(dir.resolve("q.jsonl"), line + "\n");
            IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                    () -> EvalQuery.loadJsonl(f), line);
            assertTrue(e.getMessage().contains("q.jsonl:1"), e.getMessage());
        }
    }

    @Test
    void duplicateIdsAreRejectedWithTheLine(@TempDir Path dir) throws Exception {
        Path f = Files.writeString(dir.resolve("q.jsonl"), """
                {"id": "q1", "query": "one", "relevant": ["a"]}
                {"id": "q1", "query": "two", "relevant": ["b"]}
                """);
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class, () -> EvalQuery.loadJsonl(f));
        assertTrue(e.getMessage().contains("q.jsonl:2") && e.getMessage().contains("duplicate id 'q1'"), e.getMessage());
    }

    @Test
    void missingFileIsAnArgumentErrorNotAnIoCrash(@TempDir Path dir) {
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> EvalQuery.loadJsonl(dir.resolve("typo.jsonl")));
        assertEquals("Queries file not found: " + dir.resolve("typo.jsonl"), e.getMessage());
    }

    @Test
    void otherReadErrorsKeepTheirDetail(@TempDir Path dir) {
        // A directory exists but cannot be read as a file.
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class, () -> EvalQuery.loadJsonl(dir));
        assertTrue(e.getMessage().startsWith("Cannot read queries file " + dir + ": "), e.getMessage());
        assertTrue(!e.getMessage().contains("java.io"), e.getMessage());
    }

    @Test
    void findsJudgedDocumentsMissingFromTheIndex() {
        List<EvalQuery> qs = List.of(new EvalQuery("q", "t", Map.of("a.md", 1, "./b.md", 2, "zero.md", 0)));
        assertEquals(java.util.Set.of("./b.md"), EvalQuery.unknownDocuments(qs, java.util.Set.of("a.md", "b.md")));
    }
}
