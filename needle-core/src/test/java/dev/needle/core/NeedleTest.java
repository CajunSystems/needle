package dev.needle.core;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.needle.api.model.Document;
import dev.needle.api.model.Hit;
import dev.needle.api.model.SearchMode;
import dev.needle.api.model.SearchRequest;
import dev.needle.api.model.SearchResult;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class NeedleTest {

    private static final List<Document> CORPUS = List.of(
            new Document("cars", "The automobile industry builds a car every minute.", Map.of("lang", "en")),
            new Document("cats", "A kitten is a young cat that likes to sleep.", Map.of("lang", "en")),
            new Document("errors", "Failure code ERR_4521 means the disk is full.", Map.of("lang", "en")),
            new Document("rechnung", "Die Rechnung wurde per Post verschickt.", Map.of("lang", "de")));

    private static Needle newNeedle() {
        return Needle.builder().embedder(new ConceptEmbedder()).build();
    }

    private static List<String> docIds(SearchResult r) {
        return r.hits().stream().map(h -> h.chunk().docId()).toList();
    }

    @Test
    void lexicalFindsExactTokensThatEmbeddingsMiss() {
        try (Needle n = newNeedle()) {
            n.indexAll(CORPUS);
            SearchResult r = n.search(SearchRequest.of("ERR_4521").withMode(SearchMode.LEXICAL));
            assertEquals("errors", docIds(r).get(0));
        }
    }

    @Test
    void semanticFindsSynonymsThatBm25Misses() {
        try (Needle n = newNeedle()) {
            n.indexAll(CORPUS);
            // "vehicle" never appears in the corpus, so BM25 alone finds nothing...
            assertTrue(n.search(SearchRequest.of("vehicle").withMode(SearchMode.LEXICAL)).hits().isEmpty());
            // ...but the semantic retriever links it to "car"/"automobile".
            assertEquals("cars", docIds(n.search(SearchRequest.of("vehicle").withMode(SearchMode.SEMANTIC))).get(0));
        }
    }

    @Test
    void hybridCombinesBothAndExplainsWhy() {
        try (Needle n = newNeedle()) {
            n.indexAll(CORPUS);
            SearchResult r = n.search("vehicle ERR_4521");
            List<String> ids = docIds(r);
            assertTrue(ids.contains("cars"), "semantic hit expected: " + ids);
            assertTrue(ids.contains("errors"), "lexical hit expected: " + ids);

            Hit errors = r.hits().stream().filter(h -> h.chunk().docId().equals("errors")).findFirst().orElseThrow();
            assertTrue(errors.stageRanks().containsKey("lexical"));
            assertEquals(List.of("lexical", "semantic", "fusion", "rerank"),
                    r.trace().stages().stream().map(s -> s.name()).toList());
        }
    }

    @Test
    void metadataFiltersApplyToBothRetrievers() {
        try (Needle n = newNeedle()) {
            n.indexAll(CORPUS);
            for (SearchMode mode : SearchMode.values()) {
                SearchResult r = n.search(SearchRequest.of("invoice Rechnung bill")
                        .withMode(mode).withFilters(Map.of("lang", "de")));
                assertFalse(r.hits().isEmpty(), mode.toString());
                assertTrue(docIds(r).stream().allMatch("rechnung"::equals), mode + " -> " + docIds(r));
            }
        }
    }

    @Test
    void reindexingReplacesAndDeleteRemoves() {
        try (Needle n = newNeedle()) {
            n.index(new Document("doc", "first version about zebras"));
            n.index(new Document("doc", "second version about giraffes"));
            assertEquals(1, n.chunkCount());
            assertTrue(n.search(SearchRequest.of("zebras").withMode(SearchMode.LEXICAL)).hits().isEmpty());
            assertEquals("doc", docIds(n.search(SearchRequest.of("giraffes").withMode(SearchMode.LEXICAL))).get(0));

            n.delete("doc");
            assertEquals(0, n.chunkCount());
            assertTrue(n.search("giraffes").hits().isEmpty());
        }
    }

    @Test
    void lexicalOnlyWithoutEmbedder() {
        try (Needle n = Needle.builder().build()) {
            n.indexAll(CORPUS);
            assertEquals("cats", docIds(n.search("kitten")).get(0)); // HYBRID degrades to LEXICAL
            assertThrows(IllegalStateException.class,
                    () -> n.search(SearchRequest.of("kitten").withMode(SearchMode.SEMANTIC)));
        }
    }

    @Test
    void userInputCannotBreakTheQuery() {
        try (Needle n = newNeedle()) {
            n.indexAll(CORPUS);
            n.search("AND OR (( \"unbalanced [ :: * ? ~ \\");
            n.search("   ");
        }
    }

    @Test
    void persistsAcrossReopenAndRejectsDimensionChange(@TempDir Path dir) {
        try (Needle n = Needle.builder().indexDir(dir).embedder(new ConceptEmbedder()).build()) {
            n.indexAll(CORPUS);
        }
        try (Needle n = Needle.builder().indexDir(dir).embedder(new ConceptEmbedder()).build()) {
            assertEquals(4, n.chunkCount());
            assertEquals("cars", docIds(n.search("automobile")).get(0));
        }
        IllegalStateException e = assertThrows(IllegalStateException.class, () -> Needle.builder()
                .indexDir(dir).embedder(new dev.needle.api.spi.Embedder() {
                    public int dimensions() { return 8; }
                    public float[] embedQuery(String q) { return new float[8]; }
                    public List<float[]> embedDocuments(List<String> t) { return List.of(); }
                }).build());
        assertTrue(e.getMessage().contains("4-dimensional"), e.getMessage());
    }
}
