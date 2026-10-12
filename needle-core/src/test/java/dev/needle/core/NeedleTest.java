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
import dev.needle.api.model.Trace;
import dev.needle.api.spi.QueryRewriter;
import dev.needle.core.chunk.RecursiveChunker;
import java.nio.file.Path;
import java.util.ArrayList;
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
            assertEquals(List.of("embed", "lexical", "semantic", "fusion", "rerank"),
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

        // The failed open must release write.lock so a corrected retry succeeds.
        try (Needle n = Needle.builder().indexDir(dir).embedder(new ConceptEmbedder()).build()) {
            assertEquals(4, n.chunkCount());
        }
    }

    /** ConceptEmbedder vectors under a given fingerprint: same size, possibly "another model". */
    private static ConceptEmbedder fingerprinted(String fingerprint) {
        return new ConceptEmbedder() {
            @Override
            public String fingerprint() {
                return fingerprint;
            }
        };
    }

    @Test
    void anotherModelWithTheSameVectorSizeIsRejected(@TempDir Path dir) {
        try (Needle n = Needle.builder().indexDir(dir).embedder(fingerprinted("model-a")).build()) {
            n.indexAll(CORPUS);
        }

        IllegalStateException writable = assertThrows(IllegalStateException.class,
                () -> Needle.builder().indexDir(dir).embedder(fingerprinted("model-b")).build());
        assertTrue(writable.getMessage().contains("embedder model-a but the configured embedder is model-b"),
                writable.getMessage());
        IllegalStateException readOnly = assertThrows(IllegalStateException.class,
                () -> Needle.builder().indexDir(dir).embedder(fingerprinted("model-b")).readOnly(true).build());
        assertEquals(writable.getMessage(), readOnly.getMessage());

        // The failed opens released the lock; the same model and an unknown one are both accepted.
        try (Needle n = Needle.builder().indexDir(dir).embedder(fingerprinted("model-a")).build()) {
            assertEquals("cars", docIds(n.search("automobile")).get(0));
        }
        try (Needle n = Needle.builder().indexDir(dir).embedder(new ConceptEmbedder()).readOnly(true).build()) {
            assertEquals("cars", docIds(n.search("automobile")).get(0));
        }
        // Lexical-only use of a vector index needs no embedder, so nothing is checked.
        try (Needle n = Needle.builder().indexDir(dir).readOnly(true).build()) {
            assertEquals("errors", docIds(n.search(SearchRequest.of("ERR_4521").withMode(SearchMode.LEXICAL))).get(0));
        }
    }

    @Test
    void aWrongEmbedderIsRefusedBeforeItIsAskedForItsSize(@TempDir Path dir) {
        try (Needle n = Needle.builder().indexDir(dir).embedder(fingerprinted("model-a")).build()) {
            n.indexAll(CORPUS);
        }
        ConceptEmbedder probing = new ConceptEmbedder() {
            @Override
            public String fingerprint() {
                return "model-b";
            }

            @Override
            public int dimensions() {
                throw new AssertionError("dimensions() can be a billed probe and must not run");
            }
        };
        assertThrows(IllegalStateException.class, () -> Needle.builder().indexDir(dir).embedder(probing).build());
        try (Needle n = Needle.builder().indexDir(dir).embedder(fingerprinted("model-a")).build()) {
            assertEquals("model-a", n.indexedEmbedderFingerprint());
        }
    }

    @Test
    void anIndexWithoutAFingerprintStaysUncheckedRatherThanAdoptingOne(@TempDir Path dir) {
        // Built by an embedder that does not say what it is, as every index before fingerprints was.
        try (Needle n = Needle.builder().indexDir(dir).embedder(new ConceptEmbedder()).build()) {
            n.indexAll(CORPUS);
        }
        try (Needle n = Needle.builder().indexDir(dir).embedder(fingerprinted("model-a")).build()) {
            n.index(new Document("extra", "A feline on a mat."));
        }
        // Recording model-a above would have locked out the embedder that really built most of the vectors.
        try (Needle n = Needle.builder().indexDir(dir).embedder(fingerprinted("model-b")).build()) {
            assertEquals(5, n.chunkCount());
            assertEquals(null, n.indexedEmbedderFingerprint());
        }
    }

    @Test
    void readOnlyOpenNeedsNoLockWritesNothingAndRunsAlongsideAWriter(@TempDir Path dir) throws Exception {
        try (Needle writer = Needle.builder().indexDir(dir).embedder(new ConceptEmbedder()).build()) {
            writer.indexAll(CORPUS);
            List<String> before = fileNames(dir);

            // A writer holds write.lock; readers must still open, and must not touch the index.
            try (Needle reader = Needle.builder().indexDir(dir).embedder(new ConceptEmbedder()).readOnly(true).build()) {
                assertEquals("cars", docIds(reader.search("automobile")).get(0));
                assertThrows(IllegalStateException.class, () -> reader.index(new Document("x", "y")));
                assertThrows(IllegalStateException.class, () -> reader.delete("cars"));
            }
            assertEquals(before, fileNames(dir));
        }
        // Read-only opens after the writer closed must not create a new commit either.
        List<String> closed = fileNames(dir);
        try (Needle reader = Needle.builder().indexDir(dir).embedder(new ConceptEmbedder()).readOnly(true).build()) {
            reader.search("kitten");
        }
        assertEquals(closed, fileNames(dir));
    }

    @Test
    void refreshShowsWhatAWriterCommittedAndRefusesAReplacedIndex(@TempDir Path dir) throws Exception {
        try (Needle writer = Needle.builder().indexDir(dir).build()) {
            writer.index(new Document("a", "alpha"));
            try (Needle reader = Needle.builder().indexDir(dir).readOnly(true).build()) {
                writer.index(new Document("b", "beta"));
                assertTrue(reader.search("beta").hits().isEmpty(), "a read-only open is a snapshot");
                reader.refresh();
                assertEquals("b", reader.search("beta").hits().get(0).chunk().docId());
                reader.refresh();   // nothing changed: still fine
            }
        }

        // The directory is emptied and rebuilt with vectors while a reader has the old, lexical-only index open.
        try (Needle reader = Needle.builder().indexDir(dir).readOnly(true).build()) {
            try (var files = java.nio.file.Files.list(dir)) {
                for (Path f : files.toList()) {
                    java.nio.file.Files.delete(f);
                }
            }
            try (Needle rebuilt = Needle.builder().indexDir(dir).embedder(new ConceptEmbedder()).build()) {
                rebuilt.index(new Document("c", "car"));
            }
            IllegalStateException e = assertThrows(IllegalStateException.class, reader::refresh);
            assertTrue(e.getMessage().contains("replaced"), e.getMessage());
        }
    }

    @Test
    void anIndexWithChangedSettingsIsNeverPublishedToSearchesAndTheOldSnapshotKeepsWorking(@TempDir Path dir)
            throws Exception {
        try (Needle first = Needle.builder().indexDir(dir).build()) {
            first.index(new Document("a", "alpha"));
        }
        try (Needle reader = Needle.builder().indexDir(dir).readOnly(true).build()) {
            // A commit that records other settings (here a vector size) than the ones the reader opened with.
            try (var fs = org.apache.lucene.store.FSDirectory.open(dir);
                    var w = new org.apache.lucene.index.IndexWriter(fs, new org.apache.lucene.index.IndexWriterConfig())) {
                var doc = new org.apache.lucene.document.Document();
                doc.add(new org.apache.lucene.document.StringField("id", "z#0", org.apache.lucene.document.Field.Store.YES));
                doc.add(new org.apache.lucene.document.StringField("docId", "z", org.apache.lucene.document.Field.Store.YES));
                w.addDocument(doc);
                w.setLiveCommitData(Map.of("needle.vectorDims", "4", "needle.links", "1").entrySet());
                w.commit();
            }
            IllegalStateException e = assertThrows(IllegalStateException.class, reader::refresh);
            assertTrue(e.getMessage().contains("replaced"), e.getMessage());
            assertFalse(reader.documentIds().contains("z"), "the refused commit was never made visible");
            assertEquals("a", reader.search(SearchRequest.of("alpha").withMode(SearchMode.LEXICAL)).hits().get(0)
                    .chunk().docId(), "searches keep the snapshot that was open");
            assertThrows(IllegalStateException.class, reader::refresh, "and every later refresh refuses too");
        }
    }

    @Test
    void refreshingAClosedIndexSaysItIsClosed(@TempDir Path dir) {
        try (Needle writer = Needle.builder().indexDir(dir).build()) {
            writer.index(new Document("a", "alpha"));
        }
        Needle reader = Needle.builder().indexDir(dir).readOnly(true).build();
        reader.close();
        IllegalStateException e = assertThrows(IllegalStateException.class, reader::refresh);
        assertEquals("This index is closed.", e.getMessage());
    }

    @Test
    void readOnlyDoesNotAskTheEmbedderForDimensions(@TempDir Path dir) {
        try (Needle n = Needle.builder().indexDir(dir).embedder(new ConceptEmbedder()).build()) {
            n.indexAll(CORPUS);
        }
        dev.needle.api.spi.Embedder noProbe = new ConceptEmbedder() {
            @Override
            public int dimensions() {
                throw new AssertionError("dimensions() must not be called when opening read-only");
            }
        };
        try (Needle n = Needle.builder().indexDir(dir).embedder(noProbe).readOnly(true).build()) {
            assertEquals("cars", docIds(n.search("vehicle")).get(0));
        }
    }

    @Test
    void readOnlyOnMissingIndexFailsClearly(@TempDir Path dir) {
        IllegalStateException e = assertThrows(IllegalStateException.class,
                () -> Needle.builder().indexDir(dir).readOnly(true).build());
        assertTrue(e.getMessage().contains("No index"), e.getMessage());
    }

    @Test
    void reindexingToEmptyTextRemovesTheDocument() {
        try (Needle n = newNeedle()) {
            n.index(new Document("doc", "something searchable"));
            n.index(new Document("doc", "   "));
            assertEquals(0, n.chunkCount());
            assertTrue(n.documentIds().isEmpty());
        }
    }

    @Test
    void embeddingBatchesSpanDocuments() {
        int[] calls = {0};
        ConceptEmbedder counting = new ConceptEmbedder() {
            @Override
            public List<float[]> embedDocuments(List<String> texts) {
                calls[0]++;
                return super.embedDocuments(texts);
            }
        };
        List<Document> many = new java.util.ArrayList<>();
        for (int i = 0; i < 100; i++) {
            many.add(new Document("d" + i, "tiny doc " + i));
        }
        try (Needle n = Needle.builder().embedder(counting).build()) {
            n.indexAll(many);
            assertEquals(100, n.chunkCount());
            assertEquals(100, n.documentIds().size());
        }
        assertEquals(2, calls[0], "100 chunks should be embedded in 2 batches of up to 64, not 100 calls");
    }

    @Test
    void queryWithWrongEmbedderSizeExplainsTheMismatch(@TempDir Path dir) {
        try (Needle n = Needle.builder().indexDir(dir).embedder(new ConceptEmbedder()).build()) {
            n.indexAll(CORPUS);
        }
        dev.needle.api.spi.Embedder wider = new dev.needle.api.spi.Embedder() {
            public int dimensions() { return 8; }
            public float[] embedQuery(String q) { return new float[8]; }
            public List<float[]> embedDocuments(List<String> t) { return List.of(); }
        };
        try (Needle n = Needle.builder().indexDir(dir).embedder(wider).readOnly(true).build()) {
            for (SearchMode mode : new SearchMode[] {SearchMode.HYBRID, SearchMode.SEMANTIC}) {
                IllegalStateException e = assertThrows(IllegalStateException.class,
                        () -> n.search(SearchRequest.of("car").withMode(mode)));
                assertTrue(e.getMessage().contains("built with 4-dimensional")
                        && e.getMessage().contains("produces 8"), e.getMessage());
            }
        }
    }

    @Test
    void deleteAllRemovesSeveralDocuments() {
        try (Needle n = newNeedle()) {
            n.indexAll(CORPUS);
            n.deleteAll(List.of("cars", "cats"));
            assertEquals(java.util.Set.of("errors", "rechnung"), n.documentIds());
        }
    }

    @Test
    void rerankerSeesOnlyRerankDepthCandidatesButNeverFewerThanTopK() {
        List<Integer> seenSizes = new java.util.ArrayList<>();
        dev.needle.api.spi.Reranker reversing = (query, candidates, limit) -> {
            seenSizes.add(candidates.size());
            List<Hit> reversed = new java.util.ArrayList<>(candidates);
            java.util.Collections.reverse(reversed);
            return reversed.subList(0, Math.min(limit, reversed.size()));
        };
        List<Document> many = new java.util.ArrayList<>();
        for (int i = 0; i < 30; i++) {
            many.add(new Document("d" + i, "shared term number " + i));
        }
        try (Needle n = Needle.builder().reranker(reversing).rerankDepth(5).build()) {
            n.indexAll(many);

            SearchResult small = n.search(SearchRequest.of("shared term").withTopK(3));
            assertEquals(5, seenSizes.get(0), "rerankDepth bounds what the reranker sees");
            assertEquals(3, small.hits().size());

            SearchResult large = n.search(SearchRequest.of("shared term").withTopK(12));
            assertEquals(12, seenSizes.get(1), "topK larger than the depth must still be fully served");
            assertEquals(12, large.hits().size());
            assertEquals("rerank", small.trace().stages().get(small.trace().stages().size() - 1).name());
        }
    }

    @Test
    void aLargeRerankDepthEnlargesTheCandidatePool() {
        List<Integer> seen = new java.util.ArrayList<>();
        dev.needle.api.spi.Reranker spy = (query, candidates, limit) -> {
            seen.add(candidates.size());
            return candidates.subList(0, Math.min(limit, candidates.size()));
        };
        List<Document> many = new java.util.ArrayList<>();
        for (int i = 0; i < 300; i++) {
            many.add(new Document("d" + i, "shared term number " + i));
        }
        try (Needle n = Needle.builder().reranker(spy).rerankDepth(200).build()) {
            n.indexAll(many);
            assertEquals(10, n.search(SearchRequest.of("shared term").withTopK(10)).hits().size());
            assertEquals(200, seen.get(0), "depth 200 must not be capped by the default pool of 50");

            // Opting out per request skips the reranker entirely (and its larger pool).
            n.search(SearchRequest.of("shared term").withTopK(10).withRerank(false));
            assertEquals(1, seen.size());
        }
    }

    @Test
    void groupByDocumentReturnsDistinctDocumentsEvenWhenOneDocumentFloodsTheChunks() {
        String flood = "alpha alpha alpha alpha\n\n".repeat(150);
        try (Needle n = Needle.builder().chunker(new dev.needle.core.chunk.RecursiveChunker(30, 0)).build()) {
            n.indexAll(List.of(
                    new Document("big", flood),
                    new Document("one", "alpha beta gamma"),
                    new Document("two", "alpha delta epsilon"),
                    new Document("three", "alpha zeta eta")));

            List<String> chunkLevel = docIds(n.search(SearchRequest.of("alpha").withTopK(3)));
            assertEquals(java.util.Set.of("big"), new java.util.HashSet<>(chunkLevel),
                    "without grouping the flooding document fills every slot");

            List<String> grouped = docIds(n.search(SearchRequest.of("alpha").withTopK(3).withGroupByDocument(true)));
            assertEquals(3, grouped.size());
            assertEquals(3, new java.util.HashSet<>(grouped).size(), "one hit per document: " + grouped);
            assertEquals("big", grouped.get(0));

            // Asking for more documents than exist returns them all, once, without looping forever.
            assertEquals(4, n.search(SearchRequest.of("alpha").withTopK(10).withGroupByDocument(true)).hits().size());
        }
    }

    @Test
    void groupedSearchRunsTheRerankerOnceOnDistinctDocuments() {
        List<Integer> calls = new java.util.ArrayList<>();
        dev.needle.api.spi.Reranker spy = (query, candidates, limit) -> {
            calls.add(candidates.size());
            assertEquals(candidates.size(), candidates.stream().map(h -> h.chunk().docId()).distinct().count());
            return candidates.subList(0, Math.min(limit, candidates.size()));
        };
        String flood = "alpha alpha alpha alpha\n\n".repeat(150);
        try (Needle n = Needle.builder().chunker(new dev.needle.core.chunk.RecursiveChunker(30, 0))
                .reranker(spy).rerankDepth(3).build()) {
            n.indexAll(List.of(new Document("big", flood), new Document("one", "alpha beta"),
                    new Document("two", "alpha gamma"), new Document("three", "alpha delta")));
            n.search(SearchRequest.of("alpha").withTopK(3).withGroupByDocument(true));
            assertEquals(List.of(3), calls, "single rerank call, after deepening, on distinct documents");
        }
    }

    @Test
    void groupedSearchStopsDeepeningWhenDeeperFetchesAddNoNewDocuments() {
        int[] retrievalRounds = {0};
        dev.needle.core.fusion.ReciprocalRankFusion rrf = new dev.needle.core.fusion.ReciprocalRankFusion();
        dev.needle.api.spi.Fuser counting = (lists, limit) -> {
            retrievalRounds[0]++;
            return rrf.fuse(lists, limit);
        };
        // 20 documents, each with one strong chunk ("alpha omega") and 59 weaker ones ("alpha beta"): the first
        // fetch already contains every document, yet retrievers stay "full" and the reranker wants 50 documents.
        List<Document> docs = new java.util.ArrayList<>();
        for (int i = 0; i < 20; i++) {
            docs.add(new Document("d" + i, "alpha omega\n\n" + "alpha beta\n\n".repeat(59)));
        }
        try (Needle n = Needle.builder().chunker(new dev.needle.core.chunk.RecursiveChunker(15, 0))
                .fuser(counting).build()) {
            n.indexAll(docs);
            retrievalRounds[0] = 0;

            SearchResult r = n.search(SearchRequest.of("alpha omega").withTopK(10).withGroupByDocument(true));

            assertEquals(10, r.hits().size());
            assertTrue(r.hits().stream().allMatch(h -> h.chunk().text().equals("alpha omega")), "strongest chunks");
            // Without the stop, pools would go 50 -> 200 -> 800 -> 1000 (4 rounds) adding nothing.
            assertEquals(2, retrievalRounds[0], "one fetch, plus one deeper fetch that found nothing new");
        }
    }

    @Test
    void rerankDepthMustBePositive() {
        assertThrows(IllegalArgumentException.class, () -> Needle.builder().rerankDepth(0));
    }

    // ---- context ----

    @Test
    void contextAddsTheSurroundingTextWithoutChangingTheRanking() {
        Document longDoc = new Document("guide", "Intro paragraph about setup.\n\nThe ERR_4521 code means the disk "
                + "is full.\n\nFree space with the cleanup command.");
        try (Needle n = Needle.builder().chunker(new RecursiveChunker(40, 0)).build()) {
            n.indexAll(List.of(longDoc));
            SearchRequest base = SearchRequest.of("ERR_4521").withMode(SearchMode.LEXICAL).withTopK(1);

            SearchResult plain = n.search(base);
            SearchResult wide = n.search(base.withContext(dev.needle.api.model.HitContext.neighbours(1)));

            assertEquals(plain.hits().get(0).chunk(), wide.hits().get(0).chunk());
            assertEquals(null, plain.hits().get(0).context());
            assertTrue(wide.hits().get(0).text().contains("Intro") && wide.hits().get(0).text().contains("cleanup"),
                    wide.hits().get(0).text());
            assertEquals("context", wide.trace().stages().get(wide.trace().stages().size() - 1).name());
        }
    }

    // ---- query rewriting ----

    @Test
    void rewrittenQueriesFindWhatTheOriginalMisses() {
        QueryRewriter rewriter = (q, answer) -> new QueryRewriter.Rewrite(List.of("automobile"), null);
        try (Needle n = Needle.builder().queryRewriter(rewriter).build()) {
            n.indexAll(CORPUS);
            SearchRequest auto = SearchRequest.of("auto").withMode(SearchMode.LEXICAL);

            assertTrue(n.search(auto.withRewrite(false)).hits().isEmpty(), "BM25 alone has no match for 'auto'");
            SearchResult r = n.search(auto);
            assertEquals("cars", docIds(r).get(0));
            assertEquals(Map.of("lexical:r1", 1), r.hits().get(0).stageRanks());
            assertEquals(List.of("rewrite", "lexical", "lexical:r1", "fusion", "rerank"),
                    r.trace().stages().stream().map(Trace.Stage::name).toList());
        }
    }

    @Test
    void theHypotheticalAnswerIsSearchedSemanticallyAsADocument() {
        List<String> embeddedAsDocuments = new ArrayList<>();
        ConceptEmbedder embedder = new ConceptEmbedder() {
            @Override
            public List<float[]> embedDocuments(List<String> texts) {
                embeddedAsDocuments.addAll(texts);
                return super.embedDocuments(texts);
            }
        };
        QueryRewriter rewriter = (q, answer) -> new QueryRewriter.Rewrite(List.of(), "A kitten likes to sleep.");
        try (Needle n = Needle.builder().embedder(embedder).queryRewriter(rewriter).build()) {
            n.indexAll(CORPUS);
            embeddedAsDocuments.clear();

            SearchResult r = n.search(SearchRequest.of("what do young ones do all day").withMode(SearchMode.SEMANTIC));

            assertEquals(List.of("A kitten likes to sleep."), embeddedAsDocuments);
            Hit cats = r.hits().stream().filter(h -> h.chunk().docId().equals("cats")).findFirst().orElseThrow();
            assertEquals(1, cats.stageRanks().get("semantic:hyde"));
        }
    }

    @Test
    void rewritesThatRepeatTheQueryAreDroppedAndTheRerankerSeesTheOriginal() {
        List<String> rerankedFor = new ArrayList<>();
        dev.needle.api.spi.Reranker spy = (query, candidates, limit) -> {
            rerankedFor.add(query);
            return candidates.subList(0, Math.min(limit, candidates.size()));
        };
        QueryRewriter rewriter = (q, answer) -> new QueryRewriter.Rewrite(List.of("CAR", "car", "automobile"), null);
        try (Needle n = Needle.builder().queryRewriter(rewriter).reranker(spy).build()) {
            n.indexAll(CORPUS);

            SearchResult r = n.search(SearchRequest.of("car").withMode(SearchMode.LEXICAL));

            assertEquals(List.of("rewrite", "lexical", "lexical:r1", "fusion", "rerank"),
                    r.trace().stages().stream().map(Trace.Stage::name).toList());
            assertEquals(1, r.trace().stages().get(0).resultCount(), "one new query");
            assertEquals(List.of("car"), rerankedFor);
        }
    }

    @Test
    void keywordSearchesDoNotAskForAHypotheticalAnswerAndEmbeddingHasItsOwnStage() {
        List<Boolean> asked = new ArrayList<>();
        QueryRewriter rewriter = (q, answer) -> {
            asked.add(answer);
            return new QueryRewriter.Rewrite(List.of("automobile"), "A car is a vehicle.");
        };
        try (Needle n = Needle.builder().embedder(new ConceptEmbedder()).queryRewriter(rewriter).build()) {
            n.indexAll(CORPUS);

            SearchResult lexical = n.search(SearchRequest.of("auto").withMode(SearchMode.LEXICAL));
            assertEquals(1, lexical.trace().stages().get(0).resultCount(), "the unsearched answer is not counted");

            SearchResult hybrid = n.search(SearchRequest.of("auto"));
            assertEquals(List.of(false, true), asked);
            assertEquals(List.of("rewrite", "embed", "lexical", "lexical:r1", "semantic", "semantic:r1",
                            "semantic:hyde", "fusion", "rerank"),
                    hybrid.trace().stages().stream().map(Trace.Stage::name).toList());
            assertEquals(3, hybrid.trace().stages().get(1).resultCount(), "three texts embedded");
        }
    }

    @Test
    void withRewriteFalseTheRewriterIsNotCalled() {
        int[] calls = {0};
        QueryRewriter counting = (q, answer) -> {
            calls[0]++;
            return QueryRewriter.Rewrite.NONE;
        };
        try (Needle n = Needle.builder().queryRewriter(counting).build()) {
            n.indexAll(CORPUS);
            SearchResult r = n.search(SearchRequest.of("car").withMode(SearchMode.LEXICAL).withRewrite(false));
            assertEquals(0, calls[0]);
            assertFalse(r.trace().stages().stream().anyMatch(s -> s.name().equals("rewrite")));
            n.search(SearchRequest.of("car").withMode(SearchMode.LEXICAL));
            assertEquals(1, calls[0]);
        }
    }

    private static List<String> fileNames(Path dir) throws java.io.IOException {
        try (var files = java.nio.file.Files.list(dir)) {
            return files.map(p -> p.getFileName().toString()).filter(n -> !n.equals("write.lock")).sorted().toList();
        }
    }
}
