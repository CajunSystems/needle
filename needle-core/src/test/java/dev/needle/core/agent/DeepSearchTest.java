package dev.needle.core.agent;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.needle.api.model.Document;
import dev.needle.api.model.Hit;
import dev.needle.api.model.HitContext;
import dev.needle.api.model.SearchMode;
import dev.needle.api.model.SearchRequest;
import dev.needle.api.model.SearchResult;
import dev.needle.api.model.Trace;
import dev.needle.api.spi.AgentPolicy;
import dev.needle.api.spi.AgentPolicy.Decision;
import dev.needle.core.Needle;
import dev.needle.core.chunk.RecursiveChunker;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Function;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

class DeepSearchTest {

    private Needle needle;
    private final List<List<Hit>> shown = new ArrayList<>();
    private final List<Boolean> lastFlags = new ArrayList<>();

    @BeforeEach
    void index() {
        needle = Needle.builder().chunker(new RecursiveChunker(60, 0)).build();
        needle.indexAll(List.of(
                new Document("install.md", "Install uv with the standalone installer script.\n\nUpdate it with self update."),
                new Document("cache.md", "The cache lives in the cache directory. Clean it with cache clean."),
                new Document("python.md", "uv downloads managed Python versions on demand."),
                new Document("noise.md", "Install notes for an unrelated tool.")));
    }

    @AfterEach
    void close() {
        needle.close();
    }

    private static SearchRequest request(String q) {
        return SearchRequest.of(q).withMode(SearchMode.LEXICAL).withTopK(10);
    }

    /** A policy that records what it was shown and answers with {@code decide(round)}. */
    private AgentPolicy scripted(Function<Integer, Decision> decide) {
        return (question, passages, round, last) -> {
            shown.add(passages);
            lastFlags.add(last);
            return decide.apply(round);
        };
    }

    private static List<String> docs(SearchResult r) {
        return r.hits().stream().map(h -> h.chunk().docId()).toList();
    }

    private String idOf(int round, String docId) {
        return shown.get(round - 1).stream().filter(h -> h.chunk().docId().equals(docId)).findFirst()
                .orElseThrow().chunk().id();
    }

    @Test
    void sufficientAfterOneRoundPutsTheKeptPassagesFirstAndStops() {
        AgentPolicy policy = scripted(round -> new Decision(true, List.of(idOf(1, "noise.md")), List.of("ignored")));
        SearchResult r = new DeepSearch(needle, policy, DeepSearch.Budget.DEFAULT).search(request("install"));

        assertEquals(1, shown.size(), "one judgement");
        assertEquals("noise.md", docs(r).get(0), "the kept passage leads, though BM25 ranked it lower");
        assertEquals(1, r.hits().get(0).stageRanks().get(DeepSearch.KEPT));
        assertTrue(docs(r).contains("install.md"), "the other passages found follow");
        assertFalse(r.hits().get(1).stageRanks().containsKey(DeepSearch.KEPT));
        assertEquals(List.of("search1", "judge1"), r.trace().stages().stream().map(Trace.Stage::name).toList());
    }

    @Test
    void followUpQueriesFindWhatTheFirstSearchMissedAndKeptPassagesAreShownAgain() {
        AgentPolicy policy = scripted(round -> round == 1
                ? new Decision(false, List.of(idOf(1, "install.md")), List.of("managed Python versions"))
                : new Decision(true, List.of(idOf(2, "install.md"), idOf(2, "python.md")), List.of()));
        SearchResult r = new DeepSearch(needle, policy, DeepSearch.Budget.DEFAULT).search(request("installer script"));

        assertFalse(shown.get(0).stream().anyMatch(h -> h.chunk().docId().equals("python.md")),
                "the first search cannot find it");
        assertEquals("install.md", shown.get(1).get(0).chunk().docId(), "kept passages come first in round 2");
        assertEquals(List.of("install.md", "python.md"), docs(r).subList(0, 2));
        assertEquals(List.of("search1", "judge1", "search2", "judge2"),
                r.trace().stages().stream().map(Trace.Stage::name).toList());
    }

    @Test
    void aPassageRetrievedButNotShownCanStillBeShownWhenALaterRoundRanksItHigher() {
        List<Document> more = new ArrayList<>();
        for (int i = 0; i < 15; i++) {
            more.add(new Document("guide" + i + ".md", "install guide " + i));
        }
        // One chunk that matches "install" too, but weakly (longer), so it ranks past the first 10 passages.
        more.add(new Document("zeta.md", "install filler filler zeta"));
        needle.indexAll(more);
        AgentPolicy policy = scripted(round -> new Decision(false, List.of(), List.of("zeta")));
        new DeepSearch(needle, policy, DeepSearch.Budget.DEFAULT.withMaxRounds(2))
                .search(request("install").withTopK(20));

        assertEquals(10, shown.get(0).size(), "round 1 shows 10 of the 20 retrieved");
        assertFalse(shown.get(0).stream().anyMatch(h -> h.chunk().docId().equals("zeta.md")));
        assertTrue(needle.search(request("install").withTopK(20)).hits().stream()
                .anyMatch(h -> h.chunk().docId().equals("zeta.md")), "but round 1 did retrieve it");
        assertTrue(shown.get(1).stream().anyMatch(h -> h.chunk().docId().equals("zeta.md")),
                "retrieved in round 1 but never shown, so round 2 shows it");
    }

    @Test
    void theLastRoundIsFlaggedAndItsQueriesAreNotSearched() {
        // New queries every round, so only the round limit can stop the search.
        AgentPolicy policy = scripted(round -> new Decision(false, List.of(), List.of("query " + round)));
        SearchResult r = new DeepSearch(needle, policy, DeepSearch.Budget.DEFAULT.withMaxRounds(2))
                .search(request("install"));

        assertEquals(List.of(false, true), lastFlags);
        assertEquals(List.of("search1", "judge1", "search2", "judge2"),
                r.trace().stages().stream().map(Trace.Stage::name).toList(), "round 2's \"query 2\" is not searched");
    }

    @Test
    void aRoundWhoseQueriesWereAllSearchedAlreadyEndsTheSearchWithoutAJudgement() {
        AgentPolicy policy = scripted(round -> new Decision(false, List.of(), List.of("INSTALL")));
        SearchResult r = new DeepSearch(needle, policy, DeepSearch.Budget.DEFAULT).search(request("install"));

        assertEquals(1, shown.size(), "no second API call for a search that would find nothing new");
        assertEquals(List.of("search1", "judge1"), r.trace().stages().stream().map(Trace.Stage::name).toList());
    }

    @Test
    void ifThePolicyAbstainsTheSearchEndsKeepingWhatWasKept() {
        AgentPolicy policy = scripted(round -> round == 1
                ? new Decision(false, List.of(idOf(1, "noise.md")), List.of("cache"))
                : Decision.ABSTAIN);
        SearchResult r = new DeepSearch(needle, policy, DeepSearch.Budget.DEFAULT).search(request("install"));

        assertEquals("noise.md", docs(r).get(0), "round 1's judgement still holds");
        assertTrue(docs(r).contains("cache.md"), "round 2's search results are still ranked");
        assertEquals("judge2:abstained", r.trace().stages().get(3).name());
    }

    @Test
    void keptIdsThatWereNotShownAreIgnored() {
        AgentPolicy policy = scripted(round -> new Decision(true, List.of("python.md#0", "no-such#9"), List.of()));
        SearchResult r = new DeepSearch(needle, policy, DeepSearch.Budget.DEFAULT).search(request("install"));

        assertFalse(docs(r).contains("python.md"), "a passage the policy never saw cannot be kept");
        assertTrue(r.hits().stream().noneMatch(h -> h.stageRanks().containsKey(DeepSearch.KEPT)));
    }

    @Test
    void noRoundStartsAfterTheTimeLimit() {
        long[] now = {0};
        AgentPolicy policy = (question, passages, round, last) -> {
            lastFlags.add(last);
            now[0] += Duration.ofSeconds(61).toNanos();   // the judgement took longer than the budget
            return new Decision(false, List.of(), List.of("cache"));
        };
        new DeepSearch(needle, policy, DeepSearch.Budget.DEFAULT, () -> now[0]).search(request("install"));

        assertEquals(List.of(false), lastFlags, "one judgement, then the deadline stops the search");
    }

    @Test
    void groupingKeepsOnePassagePerDocumentAndTheKeptOneWins() {
        // Across rounds two chunks of one page can be found; fusion ranks a.md#0 first, the policy kept a.md#1.
        Hit a0 = hit("a.md", 0), a1 = hit("a.md", 1), b0 = hit("b.md", 0);
        List<Hit> ranked = DeepSearch.rank(List.of(a1), List.of(a0, b0, a1), true);

        assertEquals(List.of("a.md#1", "b.md#0"), ranked.stream().map(h -> h.chunk().id()).toList(),
                "the kept chunk represents its page; the higher-fused a.md#0 is dropped");
        assertEquals(1, ranked.get(0).stageRanks().get(DeepSearch.KEPT));
        assertEquals(List.of("a.md#1", "a.md#0", "b.md#0"),
                DeepSearch.rank(List.of(a1), List.of(a0, b0, a1), false).stream().map(h -> h.chunk().id()).toList(),
                "without grouping both chunks stay, the kept one first");
    }

    private static Hit hit(String doc, int ordinal) {
        return new Hit(new dev.needle.api.model.Chunk(doc + "#" + ordinal, doc, ordinal, "text " + ordinal,
                java.util.Map.of()), 1, java.util.Map.of());
    }

    @Test
    void contextIsAddedToTheFinalHitsOnlyAndTopKHolds() {
        AgentPolicy policy = scripted(round -> new Decision(true, List.of(), List.of()));
        SearchResult r = new DeepSearch(needle, policy, DeepSearch.Budget.DEFAULT)
                .search(request("install standalone").withTopK(1).withContext(HitContext.neighbours(1)));

        assertTrue(shown.get(0).size() > 1, "the policy sees a round's worth of passages, not topK");
        shown.get(0).forEach(h -> assertNull(h.context(), "the policy judges passages without context"));
        assertEquals(1, r.hits().size());
        assertTrue(r.hits().get(0).text().length() > r.hits().get(0).chunk().text().length(), "context added");
        assertEquals("context", r.trace().stages().get(r.trace().stages().size() - 1).name());
    }

    @Test
    void cachedJudgementsGiveTheSameRankingWithAndWithoutContextForOneSetOfCalls() {
        int[] calls = {0};
        // A policy whose answers differ on every call, as an LLM's may.
        AgentPolicy varying = (question, passages, round, last) -> {
            calls[0]++;
            List<String> ids = passages.stream().map(h -> h.chunk().id()).toList();
            return new Decision(true, List.of(ids.get(calls[0] % ids.size())), List.of());
        };
        DeepSearch deep = new DeepSearch(needle, new CachingAgentPolicy(varying, 100), DeepSearch.Budget.DEFAULT);
        SearchResult plain = deep.search(request("install"));
        SearchResult withContext = deep.search(request("install").withContext(HitContext.neighbours(1)));

        assertEquals(1, calls[0], "the second search reuses the judgement");
        assertEquals(plain.hits().stream().map(h -> h.chunk().id()).toList(),
                withContext.hits().stream().map(h -> h.chunk().id()).toList());
    }

    /** Synonyms share a dimension; stands in for a semantic model. */
    private static final dev.needle.api.spi.Embedder CONCEPTS = new dev.needle.api.spi.Embedder() {
        private final java.util.Map<String, Integer> dims = java.util.Map.of(
                "car", 0, "automobile", 0, "invoice", 1, "bill", 1, "receipt", 1);

        @Override
        public int dimensions() {
            return 3;
        }

        @Override
        public float[] embedQuery(String text) {
            float[] v = {0, 0, 0.01f};
            for (String token : text.toLowerCase(java.util.Locale.ROOT).split("\\W+")) {
                Integer d = dims.get(token);
                if (d != null) {
                    v[d] += 1;
                }
            }
            return v;
        }

        @Override
        public List<float[]> embedDocuments(List<String> texts) {
            return texts.stream().map(this::embedQuery).toList();
        }
    };

    @Test
    void autoStaysFastWhenKeywordAndVectorSearchAgreeOnTheTopAndGoesDeepWhenTheyDoNot() {
        try (Needle hybrid = Needle.builder().embedder(CONCEPTS).build()) {
            hybrid.indexAll(List.of(new Document("repair.md", "car repair guide"),
                    // Says "automobile" once but is about invoices: keyword search ranks it first, vectors do not.
                    new Document("billing.md", "automobile invoice bill receipt invoice")));
            AgentPolicy policy = scripted(round -> new Decision(true, List.of(), List.of()));
            DeepSearch deep = new DeepSearch(hybrid, policy, DeepSearch.Budget.DEFAULT);

            SearchResult sure = deep.searchAuto(SearchRequest.of("car").withGroupByDocument(true));
            assertTrue(shown.isEmpty(), "no judgement when both searches put repair.md first");
            assertEquals("auto:fast", sure.trace().stages().get(0).name());
            assertEquals("repair.md", docs(sure).get(0));

            SearchResult unsure = deep.searchAuto(SearchRequest.of("automobile").withGroupByDocument(true));
            assertEquals(1, shown.size(), "escalated: the policy judged once");
            assertEquals(List.of("auto:deep", "search1", "judge1"),
                    unsure.trace().stages().stream().map(Trace.Stage::name).toList());
        }
    }

    @Test
    void anEscalatedQueryIsRewrittenOnceAndAConfidentOneKeepsTopKAndContext() {
        int[] rewrites = {0};
        dev.needle.api.spi.QueryRewriter counting = (q, answer) -> {
            rewrites[0]++;
            return dev.needle.api.spi.QueryRewriter.Rewrite.NONE;
        };
        try (Needle hybrid = Needle.builder().embedder(CONCEPTS).chunker(new RecursiveChunker(20, 0))
                .queryRewriter(counting).build()) {
            hybrid.indexAll(List.of(new Document("repair.md", "car repair guide.\n\nTools you need first."),
                    new Document("billing.md", "automobile invoice bill receipt invoice")));
            DeepSearch deep = new DeepSearch(hybrid, scripted(round -> new Decision(true, List.of(), List.of())),
                    DeepSearch.Budget.DEFAULT);

            deep.searchAuto(SearchRequest.of("automobile"));
            assertEquals(1, shown.size(), "escalated");
            assertEquals(1, rewrites[0], "the fast search's rewrite serves as round 1's");

            SearchResult sure = deep.searchAuto(SearchRequest.of("car").withTopK(1).withContext(HitContext.neighbours(1)));
            assertEquals(1, shown.size(), "not escalated");
            assertEquals(1, sure.hits().size(), "topK holds although the fast search fetched a round's worth");
            assertTrue(sure.hits().get(0).text().contains("Tools you need"), "context added: " + sure.hits().get(0).text());
        }
    }

    @Test
    void autoNeedsHybridSearchOnAnIndexWithVectors() {
        DeepSearch lexicalOnly = new DeepSearch(needle, scripted(r -> Decision.ABSTAIN), DeepSearch.Budget.DEFAULT);
        assertThrows(IllegalArgumentException.class, () -> lexicalOnly.searchAuto(SearchRequest.of("install")));
        try (Needle hybrid = Needle.builder().embedder(CONCEPTS).build()) {
            hybrid.indexAll(List.of(new Document("a.md", "car")));
            DeepSearch d = new DeepSearch(hybrid, scripted(r -> Decision.ABSTAIN), DeepSearch.Budget.DEFAULT);
            assertThrows(IllegalArgumentException.class,
                    () -> d.searchAuto(SearchRequest.of("car").withMode(SearchMode.LEXICAL)));
        }
        assertTrue(shown.isEmpty());
    }

    @Test
    void budgetsMustBePositive() {
        assertThrows(IllegalArgumentException.class, () -> new DeepSearch.Budget(0, 3, 10, Duration.ofSeconds(1)));
        assertThrows(IllegalArgumentException.class, () -> DeepSearch.Budget.DEFAULT.withMaxRounds(0));
    }
}
