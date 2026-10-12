package dev.needle.core;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.needle.api.model.Chunk;
import dev.needle.api.model.Document;
import dev.needle.api.model.Hit;
import dev.needle.api.model.SearchMode;
import dev.needle.api.model.SearchRequest;
import dev.needle.api.model.SearchResult;
import dev.needle.core.chunk.FormatAwareChunker;
import dev.needle.core.chunk.MarkdownChunker;
import dev.needle.core.index.LuceneIndex;
import dev.needle.core.links.LinkFollower;
import dev.needle.core.links.MarkdownLinks;
import dev.needle.core.links.MarkdownLinks.Link;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class LinksTest {

    @Test
    void relativeLinksResolveAgainstTheLinkingDocument() {
        String text = "See [the lockfile](../layout.md#the-lockfile), [sync](./sync.md), [site](https://x.io/a.md), "
                + "[here](#local), ![img](pic.png), [again](./sync.md) and [root](/guides/projects.md).";
        assertEquals(List.of(new Link("concepts/layout.md", "the-lockfile"), new Link("concepts/projects/sync.md", ""),
                        new Link("guides/projects.md", "")),
                MarkdownLinks.extract(text, "concepts/projects/config.md"));
        assertTrue(MarkdownLinks.extract("[up](../../../x.md)", "a/b.md").isEmpty(), "escaping the root is not a link");
    }

    @Test
    void malformedPercentEscapesAreKeptAsWrittenNotThrown() {
        assertEquals(List.of(new Link("docs/100%.md", "50%-off"), new Link("docs/a b.md", "")),
                MarkdownLinks.extract("[x](100%.md#50%-off) [y](a%20b.md)", "docs/page.md"));
        assertEquals("50%-off", MarkdownLinks.anchorKey("50%-off"));
    }

    @Test
    void anchorsAreTheSlugsStaticSiteGeneratorsGiveHeadings() {
        assertEquals("the-lockfile", MarkdownLinks.slug("The lockfile"));
        assertEquals("uvlock", MarkdownLinks.slug("`uv.lock`"));
        assertEquals("python-version-files", MarkdownLinks.slug("Python version files"));
        assertEquals("cafe-creme", MarkdownLinks.slug("Café — crème"));
        assertEquals("uv_cache_dir", MarkdownLinks.slug("`UV_CACHE_DIR`"), "underscores inside a word are kept");
        assertEquals("emphasis-here", MarkdownLinks.slug("_Emphasis_ here"), "emphasis underscores are not");
    }

    private static Chunk md(String doc, int ordinal, String section, String body) {
        return new Chunk(doc + "#" + ordinal, doc, ordinal, section + "\n\n" + body, Map.of(MarkdownChunker.SECTION, section));
    }

    @Test
    void anAnchorLandsOnItsSectionAndAPlainLinkOnTheBestCandidateOrFirstChunk() {
        Map<String, List<Chunk>> docs = Map.of(
                "a.md", List.of(md("a.md", 0, "A", "see [b](b.md#the-lockfile) and [c](c.md) and [a](a.md) and [x](x.md)")),
                "b.md", List.of(md("b.md", 0, "B", "intro"), md("b.md", 1, "B > The lockfile", "details")),
                "c.md", List.of(md("c.md", 0, "C", "intro"), md("c.md", 1, "C > More", "more")));
        LinkFollower follower = new LinkFollower(
                ids -> Map.of("a.md#0", MarkdownLinks.extract(docs.get("a.md").get(0).text(), "a.md")),
                id -> docs.getOrDefault(id, List.of()));
        List<Hit> candidates = List.of(new Hit(docs.get("a.md").get(0), 1, Map.of()), new Hit(docs.get("c.md").get(1), 0.5, Map.of()));

        List<Hit> linked = follower.follow(candidates, 10);

        // b's anchored section; c's best candidate chunk; no self-link back to a; x is not indexed.
        assertEquals(List.of("b.md#1", "c.md#1"), linked.stream().map(h -> h.chunk().id()).toList());
    }

    @Test
    void anchorsMatchWhateverHyphensAGeneratorPutAtTheEnds() {
        Map<String, List<Chunk>> docs = Map.of(
                "a.md", List.of(md("a.md", 0, "A", "[mkdocs](cli.md#-locked) [github](cli.md#--locked)")),
                "cli.md", List.of(md("cli.md", 0, "CLI", "intro"), md("cli.md", 1, "CLI > `--locked`", "fail if stale")));
        LinkFollower follower = new LinkFollower(
                ids -> Map.of("a.md#0", MarkdownLinks.extract(docs.get("a.md").get(0).text(), "a.md")),
                id -> docs.getOrDefault(id, List.of()));
        List<Hit> linked = follower.follow(List.of(new Hit(docs.get("a.md").get(0), 1, Map.of())), 10);
        assertEquals(List.of("cli.md#1"), linked.stream().map(h -> h.chunk().id()).toList());
    }

    @Test
    void aPageDeletedWhileFollowingIsSkippedNotACrash() {
        Chunk source = md("a.md", 0, "A", "see [b](b.md)");
        int[] reads = {0};
        // The first read finds b.md, any later read sees it deleted: one read must decide.
        LinkFollower follower = new LinkFollower(
                ids -> Map.of("a.md#0", MarkdownLinks.extract(source.text(), "a.md")),
                id -> id.equals("b.md") && reads[0]++ == 0 ? List.of(md("b.md", 0, "B", "x")) : List.of());
        assertEquals(List.of("b.md#0"),
                follower.follow(List.of(new Hit(source, 1, Map.of())), 10).stream().map(h -> h.chunk().id()).toList());
        reads[0] = 1;   // now deleted before the first read
        assertTrue(follower.follow(List.of(new Hit(source, 1, Map.of())), 10).isEmpty());
    }

    @Test
    void aLinkCannotBringInAPageTheFiltersExclude() {
        try (Needle n = Needle.builder().chunker(new FormatAwareChunker()).build()) {
            n.indexAll(List.of(
                    new Document("en.md", "# Guide\n\nLock with uv; see [German](de.md).", Map.of("format", "markdown", "lang", "en")),
                    new Document("de.md", "# Anleitung\n\nSperren mit uv.", Map.of("format", "markdown", "lang", "de"))));
            SearchResult r = n.search(SearchRequest.of("lock with uv").withMode(SearchMode.LEXICAL)
                    .withFilters(Map.of("lang", "en")).withFollowLinks(true));
            assertTrue(r.hits().stream().allMatch(h -> h.chunk().docId().equals("en.md")), r.hits().toString());
        }
    }

    @Test
    void customRrfWeightsKeepTheLinksWeightUnlessTheyNameIt() {
        dev.needle.core.fusion.ReciprocalRankFusion rrf = new dev.needle.core.fusion.ReciprocalRankFusion(60, Map.of("semantic", 2.0));
        Chunk c = md("a.md", 0, "A", "x");
        double linksOnly = rrf.fuse(Map.of("links", List.of(new Hit(c, 1, Map.of()))), 1).get(0).score();
        assertEquals(0.25 / 61, linksOnly, 1e-12);
        double overridden = new dev.needle.core.fusion.ReciprocalRankFusion(60, Map.of("links", 1.0))
                .fuse(Map.of("links", List.of(new Hit(c, 1, Map.of()))), 1).get(0).score();
        assertEquals(1.0 / 61, overridden, 1e-12);
    }

    @Test
    void manyLinkedSectionsDoNotMakeAGroupedSearchFetchDeeper() {
        int[] fuses = {0};
        dev.needle.core.fusion.ReciprocalRankFusion rrf = new dev.needle.core.fusion.ReciprocalRankFusion();
        dev.needle.api.spi.Fuser counting = (lists, limit) -> {
            fuses[0]++;
            return rrf.fuse(lists, limit);
        };
        // One matching page links to 60 sections of another: the links list is longer than the retrievers'
        // pool (50), yet grouped by page there are only two documents, fewer than the 10 asked for.
        StringBuilder hub = new StringBuilder("# Hub\n\n");
        StringBuilder target = new StringBuilder("# Target\n\n");
        for (int i = 0; i < 60; i++) {
            hub.append("[alpha ").append(i).append("](target.md#s").append(i).append(")\n");
            target.append("## S").append(i).append("\n\n").append("zzz ".repeat(300)).append("\n\n");   // a chunk each
        }
        try (Needle n = Needle.builder().chunker(new MarkdownChunker(new dev.needle.core.chunk.RecursiveChunker(2000, 0)))
                .fuser(counting).build()) {
            n.indexAll(List.of(new Document("hub.md", hub.toString(), Map.of("format", "markdown")),
                    new Document("target.md", target.toString(), Map.of("format", "markdown"))));
            fuses[0] = 0;
            SearchResult r = n.search(SearchRequest.of("alpha").withMode(SearchMode.LEXICAL).withTopK(10)
                    .withGroupByDocument(true).withFollowLinks(true));
            assertEquals(2, r.hits().size());
            assertTrue(r.hits().stream().anyMatch(h -> h.stageRanks().containsKey("links")), r.hits().toString());
            // One round: fused once, then again with the links list. The lexical list (fewer than 50 chunks)
            // had nothing more to give, so the long links list must not cause a second round.
            assertEquals(2, fuses[0]);
        }
    }

    @Test
    void searchFollowsLinksAndAnOldIndexRefusesTo(@TempDir Path dir) {
        try (Needle n = Needle.builder().chunker(new FormatAwareChunker()).build()) {
            n.indexAll(List.of(
                    new Document("guide.md", "# Guide\n\nLock with uv. Details in [the lockfile](ref/lock.md#format).", Map.of("format", "markdown")),
                    new Document("ref/lock.md", "# Lock\n\n## Format\n\nThe file is TOML.", Map.of("format", "markdown"))));
            SearchRequest req = SearchRequest.of("lock with uv").withMode(SearchMode.LEXICAL).withFollowLinks(true);
            SearchResult r = n.search(req);
            assertTrue(r.hits().stream().anyMatch(h -> h.stageRanks().containsKey("links")
                    && h.chunk().text().contains("TOML")), r.hits().toString());
            assertTrue(r.trace().stages().stream().anyMatch(s -> s.name().equals("links")));
        }

        // An index as an older release wrote it: the vector size recorded, no link data.
        try (var fs = org.apache.lucene.store.FSDirectory.open(dir);
                var w = new org.apache.lucene.index.IndexWriter(fs, new org.apache.lucene.index.IndexWriterConfig())) {
            w.setLiveCommitData(Map.of("needle.vectorDims", "0").entrySet());
            w.commit();
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
        try (Needle n = Needle.builder().indexDir(dir).readOnly(true).build()) {
            IllegalStateException e = assertThrows(IllegalStateException.class,
                    () -> n.search(SearchRequest.of("x").withMode(SearchMode.LEXICAL).withFollowLinks(true)));
            assertTrue(e.getMessage().contains("Re-index"), e.getMessage());
            assertFalse(n.search(SearchRequest.of("x").withMode(SearchMode.LEXICAL)).hits().size() > 0,
                    "without links the old index still searches");
        }
    }
}
