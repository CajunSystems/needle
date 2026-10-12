package dev.needle.core;

import static org.junit.jupiter.api.Assertions.assertEquals;

import dev.needle.api.model.Chunk;
import dev.needle.api.model.Hit;
import dev.needle.api.model.HitContext;
import dev.needle.core.chunk.MarkdownChunker;
import dev.needle.core.context.ContextExpander;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class ContextExpanderTest {

    private static Chunk md(int ordinal, String section, String body) {
        return new Chunk("d#" + ordinal, "d", ordinal, section + "\n\n" + body, Map.of(MarkdownChunker.SECTION, section));
    }

    private static Chunk plain(int ordinal, String text) {
        return new Chunk("d#" + ordinal, "d", ordinal, text, Map.of());
    }

    private static String expand(List<Chunk> doc, int hit, HitContext context) {
        List<Hit> out = new ContextExpander(id -> doc).expand(List.of(new Hit(doc.get(hit), 1, Map.of())), context);
        return out.get(0).context();
    }

    @Test
    void neighboursJoinInOrderAndDropARepeatedHeadingPath() {
        List<Chunk> doc = List.of(md(0, "A", "zero"), md(1, "A > B", "one"), md(2, "A > B", "two"), md(3, "C", "three"));
        assertEquals("A > B\n\none\n\ntwo\n\nC\n\nthree", expand(doc, 2, HitContext.neighbours(1)));
    }

    @Test
    void sectionStaysInsideTheHeadingAndItsSubsections() {
        List<Chunk> doc = List.of(md(0, "A", "zero"), md(1, "A > B", "one"), md(2, "A > B > C", "two"),
                md(3, "A > B", "three"), md(4, "A > D", "four"));
        assertEquals("A > B\n\none\n\nA > B > C\n\ntwo\n\nA > B\n\nthree", expand(doc, 1, HitContext.section()));
    }

    @Test
    void theBudgetIsFilledNearestFirstAndTheChunkAlwaysStays() {
        List<Chunk> doc = new ArrayList<>();
        for (int i = 0; i < 5; i++) {
            doc.add(plain(i, "chunk" + i));              // 6 characters each
        }
        // Each piece costs 6 characters plus a 2-character separator, and the bound is on the result.
        assertEquals("chunk1\n\nchunk2\n\nchunk3", expand(doc, 2, HitContext.neighbours(2).withMaxChars(22)));
        assertEquals("chunk1\n\nchunk2", expand(doc, 2, HitContext.neighbours(2).withMaxChars(21)));
        assertEquals("chunk2", expand(doc, 2, HitContext.neighbours(2).withMaxChars(1)));
    }

    @Test
    void theOverlapARecursiveChunkerLeavesIsNotRepeated() {
        String shared = "this sentence ends one chunk and starts the next";
        List<Chunk> doc = List.of(plain(0, "first part. " + shared), plain(1, shared + " second part."));
        assertEquals("first part. " + shared + " second part.", expand(doc, 0, HitContext.neighbours(1)));
    }

    @Test
    void plainTextFallsBackToNeighboursInSectionMode() {
        List<Chunk> doc = List.of(plain(0, "zero"), plain(1, "one"), plain(2, "two"));
        assertEquals("zero\n\none\n\ntwo", expand(doc, 1, HitContext.section()));
    }

    @Test
    void aChunkReindexedSinceRankingGetsNoContext() {
        List<Chunk> now = List.of(plain(0, "zero"), plain(1, "edited one"), plain(2, "two"));
        Chunk ranked = plain(1, "one");                   // same id, the text it had when it was ranked
        List<Hit> out = new ContextExpander(id -> now).expand(List.of(new Hit(ranked, 1, Map.of())), HitContext.neighbours(1));
        assertEquals("one", out.get(0).text());
    }

    @Test
    void noContextLeavesHitsUntouched() {
        List<Chunk> doc = List.of(plain(0, "zero"));
        assertEquals(null, expand(doc, 0, HitContext.NONE));
    }
}
