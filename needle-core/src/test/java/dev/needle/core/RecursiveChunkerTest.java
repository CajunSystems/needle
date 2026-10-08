package dev.needle.core;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.needle.api.model.Chunk;
import dev.needle.api.model.Document;
import dev.needle.core.chunk.RecursiveChunker;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class RecursiveChunkerTest {

    @Test
    void shortDocumentIsOneChunkWithInheritedMetadata() {
        List<Chunk> chunks = new RecursiveChunker(100, 10)
                .chunk(new Document("d", "hello world", Map.of("k", "v")));
        assertEquals(1, chunks.size());
        assertEquals("d#0", chunks.get(0).id());
        assertEquals("v", chunks.get(0).metadata().get("k"));
    }

    @Test
    void respectsMaxSizeAndPrefersParagraphBoundaries() {
        String p1 = "alpha ".repeat(20).strip();
        String p2 = "beta ".repeat(20).strip();
        List<Chunk> chunks = new RecursiveChunker(130, 0).chunk(new Document("d", p1 + "\n\n" + p2));
        assertEquals(List.of(p1, p2), chunks.stream().map(Chunk::text).toList());
    }

    @Test
    void overlapCarriesTrailingContext() {
        String text = "one two three four five six seven eight nine ten eleven twelve";
        List<Chunk> chunks = new RecursiveChunker(30, 12).chunk(new Document("d", text));
        assertTrue(chunks.size() > 2);
        for (int i = 1; i < chunks.size(); i++) {
            String prevLastWord = lastWord(chunks.get(i - 1).text());
            assertTrue(chunks.get(i).text().contains(prevLastWord), "no overlap at chunk " + i);
        }
        chunks.forEach(c -> assertTrue(c.text().length() <= 30, c.text()));
    }

    @Test
    void hardSplitsTextWithoutSeparators() {
        List<Chunk> chunks = new RecursiveChunker(10, 0).chunk(new Document("d", "x".repeat(25)));
        assertEquals(List.of(10, 10, 5), chunks.stream().map(c -> c.text().length()).toList());
    }

    @Test
    void blankDocumentYieldsNoChunks() {
        assertTrue(new RecursiveChunker().chunk(new Document("d", "  \n ")).isEmpty());
    }

    private static String lastWord(String s) {
        return s.substring(s.lastIndexOf(' ') + 1);
    }
}
