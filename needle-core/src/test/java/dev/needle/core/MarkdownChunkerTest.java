package dev.needle.core;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.needle.api.model.Chunk;
import dev.needle.api.model.Document;
import dev.needle.core.chunk.FormatAwareChunker;
import dev.needle.core.chunk.MarkdownChunker;
import dev.needle.core.chunk.RecursiveChunker;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class MarkdownChunkerTest {

    private static List<Chunk> chunk(int maxChars, String markdown) {
        return new MarkdownChunker(new RecursiveChunker(maxChars, 0))
                .chunk(new Document("d", markdown, Map.of("path", "d.md")));
    }

    private static List<String> texts(List<Chunk> chunks) {
        return chunks.stream().map(Chunk::text).toList();
    }

    private static List<String> sections(List<Chunk> chunks) {
        return chunks.stream().map(c -> c.metadata().get(MarkdownChunker.SECTION)).toList();
    }

    @Test
    void aSmallDocumentStaysOneChunkWithItsSubsections() {
        List<Chunk> chunks = chunk(1000, """
                # Guide

                Intro.

                ## Install

                Run the installer.
                """);

        assertEquals(List.of("Guide\n\nIntro.\n\n## Install\n\nRun the installer."), texts(chunks));
        assertEquals("Guide", chunks.get(0).metadata().get(MarkdownChunker.SECTION));
        assertEquals("d.md", chunks.get(0).metadata().get("path"), "keeps the document's metadata");
    }

    @Test
    void splitsAtHeadingsAndPrefixesEachChunkWithItsHeadingPath() {
        String install = "Run the installer and accept the defaults. ".repeat(3).strip();
        String macos = "Drag the app to Applications. ".repeat(3).strip();
        List<Chunk> chunks = chunk(160, "# Guide\n\n## Install\n\n" + install + "\n\n### macOS\n\n" + macos + "\n");

        assertEquals(List.of("Guide > Install", "Guide > Install > macOS"), sections(chunks));
        assertEquals("Guide > Install\n\n" + install, chunks.get(0).text());
        assertEquals("Guide > Install > macOS\n\n" + macos, chunks.get(1).text());
        // "Guide" has no text of its own: it survives in its children's paths, not as an empty chunk.
    }

    @Test
    void mergesSmallSubsectionsIntoTheirParentButNotIntoASibling() {
        List<Chunk> chunks = chunk(200, """
                ## A

                a text

                ### A1

                a1 text

                ## B

                b text
                """);

        assertEquals(List.of("A\n\na text\n\n### A1\n\na1 text", "B\n\nb text"), texts(chunks));
        assertEquals(List.of("A", "B"), sections(chunks));
    }

    @Test
    void aHashLineInsideAFencedCodeBlockIsNotAHeading() {
        List<Chunk> chunks = chunk(1000, """
                ## Shell

                ```bash
                # not a heading
                echo hi
                ```
                """);

        assertEquals(1, chunks.size());
        assertEquals("Shell", chunks.get(0).metadata().get(MarkdownChunker.SECTION));
        assertTrue(chunks.get(0).text().contains("# not a heading"));
    }

    @Test
    void neverSplitsAFencedCodeBlockThatFits() {
        String code = "```java\nint a = 1;\n\nint b = 2;\n\nint c = 3;\n```";
        String prose = "Some explanation of the example that follows here. ".repeat(2).strip();
        List<Chunk> chunks = chunk(120, "## Example\n\n" + prose + "\n\n" + code + "\n");

        assertEquals(2, chunks.size());
        assertEquals("Example\n\n" + code, chunks.get(1).text(), "the blank lines inside the fence do not split it");
    }

    @Test
    void anOversizedSingleBlockFallsBackToRecursiveSplittingWithThePathOnEveryPiece() {
        String paragraph = "word ".repeat(100).strip();
        List<Chunk> chunks = chunk(120, "## Long\n\n" + paragraph + "\n");

        assertTrue(chunks.size() > 1);
        for (Chunk c : chunks) {
            assertTrue(c.text().startsWith("Long\n\n"), c.text());
            assertTrue(c.text().length() <= 120, "within the limit: " + c.text().length());
        }
    }

    @Test
    void understandsSetextHeadings() {
        List<Chunk> chunks = chunk(30, """
                Title
                =====

                Intro text here.

                Part
                ----

                Part text here.
                """);

        assertEquals(List.of("Title", "Title > Part"), sections(chunks));
    }

    @Test
    void aRuleAfterABlankLineIsNotASetextHeading() {
        List<Chunk> chunks = chunk(1000, "## A\n\ntext\n\n---\n\nmore\n");

        assertEquals(List.of("A"), sections(chunks));
        assertTrue(chunks.get(0).text().contains("---"));
    }

    @Test
    void dropsYamlFrontMatter() {
        List<Chunk> chunks = chunk(1000, "---\ntitle: Hello\ntags: [a]\n---\n# Hello\n\nBody.\n");

        assertEquals(List.of("Hello\n\nBody."), texts(chunks));
    }

    @Test
    void textBeforeTheFirstHeadingHasNoPath() {
        List<Chunk> chunks = chunk(30, "Preamble text.\n\n## A\n\nSection text here.\n");

        assertEquals("Preamble text.", chunks.get(0).text());
        assertFalse(chunks.get(0).metadata().containsKey(MarkdownChunker.SECTION));
    }

    @Test
    void aDocumentWithoutHeadingsBehavesLikeRecursiveChunking() {
        String text = "alpha ".repeat(30).strip() + "\n\n" + "beta ".repeat(30).strip();
        Document doc = new Document("d", text);

        assertEquals(texts(new RecursiveChunker(200, 0).chunk(doc)),
                texts(new MarkdownChunker(new RecursiveChunker(200, 0)).chunk(doc)));
    }

    @Test
    void closingHashesAndTrailingSpacesAreNotPartOfTheTitle() {
        List<Chunk> chunks = chunk(1000, "## Install ##  \n\ntext\n");

        assertEquals(List.of("Install"), sections(chunks));
    }

    @Test
    void formatAwareChunkerUsesMarkdownOnlyForMarkdownDocuments() {
        FormatAwareChunker chunker = new FormatAwareChunker(new RecursiveChunker(1000, 0));
        String text = "## A\n\ntext";

        Chunk md = chunker.chunk(new Document("a.md", text, Map.of(FormatAwareChunker.FORMAT, "markdown"))).get(0);
        Chunk plain = chunker.chunk(new Document("a.txt", text)).get(0);

        assertEquals("A\n\ntext", md.text());
        assertEquals(text, plain.text());
    }

    @Test
    void aHugeHeadingCannotShrinkTheBodyBudget() {
        // Reproduces a review finding: a 1,500-character heading used to leave a budget of 1 character,
        // turning a 3,150-character body into 2,700 chunks.
        String heading = "h".repeat(1500);
        String body = "word ".repeat(630).strip();
        List<Chunk> chunks = new MarkdownChunker().chunk(new Document("d", "# " + heading + "\n\n" + body));

        assertTrue(chunks.size() <= 6, "chunks: " + chunks.size());
        for (Chunk c : chunks) {
            assertTrue(c.text().length() <= 1000, "within the limit: " + c.text().length());
            assertTrue(c.text().startsWith("\u2026"), "the cut path is marked");
        }
        assertEquals(heading, chunks.get(0).metadata().get(MarkdownChunker.SECTION), "metadata keeps it whole");
    }

    @Test
    void keepsTextBetweenRulesThatIsNotYaml() {
        List<Chunk> chunks = chunk(1000, "---\n\n# Overview\n\nThe overview text.\n\n---\n\n# Next\n\nmore");
        assertTrue(chunks.stream().anyMatch(c -> c.text().contains("The overview text.")), texts(chunks).toString());

        chunks = chunk(1000, "---\nIntro text that matters\n---\n# Title\nbody here");
        assertTrue(chunks.stream().anyMatch(c -> c.text().contains("Intro text that matters")), texts(chunks).toString());
    }

    @Test
    void stripsFrontMatterWithNestedValuesAndComments() {
        List<Chunk> chunks = chunk(1000, "---\n# a comment\ntitle: Hi\ntags:\n  - a\n  - b\n---\n# Hi\n\nBody.\n");

        assertEquals(List.of("Hi\n\nBody."), texts(chunks));
    }

    @Test
    void anEmptyHeadingAfterAFullSectionIsStillIndexed() {
        String full = "x ".repeat(492).strip(); // 991 characters with its path: "### Deprecated" no longer fits
        List<Chunk> chunks = chunk(1000, "## Parent\n\n" + full + "\n\n### Deprecated\n");

        assertEquals(2, chunks.size(), "the parent was full, so the heading was not absorbed");
        assertEquals("Parent > Deprecated", chunks.get(1).text());
    }
}
