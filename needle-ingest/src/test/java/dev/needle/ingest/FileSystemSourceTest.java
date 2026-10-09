package dev.needle.ingest;

import static org.junit.jupiter.api.Assertions.assertEquals;

import dev.needle.api.model.Document;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class FileSystemSourceTest {

    @Test
    void readsTextFilesRecursivelyWithRelativeIds(@TempDir Path root) throws Exception {
        Files.writeString(root.resolve("a.md"), "# A");
        Files.createDirectories(root.resolve("sub"));
        Files.writeString(root.resolve("sub/b.txt"), "bee");
        Files.writeString(root.resolve("ignored.bin"), "nope");

        try (Stream<Document> docs = new FileSystemSource(root).documents()) {
            List<Document> list = docs.toList();
            assertEquals(Set.of("a.md", "sub/b.txt"), list.stream().map(Document::id).collect(Collectors.toSet()));
            Document b = list.stream().filter(d -> d.id().equals("sub/b.txt")).findFirst().orElseThrow();
            assertEquals("bee", b.text());
            assertEquals("b.txt", b.metadata().get("filename"));
        }
    }

    @Test
    void skipsInvalidUtf8AndReportsIt(@TempDir Path root) throws Exception {
        Files.write(root.resolve("bad.txt"), new byte[] {(byte) 0xC3, (byte) 0x28});
        Files.writeString(root.resolve("ok.txt"), "fine");
        List<Path> skipped = new ArrayList<>();

        try (Stream<Document> docs =
                new FileSystemSource(root, FileSystemSource.DEFAULT_EXTENSIONS, skipped::add).documents()) {
            assertEquals(List.of("ok.txt"), docs.map(Document::id).toList());
        }
        assertEquals(List.of(root.resolve("bad.txt")), skipped);
    }

    @Test
    void acceptsASingleFile(@TempDir Path root) throws Exception {
        Path f = Files.writeString(root.resolve("note.txt"), "solo");
        try (Stream<Document> docs = new FileSystemSource(f).documents()) {
            assertEquals(List.of("note.txt"), docs.map(Document::id).toList());
        }
    }

    @Test
    void aFileNamedExplicitlyIsReadWhateverItsExtension(@TempDir Path root) throws Exception {
        Path f = Files.writeString(root.resolve("notes.org"), "* heading");
        try (Stream<Document> docs = new FileSystemSource(f).documents()) {
            assertEquals(List.of("notes.org"), docs.map(Document::id).toList());
        }
        // ...but inside a directory the extension filter still applies.
        try (Stream<Document> docs = new FileSystemSource(root).documents()) {
            assertEquals(List.of(), docs.toList());
        }
    }

    @Test
    void convertsHtmlToMarkdownAndTagsStructuredFormats(@TempDir Path root) throws Exception {
        Files.writeString(root.resolve("page.html"),
                "<html><head><title>Keys</title></head><body><h1>Rotate</h1><p>Use the console.</p></body></html>");
        Files.writeString(root.resolve("notes.md"), "# Notes");
        Files.writeString(root.resolve("plain.txt"), "plain");

        try (Stream<Document> docs = new FileSystemSource(root).documents()) {
            List<Document> list = docs.toList();
            Document html = list.stream().filter(d -> d.id().equals("page.html")).findFirst().orElseThrow();
            assertEquals("# Rotate\n\nUse the console.", html.text());
            assertEquals("Keys", html.metadata().get("title"));
            assertEquals("markdown", html.metadata().get(FileSystemSource.FORMAT));
            Document md = list.stream().filter(d -> d.id().equals("notes.md")).findFirst().orElseThrow();
            assertEquals("markdown", md.metadata().get(FileSystemSource.FORMAT));
            Document txt = list.stream().filter(d -> d.id().equals("plain.txt")).findFirst().orElseThrow();
            assertEquals(null, txt.metadata().get(FileSystemSource.FORMAT));
        }
    }

    @Test
    void routesParserExtensionsToTheirParserAndReportsWhatItCannotRead(@TempDir Path root) throws Exception {
        Files.writeString(root.resolve("good.fake"), "ignored");
        Files.writeString(root.resolve("bad.fake"), "ignored");
        Files.writeString(root.resolve("note.txt"), "text");
        FileParser fake = new FileParser() {
            @Override
            public Set<String> extensions() {
                return Set.of("fake");
            }

            @Override
            public Parsed parse(Path file) {
                if (file.getFileName().toString().startsWith("bad")) {
                    throw new UnreadableFileException("encrypted", null);
                }
                return new Parsed("# Parsed", java.util.Map.of("format", "markdown", "path", "spoofed"));
            }
        };
        List<String> skipped = new ArrayList<>();

        try (Stream<Document> docs = new FileSystemSource(root, FileSystemSource.DEFAULT_EXTENSIONS, List.of(fake),
                (file, reason) -> skipped.add(file.getFileName() + ": " + reason)).documents()) {
            List<Document> list = docs.toList();
            assertEquals(Set.of("good.fake", "note.txt"), list.stream().map(Document::id).collect(Collectors.toSet()));
            Document good = list.stream().filter(d -> d.id().equals("good.fake")).findFirst().orElseThrow();
            assertEquals("# Parsed", good.text());
            assertEquals("markdown", good.metadata().get(FileSystemSource.FORMAT));
            assertEquals("good.fake", good.metadata().get("path"), "a parser cannot override the path");
        }
        assertEquals(List.of("bad.fake: encrypted"), skipped);
    }
}
