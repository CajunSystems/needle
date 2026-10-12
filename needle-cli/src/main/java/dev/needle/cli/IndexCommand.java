package dev.needle.cli;

import dev.needle.api.model.Document;
import dev.needle.api.spi.Chunker;
import dev.needle.api.spi.Embedder;
import dev.needle.core.Needle;
import dev.needle.core.chunk.FormatAwareChunker;
import dev.needle.core.chunk.MarkdownChunker;
import dev.needle.core.chunk.RecursiveChunker;
import dev.needle.ingest.FileSystemSource;
import dev.needle.tika.TikaFileParser;
import dev.needle.onnx.ModelException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.stream.Stream;
import picocli.CommandLine.Command;
import picocli.CommandLine.Mixin;
import picocli.CommandLine.Option;
import picocli.CommandLine.Parameters;

@Command(name = "index", mixinStandardHelpOptions = true,
        description = "Index a directory (or single file) of documents: text, Markdown, HTML, PDF and "
                + "Office formats. Re-running updates documents by path; add --prune to also remove documents that no longer exist on disk.")
final class IndexCommand implements Callable<Integer> {

    private static final int BATCH_DOCS = 256;

    @Parameters(index = "0", description = "Directory or file to index")
    Path source;

    @Option(names = "--prune",
            description = "After indexing, delete indexed documents that were not found in this run. "
                    + "Only use with an index dedicated to this source.")
    boolean prune;

    @Option(names = "--text-only",
            description = "Only read text formats (txt, md, html, ...); skip PDF, Word, PowerPoint, Excel, "
                    + "OpenDocument, RTF and EPUB files, which are otherwise read with Apache Tika.")
    boolean textOnly;

    enum ChunkerKind { auto, markdown, recursive }

    @Option(names = "--chunker", defaultValue = "auto",
            description = "auto (split Markdown and HTML at headings, everything else recursively), markdown "
                    + "(heading-aware for every file), or recursive (size-based only). Default: ${DEFAULT-VALUE}")
    ChunkerKind chunker;

    @Mixin
    EmbedderOptions options;

    private Chunker chunker() {
        return chunker(chunker);
    }

    static Chunker chunker(ChunkerKind chunker) {
        return switch (chunker) {
            case auto -> new FormatAwareChunker();
            case markdown -> new MarkdownChunker();
            case recursive -> new RecursiveChunker();
        };
    }

    @Override
    public Integer call() throws Exception {
        // Mirrors query/eval: a bad flag or a mismatched index is a message and exit 2, not a stack trace.
        try {
            return index();
        } catch (IllegalArgumentException | IllegalStateException | ModelException e) {
            System.err.println(e.getMessage());
            return 2;
        } catch (UncheckedIOException e) {
            System.err.println("I/O error: " + e.getMessage());
            return 2;
        }
    }

    private int index() throws Exception {
        if (!Files.exists(source)) {
            System.err.println("No such path: " + source);
            return 2;
        }
        options.validate(); // a rejected flag must not leave directories behind
        if (options.indexDir.getParent() != null) {
            Files.createDirectories(options.indexDir.getParent());
        }
        Set<String> seen = new HashSet<>();
        Embedder embedder = options.build();
        try (Needle needle = Needle.builder().indexDir(options.indexDir).embedder(embedder)
                .chunker(chunker()).build();
                Stream<Document> docs = new FileSystemSource(source, FileSystemSource.DEFAULT_EXTENSIONS,
                        textOnly ? List.of() : List.of(TikaFileParser.builder().build()),
                        (file, reason) -> System.err.println("skipped (" + reason + "): " + file)).documents()) {
            if (embedder != null && embedder.fingerprint() != null && needle.semanticSearchAvailable()
                    && needle.indexedEmbedderFingerprint() == null) {
                System.err.println("warning: this index predates embedder fingerprints, so it is checked on vector "
                        + "size only; re-index into a fresh directory to have a different embedding model refused");
            }
            // Stream in batches so a large corpus is never held in memory at once.
            Iterator<Document> it = docs.iterator();
            List<Document> batch = new ArrayList<>(BATCH_DOCS);
            while (it.hasNext()) {
                Document doc = it.next();
                seen.add(doc.id());
                batch.add(doc);
                if (batch.size() == BATCH_DOCS) {
                    needle.indexAll(batch);
                    batch.clear();
                }
            }
            if (!batch.isEmpty()) {
                needle.indexAll(batch);
            }

            int pruned = 0;
            if (prune && seen.isEmpty()) {
                System.err.println("No documents found under " + source + "; skipping --prune to avoid emptying the index.");
            } else if (prune) {
                List<String> stale = needle.documentIds().stream().filter(id -> !seen.contains(id)).toList();
                needle.deleteAll(stale);
                pruned = stale.size();
            }
            System.out.printf("Indexed %d documents -> %d chunks in %s%s%n", seen.size(), needle.chunkCount(),
                    options.indexDir, prune ? " (pruned " + pruned + ")" : "");
        } finally {
            EmbedderOptions.release(embedder);
        }
        return 0;
    }
}
