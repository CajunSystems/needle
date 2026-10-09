package dev.needle.core.chunk;

import dev.needle.api.model.Chunk;
import dev.needle.api.model.Document;
import dev.needle.api.spi.Chunker;
import java.util.List;
import java.util.Objects;

/**
 * Chooses a chunker per document from its {@value #FORMAT} metadata: {@link MarkdownChunker} for
 * {@code markdown} (which {@code FileSystemSource} also sets for HTML, after converting it), the fallback
 * for everything else. Lets one index mix structured and plain documents.
 */
public final class FormatAwareChunker implements Chunker {

    /** Metadata key naming the format of a document's text, e.g. {@code markdown}. */
    public static final String FORMAT = "format";

    public static final String MARKDOWN = "markdown";

    private final Chunker markdown;
    private final Chunker fallback;

    /** Markdown structure-aware, everything else recursive, both at the default sizes. */
    public FormatAwareChunker() {
        this(new RecursiveChunker());
    }

    /** Both chunkers share {@code recursive}'s size limits. */
    public FormatAwareChunker(RecursiveChunker recursive) {
        this(new MarkdownChunker(recursive), recursive);
    }

    public FormatAwareChunker(Chunker markdown, Chunker fallback) {
        this.markdown = Objects.requireNonNull(markdown, "markdown");
        this.fallback = Objects.requireNonNull(fallback, "fallback");
    }

    @Override
    public List<Chunk> chunk(Document document) {
        return MARKDOWN.equals(document.metadata().get(FORMAT))
                ? markdown.chunk(document)
                : fallback.chunk(document);
    }
}
