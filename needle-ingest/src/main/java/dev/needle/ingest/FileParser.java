package dev.needle.ingest;

import java.nio.file.Path;
import java.util.Map;
import java.util.Set;

/**
 * Reads files that are not plain text (PDF, Office documents, ...) for {@link FileSystemSource}.
 * Implementations must be thread-safe.
 */
public interface FileParser {

    /** Lower-case file extensions this parser reads, without the dot, e.g. {@code pdf}. */
    Set<String> extensions();

    /**
     * Extracts the text of one file.
     *
     * @throws UnreadableFileException if the file cannot be parsed (corrupt, encrypted, too slow); the
     *                                 source skips it and reports the reason rather than failing the run
     */
    Parsed parse(Path file);

    /**
     * @param text     the extracted text; Markdown-structured if {@code metadata} says
     *                 {@code format=markdown}, so headings drive chunking
     * @param metadata added to the document's metadata (title, author, content type, ...)
     */
    record Parsed(String text, Map<String, String> metadata) {

        public Parsed {
            metadata = metadata == null ? Map.of() : Map.copyOf(metadata);
        }
    }

    /** A file that a parser could not read; the message says why, for the user. */
    final class UnreadableFileException extends RuntimeException {

        public UnreadableFileException(String message, Throwable cause) {
            super(message, cause);
        }
    }
}
