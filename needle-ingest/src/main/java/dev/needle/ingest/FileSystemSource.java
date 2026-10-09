package dev.needle.ingest;

import dev.needle.api.model.Document;
import dev.needle.api.spi.DocumentSource;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.MalformedInputException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.function.Consumer;
import java.util.stream.Stream;

/**
 * Reads text files under a directory (or a single file). The document id is the path relative
 * to the root, so re-running over the same tree updates documents instead of duplicating them.
 * A single file named as the root is always read, whatever its extension.
 * Files that are not valid UTF-8 are skipped and reported to {@code onSkip}. HTML is converted to
 * Markdown-structured text (see {@link HtmlToMarkdown}), its {@code <title>} kept as {@code title} metadata.
 */
public final class FileSystemSource implements DocumentSource {

    public static final Set<String> DEFAULT_EXTENSIONS =
            Set.of("txt", "md", "markdown", "rst", "adoc", "html", "htm", "csv", "json", "yaml", "yml", "xml");

    /**
     * Metadata key naming the format of a document's text. Markdown files and HTML (converted to Markdown
     * on read) get {@code markdown}, which selects heading-aware chunking in {@code FormatAwareChunker}.
     */
    public static final String FORMAT = "format";

    private static final Set<String> MARKDOWN = Set.of("md", "markdown");
    private static final Set<String> HTML = Set.of("html", "htm");

    private final Path root;
    private final Set<String> extensions;
    private final Consumer<Path> onSkip;
    private final boolean singleFile;
    private final Path base;

    public FileSystemSource(Path root) {
        this(root, DEFAULT_EXTENSIONS, p -> {});
    }

    public FileSystemSource(Path root, Set<String> extensions, Consumer<Path> onSkip) {
        this.root = root;
        this.extensions = extensions;
        this.onSkip = onSkip;
        this.singleFile = Files.isRegularFile(root);
        Path parent = root.getParent();
        this.base = singleFile ? (parent == null ? Path.of("") : parent) : root;
    }

    @Override
    public Stream<Document> documents() {
        try {
            Stream<Path> files = Files.walk(root).filter(Files::isRegularFile).filter(this::accepts).sorted();
            return files.flatMap(this::read).onClose(files::close);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private boolean accepts(Path p) {
        if (singleFile) {
            return true; // a file named explicitly is indexed whatever its extension
        }
        return extensions.contains(extension(p));
    }

    private static String extension(Path p) {
        String name = p.getFileName().toString();
        int dot = name.lastIndexOf('.');
        return dot > 0 ? name.substring(dot + 1).toLowerCase(Locale.ROOT) : "";
    }

    private Stream<Document> read(Path file) {
        try {
            String text = Files.readString(file);
            String id = base.relativize(file).toString().replace('\\', '/');
            Map<String, String> metadata = new HashMap<>();
            metadata.put("path", id);
            metadata.put("filename", file.getFileName().toString());
            String ext = extension(file);
            if (HTML.contains(ext)) {
                HtmlToMarkdown.Result html = HtmlToMarkdown.convert(text);
                text = html.markdown();
                if (!html.title().isEmpty()) {
                    metadata.put("title", html.title());
                }
            }
            if (MARKDOWN.contains(ext) || HTML.contains(ext)) {
                metadata.put(FORMAT, "markdown");
            }
            return Stream.of(new Document(id, text, metadata));
        } catch (MalformedInputException e) {
            onSkip.accept(file);
            return Stream.empty();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
