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
import java.util.List;
import java.util.function.BiConsumer;
import java.util.function.Consumer;
import java.util.stream.Stream;

/**
 * Reads text files under a directory (or a single file). The document id is the path relative
 * to the root, so re-running over the same tree updates documents instead of duplicating them.
 * A single file named as the root is always read, whatever its extension.
 * Other formats (PDF, Office, ...) are read by {@link FileParser}s, such as {@code TikaFileParser}.
 * Files that are not valid UTF-8, or that a parser cannot read, are skipped and reported to {@code onSkip}. HTML is converted to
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
    private final BiConsumer<Path, String> onSkip;
    private final Map<String, FileParser> parsers = new HashMap<>();
    private final boolean singleFile;
    private final Path base;

    public FileSystemSource(Path root) {
        this(root, DEFAULT_EXTENSIONS, p -> {});
    }

    /** @param onSkip called with each file that is skipped because it is not valid UTF-8 */
    public FileSystemSource(Path root, Set<String> extensions, Consumer<Path> onSkip) {
        this(root, extensions, List.of(), (file, reason) -> onSkip.accept(file));
    }

    /**
     * @param parsers read the files with their extensions (in addition to {@code extensions}), e.g. PDF
     *                and Office documents; a later parser wins an extension both claim
     * @param onSkip  called with each file that is skipped and why (not UTF-8, or a parser could not
     *                read it)
     */
    public FileSystemSource(Path root, Set<String> extensions, List<FileParser> parsers,
            BiConsumer<Path, String> onSkip) {
        this.root = root;
        this.extensions = extensions;
        this.onSkip = onSkip;
        for (FileParser parser : parsers) {
            for (String ext : parser.extensions()) {
                this.parsers.put(ext.toLowerCase(Locale.ROOT), parser);
            }
        }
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
        String ext = extension(p);
        return extensions.contains(ext) || parsers.containsKey(ext);
    }

    private static String extension(Path p) {
        String name = p.getFileName().toString();
        int dot = name.lastIndexOf('.');
        return dot > 0 ? name.substring(dot + 1).toLowerCase(Locale.ROOT) : "";
    }

    private Stream<Document> read(Path file) {
        String id = base.relativize(file).toString().replace('\\', '/');
        Map<String, String> metadata = new HashMap<>();
        String ext = extension(file);
        FileParser parser = parsers.get(ext);
        if (parser != null) {
            FileParser.Parsed parsed;
            try {
                parsed = parser.parse(file);
            } catch (FileParser.UnreadableFileException e) {
                onSkip.accept(file, e.getMessage());
                return Stream.empty();
            }
            metadata.putAll(parsed.metadata());
            metadata.put("path", id);
            metadata.put("filename", file.getFileName().toString());
            return Stream.of(new Document(id, parsed.text(), metadata));
        }
        try {
            String text = Files.readString(file);
            metadata.put("path", id);
            metadata.put("filename", file.getFileName().toString());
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
            onSkip.accept(file, "not UTF-8");
            return Stream.empty();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
