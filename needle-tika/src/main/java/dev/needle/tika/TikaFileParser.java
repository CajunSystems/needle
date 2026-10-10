package dev.needle.tika;

import dev.needle.ingest.FileParser;
import dev.needle.ingest.HtmlToMarkdown;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicInteger;
import org.apache.tika.config.ServiceLoader;
import org.apache.tika.exception.EncryptedDocumentException;
import org.apache.tika.exception.WriteLimitReachedException;
import org.apache.tika.extractor.EmbeddedDocumentExtractor;
import org.apache.tika.io.TikaInputStream;
import org.apache.tika.metadata.Metadata;
import org.apache.tika.metadata.TikaCoreProperties;
import org.apache.tika.mime.MediaTypeRegistry;
import org.apache.tika.parser.AutoDetectParser;
import org.apache.tika.parser.DefaultParser;
import org.apache.tika.parser.ParseContext;
import org.apache.tika.parser.Parser;
import org.apache.tika.parser.external.CompositeExternalParser;
import org.apache.tika.parser.ocr.TesseractOCRParser;
import org.apache.tika.parser.pdf.PDFParserConfig;
import org.apache.tika.sax.ToXMLContentHandler;
import org.apache.tika.sax.WriteOutContentHandler;
import org.xml.sax.ContentHandler;

/**
 * Reads PDF, Office (Word, PowerPoint, Excel), OpenDocument, RTF and EPUB files with Apache Tika.
 *
 * <p>Tika's XHTML output is converted to Markdown by {@link HtmlToMarkdown}, so Word heading styles become
 * {@code #} headings and the heading-aware chunker applies to these files as it does to Markdown and HTML.
 * PDFs rarely carry heading structure and are chunked by size.
 *
 * <p>Indexing a directory means parsing files nobody has vetted, so this parser is conservative:
 * <ul>
 *   <li>Nothing runs outside the JVM: Tesseract OCR and Tika's external-command parsers are excluded,
 *       even if those programs are installed. A scanned PDF therefore has no text and is skipped.</li>
 *   <li>Attachments and embedded files (a spreadsheet inside a slide, files in an e-mail) are not
 *       parsed, only the document itself.</li>
 *   <li>Files above {@link Builder#maxFileBytes} are skipped, text beyond {@link Builder#maxChars} is
 *       cut (and the document marked {@code truncated=true}), and a parse that takes longer than
 *       {@link Builder#timeout} is abandoned.</li>
 * </ul>
 * Each of these, like a corrupt or encrypted file, is reported as an {@link UnreadableFileException},
 * which {@code FileSystemSource} turns into a skipped file with a reason. A timed-out parse cannot always
 * be stopped (Tika parsers do not all respond to interruption); it then finishes on a daemon thread and
 * its result is discarded. Once more than {@value #MAX_ABANDONED} such parses are still running, parsing
 * fails with an {@link IllegalStateException} instead, as it does when the calling thread is interrupted or
 * the JVM cannot load a parser class: those are not problems with one file. Isolating parsing in a separate
 * process is the remedy if that matters.
 *
 * <p>Thread-safe.
 */
public final class TikaFileParser implements FileParser {

    /** Extensions read by default. Archives and e-mail are left out: their content is attachments. */
    public static final Set<String> DEFAULT_EXTENSIONS = Set.of(
            "pdf", "docx", "doc", "pptx", "ppt", "xlsx", "xls", "odt", "odp", "ods", "rtf", "epub");

    /** Timed-out parses still running before the run is stopped. */
    static final int MAX_ABANDONED = 4;

    private static final int PENDING = 0;
    private static final int RUNNING = 1;
    private static final int DONE = 2;
    private static final int ABANDONED = 3;

    private volatile Parser parser;
    private final Set<String> extensions;
    private final Duration timeout;
    private final int maxChars;
    private final long maxFileBytes;
    private final AtomicInteger abandoned = new AtomicInteger();
    private final ExecutorService executor = Executors.newCachedThreadPool(r -> {
        Thread t = new Thread(r, "needle-tika");
        t.setDaemon(true); // an abandoned parse must not keep the JVM alive
        return t;
    });

    private TikaFileParser(Builder b) {
        this.extensions = Set.copyOf(b.extensions);
        this.timeout = b.timeout;
        this.maxChars = b.maxChars;
        this.maxFileBytes = b.maxFileBytes;
        this.parser = b.parser;
    }

    public static Builder builder() {
        return new Builder();
    }

    @Override
    public Set<String> extensions() {
        return extensions;
    }

    /** Class names of every parser loaded, for tests that check what was excluded. */
    String describeParsers() {
        StringBuilder out = new StringBuilder();
        collect(parser(), out);
        return out.toString();
    }

    private static void collect(Parser p, StringBuilder out) {
        out.append(p.getClass().getName()).append('\n');
        if (p instanceof org.apache.tika.parser.CompositeParser composite) {
            composite.getAllComponentParsers().forEach(child -> collect(child, out));
        }
    }

    @Override
    public Parsed parse(Path file) {
        long size;
        try {
            size = Files.size(file);
        } catch (IOException e) {
            throw new UnreadableFileException("cannot read: " + e.getMessage(), e);
        }
        if (size > maxFileBytes) {
            throw new UnreadableFileException("larger than " + formatBytes(maxFileBytes), null);
        }
        Parser p = parser(); // built here, not on the worker, so it does not count against the timeout
        AtomicInteger state = new AtomicInteger(PENDING);
        Future<Parsed> result = executor.submit(() -> {
            if (!state.compareAndSet(PENDING, RUNNING)) {
                return null; // abandoned before it started
            }
            try {
                return parseNow(p, file);
            } finally {
                if (state.getAndSet(DONE) == ABANDONED) {
                    abandoned.decrementAndGet();
                }
            }
        });
        try {
            return result.get(timeout.toNanos(), TimeUnit.NANOSECONDS);
        } catch (TimeoutException e) {
            abandon(state, result);
            throw new UnreadableFileException("parsing took longer than " + formatDuration(timeout), e);
        } catch (InterruptedException e) {
            abandon(state, result);
            Thread.currentThread().interrupt();
            // Not a problem with this file: stop the run rather than skip every remaining file.
            throw new IllegalStateException("interrupted while parsing " + file, e);
        } catch (ExecutionException e) {
            Throwable cause = e.getCause();
            if (cause instanceof UnreadableFileException unreadable) {
                throw unreadable;
            }
            if (cause instanceof OutOfMemoryError) {
                throw new UnreadableFileException(
                        "out of memory while parsing; raise the heap (-Xmx) or lower maxFileBytes", cause);
            }
            if (cause instanceof StackOverflowError) {
                throw new UnreadableFileException("too deeply nested to parse", cause);
            }
            if (cause instanceof Error error) {
                throw error; // a broken classpath or JVM is not a property of this file
            }
            throw new UnreadableFileException(describe(cause), cause);
        }
    }

    /**
     * Gives up on a parse. One that does not respond to interruption keeps running; past
     * {@link #MAX_ABANDONED} of those the run is stopped, since each holds a thread, the file and its text.
     */
    private void abandon(AtomicInteger state, Future<Parsed> result) {
        int s;
        do {
            s = state.get();
        } while (s != DONE && !state.compareAndSet(s, ABANDONED));
        result.cancel(true);
        if (s == RUNNING && abandoned.incrementAndGet() > MAX_ABANDONED) {
            throw new IllegalStateException(abandoned.get() + " timed-out parses are still running; parsing "
                    + "is not isolated, so stopping (skip PDF and Office files with --text-only)");
        }
    }

    private Parser parser() {
        Parser p = parser;
        if (p == null) {
            synchronized (this) {
                p = parser;
                if (p == null) {
                    // Loading the parser registry takes a few hundred ms; pay it only if a file needs it.
                    List<Class<? extends Parser>> excluded =
                            List.of(TesseractOCRParser.class, CompositeExternalParser.class);
                    p = new AutoDetectParser(
                            new DefaultParser(MediaTypeRegistry.getDefaultRegistry(), new ServiceLoader(), excluded));
                    parser = p;
                }
            }
        }
        return p;
    }

    private static String formatBytes(long bytes) {
        if (bytes >= 1L << 20) {
            return bytes % (1L << 20) == 0 ? (bytes >> 20) + " MB"
                    : String.format(Locale.ROOT, "%.1f MB", bytes / (double) (1L << 20));
        }
        if (bytes >= 1L << 10) {
            return bytes % (1L << 10) == 0 ? (bytes >> 10) + " KB"
                    : String.format(Locale.ROOT, "%.1f KB", bytes / (double) (1L << 10));
        }
        return bytes + " bytes";
    }

    private static String formatDuration(Duration d) {
        return d.toMillis() % 1000 == 0 ? d.toSeconds() + " s" : d.toMillis() + " ms";
    }

    private Parsed parseNow(Parser parser, Path file) throws Exception {
        ToXMLContentHandler xhtml = new ToXMLContentHandler();
        ContentHandler limited = new WriteOutContentHandler(xhtml, maxChars);
        Metadata metadata = new Metadata();
        boolean truncated = false;
        try (InputStream in = TikaInputStream.get(file, metadata)) {
            parser.parse(in, limited, metadata, context());
        } catch (Exception e) {
            if (!WriteLimitReachedException.isWriteLimitReached(e)) {
                throw e;
            }
            truncated = true; // keep what was extracted up to the limit
        }

        HtmlToMarkdown.Result converted = HtmlToMarkdown.convert(xhtml.toString());
        // The converter makes the title a heading when there is no <h1>; a title alone is not content.
        String body = converted.markdown().startsWith("# " + converted.title())
                ? converted.markdown().substring(2 + converted.title().length())
                : converted.markdown();
        if (body.isBlank()) {
            throw new UnreadableFileException("no extractable text (a scanned document? OCR is disabled)", null);
        }
        Map<String, String> out = new HashMap<>();
        out.put("format", "markdown");
        putIfPresent(out, "title", metadata.get(TikaCoreProperties.TITLE), converted.title());
        putIfPresent(out, "author", metadata.get(TikaCoreProperties.CREATOR), null);
        putIfPresent(out, "content_type", metadata.get(Metadata.CONTENT_TYPE), null);
        putIfPresent(out, "pages", metadata.get("xmpTPg:NPages"), null);
        if (truncated) {
            out.put("truncated", "true");
        }
        return new Parsed(converted.markdown(), out);
    }

    private static ParseContext context() {
        ParseContext context = new ParseContext();
        PDFParserConfig pdf = new PDFParserConfig();
        pdf.setOcrStrategy(PDFParserConfig.OCR_STRATEGY.NO_OCR);
        pdf.setExtractInlineImages(false);
        context.set(PDFParserConfig.class, pdf);
        context.set(EmbeddedDocumentExtractor.class, IGNORE_EMBEDDED);
        return context;
    }

    /** Declines every embedded document, so only the file's own content is extracted. */
    private static final EmbeddedDocumentExtractor IGNORE_EMBEDDED = new EmbeddedDocumentExtractor() {
        @Override
        public boolean shouldParseEmbedded(Metadata metadata) {
            return false;
        }

        @Override
        public void parseEmbedded(InputStream stream, ContentHandler handler, Metadata metadata,
                boolean outputHtml) {
            // never called: shouldParseEmbedded is always false
        }
    };

    private static void putIfPresent(Map<String, String> out, String key, String value, String fallback) {
        String chosen = value != null && !value.isBlank() ? value.strip()
                : fallback != null && !fallback.isBlank() ? fallback.strip() : null;
        if (chosen != null) {
            out.put(key, chosen);
        }
    }

    /**
     * A reason a user can act on. Tika wraps parser failures ("TIKA-198: Illegal IOException from
     * PDFParser@612e1561"), so the useful text is usually the innermost message.
     */
    private static String describe(Throwable cause) {
        Throwable root = cause;
        for (Throwable t = cause; t != null; t = t.getCause()) {
            if (t instanceof EncryptedDocumentException) {
                return "encrypted";
            }
            root = t;
        }
        String message = root.getMessage();
        return "unreadable: " + (message == null || message.isBlank() ? root.getClass().getSimpleName() : message.strip());
    }

    public static final class Builder {
        private Set<String> extensions = DEFAULT_EXTENSIONS;
        private Duration timeout = Duration.ofSeconds(60);
        private int maxChars = 5_000_000;
        private long maxFileBytes = 100L << 20;
        private Parser parser;

        public Builder extensions(Set<String> extensions) {
            this.extensions = extensions;
            return this;
        }

        /** Per-file limit (default 60 s, at least 1 ms). */
        public Builder timeout(Duration timeout) {
            if (timeout.compareTo(Duration.ofMillis(1)) < 0) {
                throw new IllegalArgumentException("timeout must be at least 1 ms: " + timeout);
            }
            this.timeout = timeout;
            return this;
        }

        /** Characters extracted per file before the rest is cut (default 5 million). */
        public Builder maxChars(int maxChars) {
            if (maxChars < 1) {
                throw new IllegalArgumentException("maxChars must be >= 1: " + maxChars);
            }
            this.maxChars = maxChars;
            return this;
        }

        /** Files larger than this are skipped unread (default 100 MB). */
        public Builder maxFileBytes(long maxFileBytes) {
            if (maxFileBytes < 1) {
                throw new IllegalArgumentException("maxFileBytes must be >= 1: " + maxFileBytes);
            }
            this.maxFileBytes = maxFileBytes;
            return this;
        }

        /** Replaces Tika's parser registry, for tests. */
        Builder parser(Parser parser) {
            this.parser = parser;
            return this;
        }

        public TikaFileParser build() {
            return new TikaFileParser(this);
        }
    }
}
