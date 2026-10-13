package dev.needle.tika;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.needle.ingest.FileParser;
import java.io.InputStream;
import java.io.OutputStream;
import java.math.BigInteger;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.Set;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.pdmodel.PDDocumentInformation;
import org.apache.pdfbox.pdmodel.PDPage;
import org.apache.pdfbox.pdmodel.PDPageContentStream;
import org.apache.pdfbox.pdmodel.font.PDType1Font;
import org.apache.pdfbox.pdmodel.font.Standard14Fonts;
import org.apache.poi.xssf.usermodel.XSSFSheet;
import org.apache.poi.xssf.usermodel.XSSFWorkbook;
import org.apache.poi.xwpf.usermodel.XWPFDocument;
import org.apache.poi.xwpf.usermodel.XWPFParagraph;
import org.apache.poi.xwpf.usermodel.XWPFStyle;
import org.apache.poi.xwpf.usermodel.XWPFStyles;
import org.apache.tika.metadata.Metadata;
import org.apache.tika.mime.MediaType;
import org.apache.tika.parser.ParseContext;
import org.apache.tika.parser.Parser;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.openxmlformats.schemas.wordprocessingml.x2006.main.CTDecimalNumber;
import org.openxmlformats.schemas.wordprocessingml.x2006.main.CTPPrGeneral;
import org.openxmlformats.schemas.wordprocessingml.x2006.main.CTString;
import org.openxmlformats.schemas.wordprocessingml.x2006.main.CTStyle;
import org.openxmlformats.schemas.wordprocessingml.x2006.main.STStyleType;
import org.xml.sax.ContentHandler;

class TikaFileParserTest {

    private static final TikaFileParser PARSER = TikaFileParser.builder().build();

    // ---- fixtures, generated so that no binary files live in the repo ----

    /** A Word document whose headings use the built-in "heading N" styles, as Word writes them. */
    private static Path docx(Path dir, String... headingsAndParagraphs) throws Exception {
        Path file = dir.resolve("guide.docx");
        try (XWPFDocument doc = new XWPFDocument(); OutputStream out = Files.newOutputStream(file)) {
            XWPFStyles styles = doc.createStyles();
            for (int level = 1; level <= 2; level++) {
                CTStyle style = CTStyle.Factory.newInstance();
                style.setStyleId("Heading" + level);
                style.setType(STStyleType.PARAGRAPH);
                CTString name = CTString.Factory.newInstance();
                name.setVal("heading " + level);
                style.setName(name);
                CTPPrGeneral ppr = style.addNewPPr();
                CTDecimalNumber outline = ppr.addNewOutlineLvl();
                outline.setVal(BigInteger.valueOf(level - 1));
                styles.addStyle(new XWPFStyle(style));
            }
            for (String item : headingsAndParagraphs) {
                XWPFParagraph p = doc.createParagraph();
                if (item.startsWith("## ")) {
                    p.setStyle("Heading2");
                    p.createRun().setText(item.substring(3));
                } else if (item.startsWith("# ")) {
                    p.setStyle("Heading1");
                    p.createRun().setText(item.substring(2));
                } else {
                    p.createRun().setText(item);
                }
            }
            doc.getProperties().getCoreProperties().setTitle("Key handbook");
            doc.write(out);
        }
        return file;
    }

    private static Path pdf(Path dir, String name, String title, String... lines) throws Exception {
        Path file = dir.resolve(name);
        try (PDDocument doc = new PDDocument()) {
            PDPage page = new PDPage();
            doc.addPage(page);
            if (lines.length > 0) {
                try (PDPageContentStream content = new PDPageContentStream(doc, page)) {
                    content.beginText();
                    content.setFont(new PDType1Font(Standard14Fonts.FontName.HELVETICA), 12);
                    content.newLineAtOffset(72, 700);
                    for (String line : lines) {
                        content.showText(line);
                        content.newLineAtOffset(0, -16);
                    }
                    content.endText();
                }
            }
            PDDocumentInformation info = new PDDocumentInformation();
            info.setTitle(title);
            info.setAuthor("Ada");
            doc.setDocumentInformation(info);
            doc.save(file.toFile());
        }
        return file;
    }

    // ---- formats ----

    @Test
    void wordHeadingStylesBecomeMarkdownHeadings(@TempDir Path dir) throws Exception {
        Path file = docx(dir, "# Rotation", "Keys expire after ninety days.", "## Revoking", "Delete the old key.");

        FileParser.Parsed parsed = PARSER.parse(file);

        assertEquals("# Rotation\n\nKeys expire after ninety days.\n\n## Revoking\n\nDelete the old key.",
                parsed.text());
        assertEquals("markdown", parsed.metadata().get("format"));
        assertEquals("Key handbook", parsed.metadata().get("title"));
    }

    @Test
    void readsPdfTextAndMetadata(@TempDir Path dir) throws Exception {
        Path file = pdf(dir, "a.pdf", "Runbook", "Restart the service.", "Then check the logs.");

        FileParser.Parsed parsed = PARSER.parse(file);

        assertTrue(parsed.text().contains("Restart the service."), parsed.text());
        assertTrue(parsed.text().contains("Then check the logs."), parsed.text());
        assertEquals("Runbook", parsed.metadata().get("title"));
        assertEquals("Ada", parsed.metadata().get("author"));
        assertEquals("1", parsed.metadata().get("pages"));
        assertEquals("application/pdf", parsed.metadata().get("content_type"));
    }

    @Test
    void readsSpreadsheetsAsSheetHeadingsAndRows(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("limits.xlsx");
        try (XSSFWorkbook wb = new XSSFWorkbook(); OutputStream out = Files.newOutputStream(file)) {
            XSSFSheet sheet = wb.createSheet("Quotas");
            sheet.createRow(0).createCell(0).setCellValue("requests per minute");
            sheet.getRow(0).createCell(1).setCellValue(600);
            wb.write(out);
        }

        String text = PARSER.parse(file).text();

        assertTrue(text.contains("Quotas"), text);
        assertTrue(text.contains("requests per minute | 600"), text);
    }

    // ---- failures are skips with a reason, not exceptions that stop indexing ----

    @Test
    void aRarArchiveIsSkippedNotFatalThoughRarSupportIsLeftOut(@TempDir Path dir) throws Exception {
        // junrar is excluded from the build (its licence), so Tika has no working RAR parser. A file that is
        // really a RAR archive behind an extension Needle reads must be one unreadable file, not end the run.
        Path file = dir.resolve("report.pdf");
        byte[] rar = {'R', 'a', 'r', '!', 0x1A, 0x07, 0x00, (byte) 0xCF, (byte) 0x90, 0x73, 0x00, 0x00, 0x0D, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
        Files.write(file, rar);
        FileParser.UnreadableFileException e =
                assertThrows(FileParser.UnreadableFileException.class, () -> PARSER.parse(file));
        assertTrue(e.getMessage() != null && !e.getMessage().isBlank(), "says why");
    }

    @Test
    void aCorruptFileIsUnreadable(@TempDir Path dir) throws Exception {
        // A PDF header, so Tika routes it to the PDF parser, followed by garbage. (A .pdf that is really
        // plain text is detected as text and read, which is the right outcome.)
        Path file = Files.writeString(dir.resolve("broken.pdf"), "%PDF-1.7\n1 0 obj << /Type /Catalog >>\ngarbage");

        assertThrows(FileParser.UnreadableFileException.class, () -> PARSER.parse(file));
    }

    @Test
    void aPdfWithoutTextIsSkippedSayingWhy(@TempDir Path dir) throws Exception {
        Path file = pdf(dir, "scan.pdf", "Scan");

        FileParser.UnreadableFileException e =
                assertThrows(FileParser.UnreadableFileException.class, () -> PARSER.parse(file));
        assertTrue(e.getMessage().contains("no extractable text"), e.getMessage());
    }

    // ---- limits ----

    @Test
    void cutsTextAtMaxCharsAndSaysSo(@TempDir Path dir) throws Exception {
        Path file = docx(dir, "word ".repeat(2000));
        TikaFileParser small = TikaFileParser.builder().maxChars(500).build();

        FileParser.Parsed parsed = small.parse(file);

        assertTrue(parsed.text().length() <= 600, "length " + parsed.text().length());
        assertEquals("true", parsed.metadata().get("truncated"));
    }

    @Test
    void skipsFilesAboveMaxFileBytes(@TempDir Path dir) throws Exception {
        Path file = pdf(dir, "a.pdf", "T", "text");
        TikaFileParser tiny = TikaFileParser.builder().maxFileBytes(10).build();

        FileParser.UnreadableFileException e =
                assertThrows(FileParser.UnreadableFileException.class, () -> tiny.parse(file));
        assertTrue(e.getMessage().contains("larger than"), e.getMessage());
    }

    @Test
    void reportsSmallSizeLimitsInTheRightUnit(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("big.pdf");
        Files.write(file, new byte[600 * 1024]);
        TikaFileParser limited = TikaFileParser.builder().maxFileBytes(512 * 1024).build();

        FileParser.UnreadableFileException e =
                assertThrows(FileParser.UnreadableFileException.class, () -> limited.parse(file));
        assertEquals("larger than 512 KB", e.getMessage());
    }

    @Test
    void abandonsAParseThatTakesTooLong(@TempDir Path dir) throws Exception {
        Path file = Files.writeString(dir.resolve("a.pdf"), "x");
        CountDownLatch interrupted = new CountDownLatch(1);
        TikaFileParser impatient = TikaFileParser.builder().timeout(Duration.ofMillis(50))
                .parser(parserThat(() -> {
                    try {
                        new CountDownLatch(1).await();
                    } catch (InterruptedException e) {
                        interrupted.countDown();
                    }
                })).build();

        FileParser.UnreadableFileException e =
                assertThrows(FileParser.UnreadableFileException.class, () -> impatient.parse(file));
        assertEquals("parsing took longer than 50 ms", e.getMessage());
        assertTrue(interrupted.await(5, TimeUnit.SECONDS), "the parse thread was interrupted");
    }

    @Test
    void rejectsSubMillisecondTimeouts() {
        assertThrows(IllegalArgumentException.class, () -> TikaFileParser.builder().timeout(Duration.ofNanos(1)));
    }

    @Test
    void stopsOnceTooManyTimedOutParsesAreStillRunning(@TempDir Path dir) throws Exception {
        Path file = Files.writeString(dir.resolve("a.pdf"), "x");
        CountDownLatch release = new CountDownLatch(1);
        TikaFileParser stuck = TikaFileParser.builder().timeout(Duration.ofMillis(20))
                .parser(parserThat(() -> {
                    while (release.getCount() > 0) {
                        try {
                            release.await(); // ignores interruption, like a parser stuck in a loop
                        } catch (InterruptedException ignored) {
                            // keep going
                        }
                    }
                })).build();
        try {
            for (int i = 0; i < TikaFileParser.MAX_ABANDONED; i++) {
                assertThrows(FileParser.UnreadableFileException.class, () -> stuck.parse(file));
            }
            IllegalStateException e = assertThrows(IllegalStateException.class, () -> stuck.parse(file));
            assertTrue(e.getMessage().contains("still running"), e.getMessage());
        } finally {
            release.countDown();
        }
    }

    @Test
    void interruptionStopsTheRunInsteadOfSkippingTheFile(@TempDir Path dir) throws Exception {
        Path file = docx(dir, "Some text");
        Thread.currentThread().interrupt();
        try {
            IllegalStateException e = assertThrows(IllegalStateException.class, () -> PARSER.parse(file));
            assertTrue(e.getMessage().startsWith("interrupted while parsing"), e.getMessage());
            assertTrue(Thread.currentThread().isInterrupted(), "the interrupt flag is kept");
        } finally {
            Thread.interrupted();
        }
    }

    @Test
    void reportsOutOfMemoryAsSuch(@TempDir Path dir) throws Exception {
        Path file = Files.writeString(dir.resolve("a.xlsx"), "x");
        TikaFileParser parser = TikaFileParser.builder().parser(parserThat(() -> {
            throw new OutOfMemoryError("Java heap space");
        })).build();

        FileParser.UnreadableFileException e =
                assertThrows(FileParser.UnreadableFileException.class, () -> parser.parse(file));
        assertTrue(e.getMessage().startsWith("out of memory while parsing"), e.getMessage());
    }

    @Test
    void doesNotBlameTheFileForAClassThatCannotLoad(@TempDir Path dir) throws Exception {
        Path file = Files.writeString(dir.resolve("a.docx"), "x");
        TikaFileParser parser = TikaFileParser.builder().parser(parserThat(() -> {
            throw new NoClassDefFoundError("org/apache/poi/Missing");
        })).build();

        assertThrows(NoClassDefFoundError.class, () -> parser.parse(file));
    }

    /** A Tika parser that runs {@code body} and extracts nothing. */
    private static Parser parserThat(Runnable body) {
        return new Parser() {
            @Override
            public Set<MediaType> getSupportedTypes(ParseContext context) {
                return Set.of();
            }

            @Override
            public void parse(InputStream stream, ContentHandler handler, Metadata metadata, ParseContext context) {
                body.run();
            }
        };
    }

    // ---- nothing runs outside the JVM ----

    @Test
    void neitherOcrNorExternalCommandParsersAreLoaded() {
        String loaded = PARSER.describeParsers();

        assertFalse(loaded.contains("TesseractOCRParser"), loaded);
        assertFalse(loaded.contains("ExternalParser"), loaded);
        assertTrue(loaded.contains("PDFParser"), "sanity: the real parsers are there: " + loaded);
    }
}
