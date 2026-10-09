package dev.needle.ingest;

import java.util.Locale;
import java.util.Set;
import org.jsoup.Jsoup;
import org.jsoup.nodes.Element;
import org.jsoup.nodes.Node;
import org.jsoup.nodes.TextNode;

/**
 * Turns HTML into Markdown-structured text: headings become {@code #} lines, lists become {@code -} items,
 * {@code <pre>} becomes a fenced block, and scripts, styles and navigation are dropped.
 *
 * <p>Indexing raw HTML puts tag soup into BM25 and the embedder; plain text extraction loses the headings
 * that make structure-aware chunking possible. Markdown keeps exactly the structure retrieval uses, and
 * lets one chunker serve both formats. Links keep their text only; tables become {@code |}-separated rows.
 */
public final class HtmlToMarkdown {

    /**
     * Not content: code, styling, page chrome repeated on every page of a site, and form controls. A
     * {@code <form>} itself is kept: ASP.NET WebForms and some CMS templates wrap the whole page in one.
     */
    private static final Set<String> SKIPPED = Set.of(
            "script", "style", "noscript", "template", "svg", "canvas", "iframe", "nav", "footer", "head",
            "button", "input", "select", "option", "textarea");

    /**
     * Marks the start of a line this converter wrote as Markdown structure (heading, list item, fence), so
     * {@link #tidy} can escape text that merely looks like structure. A private-use character, removed
     * before the result leaves this class.
     */
    private static final char STRUCTURE = '';

    private static final Set<String> BLOCKS = Set.of(
            "p", "div", "section", "article", "main", "header", "aside", "blockquote", "figure", "figcaption",
            "table", "thead", "tbody", "tfoot", "dl", "dt", "dd", "address", "details", "summary", "hr",
            "body", "html");

    /** @param title the {@code <title>}, or empty if there is none */
    public record Result(String title, String markdown) {}

    private HtmlToMarkdown() {}

    public static Result convert(String html) {
        org.jsoup.nodes.Document doc = Jsoup.parse(html);
        String title = doc.title().strip();
        StringBuilder out = new StringBuilder();
        // Without an <h1>, the <title> is often the only text naming the page's topic. Making it the root
        // heading puts it in every chunk's heading path, where BM25 and the embedder see it.
        if (!title.isEmpty() && doc.body().selectFirst("h1") == null) {
            out.append(STRUCTURE).append("# ").append(title.replaceAll("\\s+", " ")).append("\n\n");
        }
        render(doc.body(), out, 0);
        String markdown = tidy(out.toString());
        if (markdown.isEmpty() || markdown.equals("# " + title)) {
            // Everything sat in skipped elements (a page that is all navigation, say). Plain text beats an
            // empty document, which could never be found.
            String text = doc.body().text().strip();
            if (!text.isEmpty()) {
                markdown = title.isEmpty() ? text : "# " + title + "\n\n" + text;
            }
        }
        return new Result(title, markdown);
    }

    private static void render(Node node, StringBuilder out, int listDepth) {
        if (node instanceof TextNode text) {
            String collapsed = text.getWholeText().replaceAll("\\s+", " ");
            if (!collapsed.isBlank() || (!out.isEmpty() && !Character.isWhitespace(out.charAt(out.length() - 1)))) {
                out.append(collapsed);
            }
            return;
        }
        if (!(node instanceof Element el)) {
            return;
        }
        String tag = el.normalName();
        if (SKIPPED.contains(tag)) {
            return;
        }
        switch (tag) {
            case "h1", "h2", "h3", "h4", "h5", "h6" -> {
                String title = el.text().strip();
                if (!title.isEmpty()) {
                    paragraph(out);
                    out.append(STRUCTURE).append("#".repeat(tag.charAt(1) - '0')).append(' ').append(title);
                    paragraph(out);
                }
            }
            case "pre" -> {
                paragraph(out);
                String code = el.wholeText().replaceAll("^\\n+|\\s+$", "");
                String fence = code.contains("```") ? "~~~" : "```";
                out.append(STRUCTURE).append(fence).append(language(el)).append('\n').append(code).append('\n')
                        .append(STRUCTURE).append(fence);
                paragraph(out);
            }
            case "br" -> out.append('\n');
            case "ul", "ol" -> {
                // A nested list continues its parent item; only a top-level list is its own paragraph.
                if (listDepth == 0) {
                    paragraph(out);
                } else {
                    line(out);
                }
                children(el, out, listDepth + 1);
                if (listDepth == 0) {
                    paragraph(out);
                }
            }
            case "li" -> {
                line(out);
                out.append(STRUCTURE).append("  ".repeat(Math.max(0, listDepth - 1))).append("- ");
                children(el, out, listDepth);
                line(out);
            }
            case "tr" -> {
                line(out);
                boolean first = true;
                for (Element cell : el.children()) {
                    if (!first) {
                        out.append(" | ");
                    }
                    out.append(cell.text().strip());
                    first = false;
                }
                line(out);
            }
            case "code" -> {
                // Inline code keeps its backticks so identifiers stay recognisable; block code is under <pre>.
                out.append('`').append(el.text()).append('`');
            }
            default -> {
                boolean block = BLOCKS.contains(tag);
                if (block) {
                    paragraph(out);
                }
                children(el, out, listDepth);
                if (block) {
                    paragraph(out);
                }
            }
        }
    }

    private static void children(Element el, StringBuilder out, int listDepth) {
        for (Node child : el.childNodes()) {
            render(child, out, listDepth);
        }
    }

    /** The language of a {@code <pre><code class="language-x">} block, as a fence info string. */
    private static String language(Element pre) {
        for (Element el : pre.select("code[class]")) {
            for (String cls : el.classNames()) {
                String lower = cls.toLowerCase(Locale.ROOT);
                if (lower.startsWith("language-")) {
                    return lower.substring("language-".length());
                }
                if (lower.startsWith("lang-")) {
                    return lower.substring("lang-".length());
                }
            }
        }
        return "";
    }

    private static void paragraph(StringBuilder out) {
        if (!out.isEmpty()) {
            out.append("\n\n");
        }
    }

    private static void line(StringBuilder out) {
        if (!out.isEmpty() && out.charAt(out.length() - 1) != '\n') {
            out.append('\n');
        }
    }

    /**
     * Strips the spaces that inline whitespace leaves at line edges and collapses runs of blank lines,
     * except inside fenced blocks, whose contents are kept verbatim. Text lines that a Markdown reader would
     * take for structure ({@code # ...}, a fence, a setext underline) are backslash-escaped, so a paragraph
     * reading "# not a heading" stays a paragraph.
     */
    private static String tidy(String text) {
        StringBuilder out = new StringBuilder(text.length());
        String fence = null;
        int blankRun = 0;
        for (String raw : text.split("\n", -1)) {
            String line;
            if (fence != null) {
                if (raw.indexOf(STRUCTURE) == 0 && raw.substring(1).equals(fence)) {
                    fence = null;
                    line = raw.substring(1);
                } else {
                    line = raw;
                }
            } else {
                String trimmed = raw.strip();
                if (!trimmed.isEmpty() && trimmed.charAt(0) == STRUCTURE) {
                    // List items keep their leading spaces: they are the nesting.
                    line = trimmed.substring(1).stripTrailing();
                    String head = line.strip();
                    if (head.startsWith("```") || head.startsWith("~~~")) {
                        fence = head.substring(0, 3);
                    }
                } else {
                    line = looksLikeStructure(trimmed) ? "\\" + trimmed : trimmed;
                }
            }
            if (line.isEmpty() && fence == null) {
                if (++blankRun > 1) {
                    continue;
                }
            } else {
                blankRun = 0;
            }
            out.append(line).append('\n');
        }
        return out.toString().strip();
    }

    /** What {@code MarkdownChunker} would read as a heading, a fence or a setext underline. */
    private static boolean looksLikeStructure(String line) {
        return line.startsWith("#") || line.startsWith("```") || line.startsWith("~~~")
                || line.matches("=+") || line.matches("-+");
    }
}
