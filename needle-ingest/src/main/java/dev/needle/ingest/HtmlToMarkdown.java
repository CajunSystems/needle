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

    /** Not content: code, styling, and page chrome repeated on every page of a site. */
    private static final Set<String> SKIPPED = Set.of(
            "script", "style", "noscript", "template", "svg", "canvas", "iframe", "nav", "footer", "head",
            "button", "form", "select", "textarea");

    private static final Set<String> BLOCKS = Set.of(
            "p", "div", "section", "article", "main", "header", "aside", "blockquote", "figure", "figcaption",
            "table", "thead", "tbody", "tfoot", "dl", "dt", "dd", "address", "details", "summary", "hr",
            "body", "html");

    /** @param title the {@code <title>}, or empty if there is none */
    public record Result(String title, String markdown) {}

    private HtmlToMarkdown() {}

    public static Result convert(String html) {
        org.jsoup.nodes.Document doc = Jsoup.parse(html);
        StringBuilder out = new StringBuilder();
        render(doc.body(), out, 0);
        return new Result(doc.title().strip(), tidy(out.toString()));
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
                    out.append("#".repeat(tag.charAt(1) - '0')).append(' ').append(title);
                    paragraph(out);
                }
            }
            case "pre" -> {
                paragraph(out);
                String code = el.wholeText().replaceAll("^\\n+|\\s+$", "");
                String fence = code.contains("```") ? "~~~" : "```";
                out.append(fence).append(language(el)).append('\n').append(code).append('\n').append(fence);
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
                out.append("  ".repeat(Math.max(0, listDepth - 1))).append("- ");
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
     * except inside fenced blocks, whose contents are kept verbatim.
     */
    private static String tidy(String text) {
        StringBuilder out = new StringBuilder(text.length());
        String fence = null;
        int blankRun = 0;
        for (String raw : text.split("\n", -1)) {
            // List items keep their leading spaces: they are the nesting.
            String line = fence != null ? raw
                    : raw.stripLeading().startsWith("- ") ? raw.stripTrailing() : raw.strip();
            if (fence == null && (line.startsWith("```") || line.startsWith("~~~"))) {
                fence = line.substring(0, 3);
            } else if (fence != null && raw.strip().equals(fence)) {
                fence = null;
                line = raw.strip();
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
}
