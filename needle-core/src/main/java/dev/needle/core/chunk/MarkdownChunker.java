package dev.needle.core.chunk;

import dev.needle.api.model.Chunk;
import dev.needle.api.model.Document;
import dev.needle.api.spi.Chunker;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Splits Markdown along its headings, so a chunk is a section (or a section with its small subsections)
 * rather than an arbitrary window of characters.
 *
 * <p>Every chunk starts with its heading path, e.g. {@code Install > macOS}, which is also stored as the
 * {@value #SECTION} metadata field. A passage like "run the installer" is then retrievable for a query about
 * installing on macOS even though the words "install" and "macOS" appear only in headings, and the path
 * tells a reader where a hit came from.
 *
 * <p>Fenced code blocks are atomic: '#' lines inside them are not headings, and they are never split unless
 * a single block exceeds the size limit by itself. YAML front matter is dropped. Sections larger than the
 * limit are packed block by block (paragraphs, lists, code), falling back to {@link RecursiveChunker} only
 * for a single block that is still too large.
 *
 * <p>Sizes are in characters, like {@link RecursiveChunker}, and include the heading path. Thread-safe.
 */
public final class MarkdownChunker implements Chunker {

    /** Metadata key holding a chunk's heading path, e.g. {@code Install > macOS}. */
    public static final String SECTION = "section";

    /** Separates headings in a {@link #SECTION} path. */
    public static final String PATH_SEPARATOR = " > ";
    private static final Pattern ATX = Pattern.compile("^ {0,3}(#{1,6})(?:[ \\t]+(.*?))?(?:[ \\t]+#+)?[ \\t]*$");
    private static final Pattern SETEXT = Pattern.compile("^ {0,3}(=+|-+)[ \\t]*$");
    private static final Pattern YAML_KEY = Pattern.compile("^[A-Za-z0-9_\"'][^:]*:(\\s|$)");
    private static final int MAX_FRONT_MATTER_LINES = 200;
    private static final Pattern FENCE = Pattern.compile("^ {0,3}(`{3,}|~{3,})");

    private final int maxChars;
    private final RecursiveChunker fallback;

    public MarkdownChunker() {
        this(new RecursiveChunker());
    }

    /** @param fallback splits single blocks larger than its {@code maxChars}, which is also the limit here */
    public MarkdownChunker(RecursiveChunker fallback) {
        this.maxChars = fallback.maxChars();
        this.fallback = fallback;
    }

    /** A heading and the lines up to the next heading. Level 0 is text before the first heading. */
    private record Section(int level, List<String> path, String body) {

        String breadcrumb() {
            return String.join(PATH_SEPARATOR, path);
        }

        /**
         * The path as rendered at the top of a chunk, cut to at most {@code max} characters so that a huge
         * heading (an HTML {@code <h2>} wrapping a paragraph, a deep chain of headings) cannot eat the size
         * budget and turn one section into thousands of tiny chunks. The innermost headings are kept.
         */
        String breadcrumb(int max) {
            String full = breadcrumb();
            return full.length() <= max ? full : "\u2026" + full.substring(full.length() - (max - 1));
        }

        String headingLine() {
            return "#".repeat(level) + " " + path.get(path.size() - 1);
        }
    }

    @Override
    public List<Chunk> chunk(Document doc) {
        List<Section> sections = sections(stripFrontMatter(doc.text()));
        List<Chunk> chunks = new ArrayList<>();
        int i = 0;
        while (i < sections.size()) {
            Section head = sections.get(i);
            String crumb = head.breadcrumb(maxCrumb());
            if (head.body().isEmpty() && !subtreeFits(sections, i)) {
                // A bare heading would otherwise absorb only its first subsection and label it with the
                // parent's path; its subsections carry its title in their own paths instead.
                i++;
                continue;
            }
            // Pull in following subsections of `head` while the whole group still fits in one chunk.
            StringBuilder group = new StringBuilder(head.body());
            int next = i + 1;
            while (next < sections.size() && sections.get(next).level() > head.level()) {
                Section sub = sections.get(next);
                String addition = sub.headingLine() + (sub.body().isEmpty() ? "" : "\n\n" + sub.body());
                String merged = group.isEmpty() ? addition : group + "\n\n" + addition;
                if (render(crumb, merged).length() > maxChars) {
                    break;
                }
                group.setLength(0);
                group.append(merged);
                next++;
            }
            List<String> pieces = pieces(crumb, group.toString());
            if (pieces.isEmpty() && next == i + 1 && !crumb.isEmpty()) {
                // A heading with no text and no subsections that its parent could not absorb (it was
                // full): keep it as a one-line chunk so its words stay findable.
                pieces = List.of(crumb);
            }
            for (String piece : pieces) {
                Map<String, String> metadata = new HashMap<>(doc.metadata());
                if (!head.path().isEmpty()) {
                    metadata.put(SECTION, head.breadcrumb()); // the full path, even when the text shows a cut one
                }
                int ordinal = chunks.size();
                chunks.add(new Chunk(doc.id() + "#" + ordinal, doc.id(), ordinal, piece, metadata));
            }
            i = next;
        }
        return chunks;
    }

    /** Whether the section at {@code i} and all of its subsections fit in one chunk. */
    private boolean subtreeFits(List<Section> sections, int i) {
        Section head = sections.get(i);
        StringBuilder all = new StringBuilder(head.body());
        for (int j = i + 1; j < sections.size() && sections.get(j).level() > head.level(); j++) {
            Section sub = sections.get(j);
            all.append("\n\n").append(sub.headingLine()).append("\n\n").append(sub.body());
        }
        return render(head.breadcrumb(maxCrumb()), all.toString().strip()).length() <= maxChars;
    }

    /** A quarter of the size limit: the body always keeps at least three quarters of every chunk. */
    private int maxCrumb() {
        return Math.max(1, maxChars / 4);
    }

    private static String render(String crumb, String body) {
        if (crumb.isEmpty()) {
            return body;
        }
        return body.isEmpty() ? crumb : crumb + "\n\n" + body;
    }

    /**
     * The group as one chunk if it fits, else its blocks packed greedily, each piece carrying the heading
     * path. A heading with no text of its own yields nothing: its subsections carry its title in their path.
     */
    private List<String> pieces(String crumb, String body) {
        if (body.isBlank()) {
            return List.of();
        }
        String whole = render(crumb, body);
        if (whole.length() <= maxChars) {
            return List.of(whole);
        }
        int budget = Math.max(1, maxChars - (crumb.isEmpty() ? 0 : crumb.length() + 2));
        List<String> out = new ArrayList<>();
        StringBuilder current = new StringBuilder();
        for (String block : blocks(body)) {
            List<String> parts = block.length() <= budget ? List.of(block) : split(block, budget);
            for (String part : parts) {
                if (!current.isEmpty() && current.length() + 2 + part.length() > budget) {
                    out.add(render(crumb, current.toString()));
                    current.setLength(0);
                }
                if (!current.isEmpty()) {
                    current.append("\n\n");
                }
                current.append(part);
            }
        }
        if (!current.isEmpty()) {
            out.add(render(crumb, current.toString()));
        }
        return out;
    }

    private List<String> split(String block, int budget) {
        RecursiveChunker splitter = budget == fallback.maxChars() ? fallback
                : new RecursiveChunker(budget, Math.min(fallback.overlapChars(), budget - 1));
        return splitter.splitText(block);
    }

    /** Paragraphs separated by blank lines, except that a fenced code block is one block whatever it holds. */
    private static List<String> blocks(String body) {
        List<String> blocks = new ArrayList<>();
        StringBuilder current = new StringBuilder();
        String fence = null;
        for (String line : body.split("\n", -1)) {
            if (fence == null) {
                String opened = fenceOf(line);
                if (opened != null) {
                    flush(current, blocks);
                    fence = opened;
                    current.append(line);
                    continue;
                }
                if (line.isBlank()) {
                    flush(current, blocks);
                    continue;
                }
            } else if (closes(line, fence)) {
                current.append('\n').append(line);
                flush(current, blocks);
                fence = null;
                continue;
            }
            if (!current.isEmpty()) {
                current.append('\n');
            }
            current.append(line);
        }
        flush(current, blocks); // an unclosed fence runs to the end of the section, as in CommonMark
        return blocks;
    }

    private static void flush(StringBuilder current, List<String> blocks) {
        String block = current.toString().strip();
        if (!block.isEmpty()) {
            blocks.add(block);
        }
        current.setLength(0);
    }

    /** Splits the text into sections at ATX and setext headings outside fenced code. */
    private static List<Section> sections(String text) {
        List<Section> sections = new ArrayList<>();
        List<String> path = new ArrayList<>();
        List<Integer> levels = new ArrayList<>();
        int level = 0;
        List<String> body = new ArrayList<>();
        String fence = null;

        for (String line : text.split("\r?\n", -1)) {
            if (fence != null) {
                body.add(line);
                if (closes(line, fence)) {
                    fence = null;
                }
                continue;
            }
            String opened = fenceOf(line);
            if (opened != null) {
                fence = opened;
                body.add(line);
                continue;
            }

            int headingLevel = 0;
            String title = null;
            Matcher atx = ATX.matcher(line);
            Matcher setext = SETEXT.matcher(line);
            if (atx.matches()) {
                headingLevel = atx.group(1).length();
                title = atx.group(2) == null ? "" : atx.group(2).strip();
            } else if (setext.matches() && endsWithParagraph(body)) {
                // The underlined paragraph (back to the previous blank line) is the heading text.
                int start = body.size();
                while (start > 0 && !body.get(start - 1).isBlank()) {
                    start--;
                }
                title = String.join(" ", body.subList(start, body.size()).stream().map(String::strip).toList());
                body.subList(start, body.size()).clear();
                headingLevel = setext.group(1).charAt(0) == '=' ? 1 : 2;
            }
            if (title == null) {
                body.add(line);
                continue;
            }

            sections.add(new Section(level, List.copyOf(path), String.join("\n", body).strip()));
            body.clear();
            while (!levels.isEmpty() && levels.get(levels.size() - 1) >= headingLevel) {
                levels.remove(levels.size() - 1);
                path.remove(path.size() - 1);
            }
            levels.add(headingLevel);
            path.add(title.isEmpty() ? "#".repeat(headingLevel) : title);
            level = headingLevel;
        }
        sections.add(new Section(level, List.copyOf(path), String.join("\n", body).strip()));
        // The text before the first heading is usually empty; it carries no path and would only add noise.
        if (sections.get(0).body().isEmpty() && sections.size() > 1) {
            sections.remove(0);
        }
        return sections;
    }

    /**
     * A setext underline needs a paragraph line right above it. Otherwise {@code ---} is a thematic break
     * and {@code ===} is plain text.
     */
    private static boolean endsWithParagraph(List<String> body) {
        if (body.isEmpty()) {
            return false;
        }
        String last = body.get(body.size() - 1);
        return !last.isBlank() && !last.stripLeading().startsWith("- ") && !last.stripLeading().startsWith("* ")
                && !last.stripLeading().startsWith(">");
    }

    private static String fenceOf(String line) {
        Matcher m = FENCE.matcher(line);
        return m.find() ? m.group(1) : null;
    }

    /** A fence closes with the same character, at least as long, and nothing after it. */
    private static boolean closes(String line, String fence) {
        String stripped = line.strip();
        if (stripped.length() < fence.length()) {
            return false;
        }
        char c = fence.charAt(0);
        for (int i = 0; i < stripped.length(); i++) {
            if (stripped.charAt(i) != c) {
                return false;
            }
        }
        return line.length() - line.stripLeading().length() <= 3;
    }

    /**
     * YAML front matter: {@code ---} on the first line, then {@code key: value} lines, closed by {@code ---}
     * or {@code ...} within {@value #MAX_FRONT_MATTER_LINES} lines. Anything else is left alone: a document
     * may well open with a horizontal rule, and silently dropping real text is worse than indexing some
     * metadata.
     */
    private static String stripFrontMatter(String text) {
        String t = text.startsWith("\uFEFF") ? text.substring(1) : text;
        List<String> lines = t.lines().limit(MAX_FRONT_MATTER_LINES + 1L).toList();
        if (lines.size() < 2 || !lines.get(0).strip().equals("---")) {
            return t;
        }
        boolean sawKey = false;
        for (int i = 1; i < lines.size(); i++) {
            String line = lines.get(i);
            String stripped = line.strip();
            if (stripped.equals("---") || stripped.equals("...")) {
                // "---" twice with nothing YAML-like between is two rules, not metadata.
                return sawKey ? String.join("\n", t.lines().skip(i + 1L).toList()).stripLeading() : t;
            }
            if (stripped.isEmpty() || stripped.startsWith("#")) {
                continue; // blank lines and YAML comments
            }
            if (YAML_KEY.matcher(line).find()) {
                sawKey = true;
            } else if (!sawKey || !(Character.isWhitespace(line.charAt(0)) || stripped.startsWith("- "))) {
                return t; // neither a key, a nested value nor a list item: not YAML
            }
        }
        return t;
    }
}
