package dev.needle.core.links;

import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.text.Normalizer;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Links between documents, read from Markdown {@code [text](target)} links. Document ids are taken to be
 * paths with {@code /} separators (as {@code FileSystemSource} makes them), so a relative target resolves
 * against the linking document's directory. External URLs, same-page anchors and images are not links
 * between documents.
 */
public final class MarkdownLinks {

    /** A resolved link: the target path (not yet checked against the index) and an optional anchor. */
    public record Link(String path, String anchor) {

        /** Stored form, {@code path#anchor} or {@code path}. */
        public String encode() {
            return anchor.isEmpty() ? path : path + "#" + anchor;
        }

        public static Link decode(String stored) {
            int hash = stored.indexOf('#');
            return hash < 0 ? new Link(stored, "") : new Link(stored.substring(0, hash), stored.substring(hash + 1));
        }
    }

    private static final Pattern LINK = Pattern.compile("(?<!!)\\[[^\\]]*]\\(\\s*<?([^)\\s>]+)>?(?:\\s+\"[^\"]*\")?\\s*\\)");
    private static final Pattern SCHEME = Pattern.compile("^[A-Za-z][A-Za-z0-9+.-]*:");

    private MarkdownLinks() {}

    /** Distinct links in {@code text}, resolved against {@code fromDocId}, in order of appearance. */
    public static List<Link> extract(String text, String fromDocId) {
        Set<Link> links = new LinkedHashSet<>();
        Matcher m = LINK.matcher(text);
        while (m.find()) {
            String target = m.group(1);
            if (SCHEME.matcher(target).find() || target.startsWith("#") || target.startsWith("//")) {
                continue;                                       // external, same page, or protocol-relative
            }
            int hash = target.indexOf('#');
            String path = hash < 0 ? target : target.substring(0, hash);
            String anchor = hash < 0 ? "" : target.substring(hash + 1);
            int query = path.indexOf('?');
            if (query >= 0) {
                path = path.substring(0, query);
            }
            String resolved = resolve(fromDocId, decode(path));
            if (resolved != null && !resolved.isEmpty()) {
                links.add(new Link(resolved, anchor));
            }
        }
        return new ArrayList<>(links);
    }

    /** {@code target} relative to the directory of {@code fromDocId}; a leading '/' means the corpus root. */
    static String resolve(String fromDocId, String target) {
        Deque<String> parts = new ArrayDeque<>();
        if (!target.startsWith("/")) {
            String[] from = fromDocId.split("/");
            for (int i = 0; i < from.length - 1; i++) {
                parts.addLast(from[i]);
            }
        }
        for (String p : target.split("/")) {
            if (p.isEmpty() || p.equals(".")) {
                continue;
            }
            if (p.equals("..")) {
                if (parts.isEmpty()) {
                    return null;                                // escapes the corpus root
                }
                parts.removeLast();
            } else {
                parts.addLast(p);
            }
        }
        return String.join("/", parts);
    }

    /**
     * The document ids a link path may name: the path itself, with {@code .md}, or a directory's
     * {@code index.md} / {@code README.md} (as static-site generators map them).
     */
    public static List<String> candidates(String path) {
        String p = path.endsWith("/") ? path.substring(0, path.length() - 1) : path;
        return List.of(p, p + ".md", p + "/index.md", p + "/README.md");
    }

    /**
     * The form in which an anchor and a heading slug are compared: generators disagree on hyphens at the
     * ends and in runs ({@code `--locked`} is {@code #-locked} in MkDocs, {@code #--locked} on GitHub), so
     * runs collapse to one hyphen and hyphens at either end are dropped, on both sides.
     */
    public static String anchorKey(String anchorOrSlug) {
        return decode(anchorOrSlug).toLowerCase(Locale.ROOT).replaceAll("-+", "-").replaceAll("^-|-$", "");
    }

    /**
     * Percent-decodes a link part, keeping it as written when the escapes are malformed ({@code 100%.md}):
     * links come from untrusted files, so one bad link must not fail indexing or a search.
     */
    static String decode(String s) {
        try {
            return URLDecoder.decode(s.replace("+", "%2B"), StandardCharsets.UTF_8);
        } catch (IllegalArgumentException e) {
            return s;
        }
    }

    /** The anchor a heading gets in common static-site generators (Python-Markdown / MkDocs, GitHub). */
    public static String slug(String heading) {
        String ascii = Normalizer.normalize(heading, Normalizer.Form.NFKD).replaceAll("\\p{M}", "");
        return ascii.toLowerCase(Locale.ROOT)
                .replaceAll("[`*]", "")                         // code and emphasis markers
                .replaceAll("(?<![\\p{L}\\p{N}])_+|_+(?![\\p{L}\\p{N}])", "")   // _emphasis_, not UV_CACHE_DIR
                .replaceAll("[^\\p{L}\\p{N}_\\s-]", "")          // like Python-Markdown's [^\\w\\s-]: keeps _
                .strip()
                .replaceAll("[\\s-]+", "-");
    }
}
