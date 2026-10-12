package dev.needle.mcp;

import dev.needle.api.model.Chunk;
import dev.needle.api.model.Hit;
import dev.needle.api.model.HitContext;
import dev.needle.api.model.SearchMode;
import dev.needle.api.model.SearchRequest;
import dev.needle.api.model.SearchResult;
import dev.needle.core.Needle;
import dev.needle.core.agent.DeepSearch;
import dev.needle.core.context.ContextExpander;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * What the MCP tools do, without the protocol: argument checking, the search, and the text an agent reads.
 * Bad arguments are {@link IllegalArgumentException}s with a message meant for the agent.
 */
final class SearchTools {

    static final int MAX_TOP_K = 50;
    static final int DEFAULT_TOP_K = 5;
    static final int DEFAULT_DOCUMENT_CHARS = 20_000;
    static final int MAX_DOCUMENT_CHARS = 100_000;

    private final Needle needle;
    private final DeepSearch deep;      // null: only the fast depth is offered

    SearchTools(Needle needle, DeepSearch deep) {
        this.needle = needle;
        this.deep = deep;
    }

    boolean deepAvailable() {
        return deep != null;
    }

    /** JSON Schema of the search tool's arguments. */
    Map<String, Object> searchSchema() {
        Map<String, Object> props = new LinkedHashMap<>();
        props.put("query", Map.of("type", "string", "description", "What to search for, in words or as a question"));
        props.put("top_k", Map.of("type", "integer", "minimum", 1, "maximum", MAX_TOP_K,
                "description", "Number of results (default " + DEFAULT_TOP_K + ")"));
        props.put("mode", Map.of("type", "string", "enum", List.of("hybrid", "lexical", "semantic"),
                "description", "hybrid (default): keywords and meaning; lexical: exact words, identifiers; "
                        + "semantic: meaning only"));
        props.put("filters", Map.of("type", "object", "additionalProperties", Map.of("type", "string"),
                "description", "Exact metadata matches, e.g. {\"filename\": \"install.md\"}"));
        props.put("follow_links", Map.of("type", "boolean",
                "description", "Also rank pages the best results link to (default false)"));
        props.put("context", Map.of("type", "string", "enum", List.of("none", "neighbours", "section"),
                "description", "Text around each result: none (default), neighbours (adjacent chunks), "
                        + "section (the result's whole section)"));
        props.put("one_per_document", Map.of("type", "boolean",
                "description", "At most one result per document (default true)"));
        if (deep != null) {
            props.put("depth", Map.of("type", "string", "enum", List.of("fast", "deep", "auto"),
                    "description", "fast (default, milliseconds); deep: an LLM judges the results and searches "
                            + "again for what is missing (seconds, for questions spanning several pages); auto: "
                            + "deep only when the fast result looks unsure"));
        }
        return Map.of("type", "object", "properties", props, "required", List.of("query"));
    }

    Map<String, Object> readSchema() {
        return Map.of("type", "object", "properties", Map.of(
                        "document", Map.of("type", "string", "description", "A document id from search results"),
                        "max_chars", Map.of("type", "integer", "minimum", 1, "maximum", MAX_DOCUMENT_CHARS,
                                "description", "At most this many characters (default " + DEFAULT_DOCUMENT_CHARS + ")")),
                "required", List.of("document"));
    }

    String search(Map<String, Object> args) {
        String query = string(args, "query", null);
        if (query == null || query.isBlank()) {
            throw new IllegalArgumentException("query is required");
        }
        int topK = integer(args, "top_k", DEFAULT_TOP_K, MAX_TOP_K);
        SearchMode mode = switch (string(args, "mode", "hybrid").toLowerCase(Locale.ROOT)) {
            case "hybrid" -> SearchMode.HYBRID;
            case "lexical" -> SearchMode.LEXICAL;
            case "semantic" -> SearchMode.SEMANTIC;
            default -> throw new IllegalArgumentException("mode must be hybrid, lexical or semantic");
        };
        HitContext context = switch (string(args, "context", "none").toLowerCase(Locale.ROOT)) {
            case "none" -> HitContext.NONE;
            case "neighbours", "neighbors" -> HitContext.neighbours(1);
            case "section" -> HitContext.section();
            default -> throw new IllegalArgumentException("context must be none, neighbours or section");
        };
        String depth = string(args, "depth", "fast").toLowerCase(Locale.ROOT);
        if (!List.of("fast", "deep", "auto").contains(depth)) {
            throw new IllegalArgumentException("depth must be fast, deep or auto");
        }
        if (!depth.equals("fast") && deep == null) {
            throw new IllegalArgumentException("depth " + depth + " is not available: the server was started "
                    + "without an agent (needle mcp --deep)");
        }
        SearchRequest request = new SearchRequest(query, topK, mode, filters(args))
                .withGroupByDocument(bool(args, "one_per_document", true))
                .withFollowLinks(bool(args, "follow_links", false))
                .withContext(context);

        needle.refresh();   // a long-running server sees what was indexed since it started
        SearchResult result = switch (depth) {
            case "deep" -> deep.search(request);
            case "auto" -> deep.searchAuto(request);
            default -> needle.search(request);
        };
        return format(result.hits());
    }

    String read(Map<String, Object> args) {
        String document = string(args, "document", null);
        if (document == null || document.isBlank()) {
            throw new IllegalArgumentException("document is required");
        }
        int maxChars = integer(args, "max_chars", DEFAULT_DOCUMENT_CHARS, MAX_DOCUMENT_CHARS);
        needle.refresh();
        List<Chunk> chunks = needle.documentChunks(document);
        if (chunks.isEmpty()) {
            throw new IllegalArgumentException("no document " + document + " in the index");
        }
        // The whole document, from its first chunk outward, joined without the repetition chunking adds.
        ContextExpander expander = new ContextExpander(id -> chunks);
        Hit first = new Hit(chunks.get(0), 0, Map.of());
        String whole = expander.expand(List.of(first), HitContext.neighbours(chunks.size())
                .withMaxChars(Integer.MAX_VALUE)).get(0).text();
        if (whole.length() <= maxChars) {
            return document + "\n\n" + whole;
        }
        return document + "\n\n" + whole.substring(0, maxChars)
                + "\n\n[cut at " + maxChars + " of " + whole.length() + " characters; max_chars reads more]";
    }

    static String format(List<Hit> hits) {
        if (hits.isEmpty()) {
            return "No results.";
        }
        StringBuilder out = new StringBuilder();
        for (int i = 0; i < hits.size(); i++) {
            // A Markdown chunk's text starts with its heading path, so the header is just the document id.
            Hit h = hits.get(i);
            out.append(i + 1).append(". ").append(h.chunk().docId()).append('\n')
                    .append(h.text().strip()).append("\n\n");
        }
        return out.toString().strip();
    }

    private static String string(Map<String, Object> args, String name, String fallback) {
        Object v = args.get(name);
        if (v == null) {
            return fallback;
        }
        if (!(v instanceof String s)) {
            throw new IllegalArgumentException(name + " must be a string");
        }
        return s;
    }

    private static int integer(Map<String, Object> args, String name, int fallback, int max) {
        Object v = args.get(name);
        if (v == null) {
            return fallback;
        }
        if (!(v instanceof Number n) || n.doubleValue() != Math.rint(n.doubleValue())) {
            throw new IllegalArgumentException(name + " must be a whole number");
        }
        long value = n.longValue();
        if (value < 1 || value > max) {
            throw new IllegalArgumentException(name + " must be between 1 and " + max);
        }
        return (int) value;
    }

    private static boolean bool(Map<String, Object> args, String name, boolean fallback) {
        Object v = args.get(name);
        if (v == null) {
            return fallback;
        }
        if (!(v instanceof Boolean b)) {
            throw new IllegalArgumentException(name + " must be true or false");
        }
        return b;
    }

    private static Map<String, String> filters(Map<String, Object> args) {
        Object v = args.get("filters");
        if (v == null) {
            return Map.of();
        }
        if (!(v instanceof Map<?, ?> m)) {
            throw new IllegalArgumentException("filters must be an object of strings");
        }
        Map<String, String> out = new LinkedHashMap<>();
        for (Map.Entry<?, ?> e : m.entrySet()) {
            if (!(e.getKey() instanceof String k) || !(e.getValue() instanceof String val)) {
                throw new IllegalArgumentException("filters must be an object of strings");
            }
            out.put(k, val);
        }
        return out;
    }
}
