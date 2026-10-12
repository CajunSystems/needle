package dev.needle.server;

import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.databind.JsonNode;
import dev.needle.api.model.Chunk;
import dev.needle.api.model.Document;
import dev.needle.api.model.Hit;
import dev.needle.api.model.HitContext;
import dev.needle.api.model.SearchMode;
import dev.needle.api.model.SearchRequest;
import dev.needle.api.model.SearchResult;
import dev.needle.core.Needle;
import dev.needle.core.agent.DeepSearch;
import dev.needle.core.chunk.FormatAwareChunker;
import dev.needle.core.context.ContextExpander;
import dev.needle.ingest.HtmlToMarkdown;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/**
 * The API's operations, without HTTP: request bodies in, response bodies out, refusals as
 * {@link ApiException}. Field names are snake_case on the wire.
 */
final class Api {

    static final int MAX_TOP_K = 100;

    private static final List<String> CONTEXT_FIELDS = List.of("mode", "neighbours", "max_chars");

    /** {@code POST /v1/search}. Absent fields take the defaults documented in docs/api.md. */
    record SearchBody(String query, Integer topK, String mode, Map<String, String> filters, Boolean onePerDocument,
            Boolean followLinks, Boolean rerank, Boolean rewrite, JsonNode context, String depth, Boolean explain) {}

    /** {@code PUT /v1/document}. */
    record DocumentBody(String text, Map<String, String> metadata, String format) {}

    @JsonInclude(JsonInclude.Include.NON_NULL)
    record HitView(String document, String chunk, int ordinal, double score, String text, String context,
            Map<String, String> metadata, Map<String, Integer> ranks) {}

    record StageView(String name, double ms, int results) {}

    @JsonInclude(JsonInclude.Include.NON_NULL)
    record SearchView(List<HitView> hits, List<StageView> trace) {}

    record Health(String status, String version, long documents, long chunks, boolean semantic, String embedder,
            boolean links, boolean writable, boolean rerank, boolean rewrite, boolean deep) {}

    private final Needle needle;
    private final DeepSearch deep;
    private final boolean writable;
    private final String version;

    Api(Needle needle, DeepSearch deep, boolean writable, String version) {
        this.needle = needle;
        this.deep = deep;
        this.writable = writable;
        this.version = version;
    }

    /** A read-only server picks up what an indexer committed since the last request. */
    private void refresh() {
        if (!writable) {
            needle.refresh();
        }
    }

    Health health() {
        refresh();
        return new Health("ok", version, needle.documentIds().size(), needle.chunkCount(),
                needle.semanticSearchAvailable(), needle.indexedEmbedderFingerprint(), needle.hasLinkData(), writable,
                needle.hasReranker(), needle.hasQueryRewriter(), deep != null);
    }

    SearchView search(SearchBody b) {
        if (b == null || b.query() == null || b.query().isBlank()) {
            throw ApiException.badRequest("query is required");
        }
        int topK = b.topK() == null ? 10 : b.topK();
        if (topK < 1 || topK > MAX_TOP_K) {
            throw ApiException.badRequest("top_k must be between 1 and " + MAX_TOP_K);
        }
        SearchMode mode = switch (Objects.requireNonNullElse(b.mode(), "hybrid").toLowerCase(Locale.ROOT)) {
            case "hybrid" -> SearchMode.HYBRID;
            case "lexical" -> SearchMode.LEXICAL;
            case "semantic" -> SearchMode.SEMANTIC;
            default -> throw ApiException.badRequest("mode must be hybrid, lexical or semantic");
        };
        // An explicit true for a stage the server does not have is refused, not ignored.
        if (Boolean.TRUE.equals(b.rerank()) && !needle.hasReranker()) {
            throw ApiException.badRequest("rerank: this server has no reranker (start it with --reranker)");
        }
        if (Boolean.TRUE.equals(b.rewrite()) && !needle.hasQueryRewriter()) {
            throw ApiException.badRequest("rewrite: this server has no query rewriter (start it with --rewriter)");
        }
        String depth = Objects.requireNonNullElse(b.depth(), "fast").toLowerCase(Locale.ROOT);
        if (!List.of("fast", "deep", "auto").contains(depth)) {
            throw ApiException.badRequest("depth must be fast, deep or auto");
        }
        if (!depth.equals("fast") && deep == null) {
            throw ApiException.badRequest("depth " + depth + ": this server has no agent (start it with --deep)");
        }
        SearchRequest request = new SearchRequest(b.query(), topK, mode, b.filters(),
                !Boolean.FALSE.equals(b.rerank()), !Boolean.FALSE.equals(b.onePerDocument()),
                !Boolean.FALSE.equals(b.rewrite()), context(b.context()), Boolean.TRUE.equals(b.followLinks()));

        refresh();
        SearchResult result;
        try {
            result = switch (depth) {
                case "deep" -> deep.search(request);
                case "auto" -> deep.searchAuto(request);
                default -> needle.search(request);
            };
        } catch (IllegalArgumentException | IllegalStateException e) {
            // Requests the index cannot serve: semantic on a lexical-only index, links without link data, ...
            throw ApiException.badRequest(e.getMessage());
        }
        boolean explain = Boolean.TRUE.equals(b.explain());
        List<HitView> hits = new ArrayList<>(result.hits().size());
        for (Hit h : result.hits()) {
            hits.add(new HitView(h.chunk().docId(), h.chunk().id(), h.chunk().ordinal(), h.score(), h.chunk().text(),
                    h.context(), h.chunk().metadata(), explain ? h.stageRanks() : null));
        }
        List<StageView> trace = !explain ? null : result.trace().stages().stream()
                .map(s -> new StageView(s.name(), s.elapsed().toNanos() / 1e6, s.resultCount())).toList();
        return new SearchView(hits, trace);
    }

    /** {@code "neighbours"}, {@code "section"}, or {@code {"mode": ..., "neighbours": n, "max_chars": n}}. */
    private static HitContext context(JsonNode node) {
        if (node == null || node.isNull()) {
            return HitContext.NONE;
        }
        String mode;
        int neighbours = 1;
        int maxChars = HitContext.DEFAULT_MAX_CHARS;
        if (node.isTextual()) {
            mode = node.asText();
        } else if (node.isObject()) {
            // Read by hand, so checked by hand: an unknown or inapplicable key is refused, as at the top level.
            for (java.util.Iterator<String> it = node.fieldNames(); it.hasNext(); ) {
                String field = it.next();
                if (!CONTEXT_FIELDS.contains(field)) {
                    throw ApiException.badRequest("unknown field \"context." + field + "\"; known fields: "
                            + CONTEXT_FIELDS);
                }
            }
            mode = node.path("mode").asText("neighbours");
            boolean byNeighbours = mode.equalsIgnoreCase("neighbours") || mode.equalsIgnoreCase("neighbors");
            if (node.has("neighbours")) {
                if (!byNeighbours) {
                    throw ApiException.badRequest("context.neighbours only applies to mode neighbours");
                }
                neighbours = positive(node.get("neighbours"), "context.neighbours");
            }
            if (node.has("max_chars")) {
                if (mode.equalsIgnoreCase("none")) {
                    throw ApiException.badRequest("context.max_chars has no effect with mode none");
                }
                maxChars = positive(node.get("max_chars"), "context.max_chars");
            }
        } else {
            throw ApiException.badRequest("context must be \"none\", \"neighbours\", \"section\" or an object");
        }
        return switch (mode.toLowerCase(Locale.ROOT)) {
            case "none" -> HitContext.NONE;
            case "neighbours", "neighbors" -> HitContext.neighbours(neighbours).withMaxChars(maxChars);
            case "section" -> HitContext.section().withMaxChars(maxChars);
            default -> throw ApiException.badRequest("context.mode must be none, neighbours or section");
        };
    }

    private static int positive(JsonNode n, String name) {
        if (!n.canConvertToInt() || !n.isIntegralNumber() || n.asInt() < 1) {
            throw ApiException.badRequest(name + " must be a whole number >= 1");
        }
        return n.asInt();
    }

    Map<String, Object> documents() {
        refresh();
        return Map.of("documents", needle.documentIds().stream().sorted().toList());
    }

    Map<String, Object> document(String id) {
        refresh();
        List<Chunk> chunks = needle.documentChunks(requireId(id));
        if (chunks.isEmpty()) {
            throw new ApiException(404, "no document " + id);
        }
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("id", id);
        out.put("text", ContextExpander.join(chunks));
        out.put("chunks", chunks.size());
        out.put("metadata", chunks.get(0).metadata());
        return out;
    }

    Map<String, Object> put(String id, DocumentBody b) {
        requireWritable();
        requireId(id);
        if (b == null || b.text() == null) {
            throw ApiException.badRequest("text is required");
        }
        Map<String, String> metadata = new LinkedHashMap<>(b.metadata() == null ? Map.of() : b.metadata());
        String ext = id.toLowerCase(Locale.ROOT);   // README.MD is Markdown, as for `needle index`
        String format = Objects.requireNonNullElse(b.format(),
                ext.endsWith(".md") || ext.endsWith(".markdown") ? "markdown"
                        : ext.endsWith(".html") || ext.endsWith(".htm") ? "html" : "text").toLowerCase(Locale.ROOT);
        String text = b.text();
        switch (format) {
            case "markdown", "text" -> metadata.put(FormatAwareChunker.FORMAT, format);
            case "html" -> {
                // As `needle index` does: HTML becomes Markdown, so its headings structure the chunks.
                HtmlToMarkdown.Result html = HtmlToMarkdown.convert(text);
                text = html.markdown();
                metadata.put(FormatAwareChunker.FORMAT, "markdown");
                if (html.title() != null && !metadata.containsKey("title")) {
                    metadata.put("title", html.title());
                }
            }
            default -> throw ApiException.badRequest("format must be markdown, html or text");
        }
        if (text.isBlank()) {
            // Indexing nothing would quietly delete an existing document under this id.
            throw ApiException.badRequest("text is empty" + (format.equals("html") ? " after converting the HTML" : "")
                    + "; to remove a document, DELETE it");
        }
        needle.index(new Document(id, text, metadata));
        return Map.of("id", id, "chunks", needle.documentChunks(id).size());
    }

    Map<String, Object> delete(String id) {
        requireWritable();
        if (needle.documentChunks(requireId(id)).isEmpty()) {
            throw new ApiException(404, "no document " + id);
        }
        needle.delete(id);
        return Map.of("id", id, "deleted", true);
    }

    private void requireWritable() {
        if (!writable) {
            throw new ApiException(403, "this server is read-only (start it with --writable to add and delete documents)");
        }
    }

    private static String requireId(String id) {
        if (id == null || id.isBlank()) {
            throw ApiException.badRequest("the id query parameter is required, e.g. ?id=guide/install.md");
        }
        return id;
    }
}
