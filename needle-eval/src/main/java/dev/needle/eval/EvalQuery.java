package dev.needle.eval;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * A query with relevance judgments at the <em>document</em> level.
 *
 * @param relevance document id to graded relevance (1 = relevant, higher = more relevant);
 *                  at least one document must have a grade above 0
 */
public record EvalQuery(String id, String query, Map<String, Integer> relevance) {

    private static final ObjectMapper JSON = new ObjectMapper();

    public EvalQuery {
        Objects.requireNonNull(id, "id");
        Objects.requireNonNull(query, "query");
        relevance = Map.copyOf(relevance);
        if (relevance.values().stream().noneMatch(g -> g > 0)) {
            throw new IllegalArgumentException("query '" + id + "' has no relevant documents");
        }
        if (relevance.values().stream().anyMatch(g -> g < 0)) {
            throw new IllegalArgumentException("query '" + id + "' has a negative relevance grade");
        }
    }

    /**
     * Loads queries from JSON Lines. Each line is either
     * <pre>{"id": "q1", "query": "...", "relevant": ["docA", "docB"]}</pre> (binary relevance) or
     * <pre>{"id": "q1", "query": "...", "relevant": {"docA": 2, "docB": 1}}</pre> (graded).
     * {@code id} is optional and defaults to the line number. Blank lines are ignored.
     */
    public static List<EvalQuery> loadJsonl(Path file) {
        List<String> lines;
        try {
            lines = Files.readAllLines(file);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        List<EvalQuery> queries = new ArrayList<>();
        for (int i = 0; i < lines.size(); i++) {
            String line = lines.get(i);
            if (line.isBlank()) {
                continue;
            }
            try {
                queries.add(parse(JSON.readTree(line), Integer.toString(i + 1)));
            } catch (IOException | RuntimeException e) {
                throw new IllegalArgumentException(file + ":" + (i + 1) + ": " + e.getMessage(), e);
            }
        }
        if (queries.isEmpty()) {
            throw new IllegalArgumentException(file + " contains no queries");
        }
        return queries;
    }

    private static EvalQuery parse(JsonNode node, String defaultId) {
        if (!node.hasNonNull("query")) {
            throw new IllegalArgumentException("missing \"query\"");
        }
        JsonNode rel = node.get("relevant");
        Map<String, Integer> relevance = new LinkedHashMap<>();
        if (rel != null && rel.isArray()) {
            rel.forEach(d -> relevance.put(d.asText(), 1));
        } else if (rel != null && rel.isObject()) {
            rel.fields().forEachRemaining(e -> relevance.put(e.getKey(), e.getValue().asInt()));
        } else {
            throw new IllegalArgumentException("\"relevant\" must be an array of document ids or an object of id -> grade");
        }
        return new EvalQuery(node.hasNonNull("id") ? node.get("id").asText() : defaultId,
                node.get("query").asText(), relevance);
    }
}
