package dev.needle.eval;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.Set;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * A query with relevance judgments at the <em>document</em> level, and optionally at the passage level.
 *
 * @param relevance document id to graded relevance (1 = relevant, higher = more relevant);
 *                  at least one document must have a grade above 0
 * @param answers   short phrases that make up the answer (may be empty); {@code answer@k} is the share of
 *                  them that appear in the text the top k results return, which measures whether results
 *                  carry the answer and not just point at the right document
 */
public record EvalQuery(String id, String query, Map<String, Integer> relevance, List<String> answers) {

    private static final ObjectMapper JSON = new ObjectMapper();

    public EvalQuery {
        Objects.requireNonNull(id, "id");
        Objects.requireNonNull(query, "query");
        relevance = Map.copyOf(relevance);
        answers = answers == null ? List.of() : List.copyOf(answers);
        if (answers.stream().anyMatch(a -> Metrics.normalize(a).isEmpty())) {
            // "__" or "**" is not blank but matches everything once normalised.
            throw new IllegalArgumentException("query '" + id + "' has an answer that is empty once normalised");
        }
        if (relevance.values().stream().noneMatch(g -> g > 0)) {
            throw new IllegalArgumentException("query '" + id + "' has no relevant documents");
        }
        if (relevance.values().stream().anyMatch(g -> g < 0)) {
            throw new IllegalArgumentException("query '" + id + "' has a negative relevance grade");
        }
    }

    /** A query judged at the document level only. */
    public EvalQuery(String id, String query, Map<String, Integer> relevance) {
        this(id, query, relevance, List.of());
    }

    /**
     * Loads queries from JSON Lines. Each line is either
     * <pre>{"id": "q1", "query": "...", "relevant": ["docA", "docB"]}</pre> (binary relevance) or
     * <pre>{"id": "q1", "query": "...", "relevant": {"docA": 2, "docB": 1}}</pre> (graded).
     * {@code id} is optional and defaults to the line number. An optional {@code "answers": ["phrase", ...]}
     * adds passage-level judgments. Other fields are ignored. Blank lines are ignored.
     */
    public static List<EvalQuery> loadJsonl(Path file) {
        List<String> lines;
        try {
            lines = Files.readAllLines(file);
        } catch (NoSuchFileException e) {
            throw new IllegalArgumentException("Queries file not found: " + file, e);
        } catch (IOException e) {
            // For NoSuchFileException the message is just the path, so only other errors add detail.
            throw new IllegalArgumentException("Cannot read queries file " + file + ": " + e.getMessage(), e);
        }
        List<EvalQuery> queries = new ArrayList<>();
        Set<String> ids = new HashSet<>();
        for (int i = 0; i < lines.size(); i++) {
            String line = lines.get(i);
            if (line.isBlank()) {
                continue;
            }
            try {
                EvalQuery q = parse(JSON.readTree(line), Integer.toString(i + 1));
                if (!ids.add(q.id())) {
                    throw new IllegalArgumentException("duplicate id '" + q.id() + "'");
                }
                queries.add(q);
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
        if (!node.isObject()) {
            throw new IllegalArgumentException("each line must be a JSON object");
        }
        if (!node.hasNonNull("query") || !node.get("query").isTextual() || node.get("query").asText().isBlank()) {
            throw new IllegalArgumentException("\"query\" must be a non-empty string");
        }
        String id = defaultId;
        if (node.hasNonNull("id")) {
            if (!node.get("id").isTextual() && !node.get("id").isIntegralNumber()) {
                throw new IllegalArgumentException("\"id\" must be a string or integer");
            }
            id = node.get("id").asText();
        }
        JsonNode rel = node.get("relevant");
        Map<String, Integer> relevance = new LinkedHashMap<>();
        if (rel != null && rel.isArray()) {
            for (JsonNode d : rel) {
                if (!d.isTextual()) {
                    throw new IllegalArgumentException("\"relevant\" array entries must be document id strings, got " + d);
                }
                relevance.put(d.asText(), 1);
            }
        } else if (rel != null && rel.isObject()) {
            for (var e = rel.fields(); e.hasNext();) {
                var entry = e.next();
                if (!entry.getValue().isIntegralNumber()) {
                    throw new IllegalArgumentException("relevance grade for '" + entry.getKey()
                            + "' must be an integer, got " + entry.getValue());
                }
                relevance.put(entry.getKey(), entry.getValue().asInt());
            }
        } else {
            throw new IllegalArgumentException("\"relevant\" must be an array of document ids or an object of id -> grade");
        }
        List<String> answers = new ArrayList<>();
        JsonNode ans = node.get("answers");
        if (ans != null && !ans.isNull()) {
            if (!ans.isArray()) {
                throw new IllegalArgumentException("\"answers\" must be an array of strings");
            }
            for (JsonNode a : ans) {
                if (!a.isTextual()) {
                    throw new IllegalArgumentException("\"answers\" entries must be strings, got " + a);
                }
                answers.add(a.asText());
            }
        }
        return new EvalQuery(id, node.get("query").asText(), relevance, answers);
    }

    /** Relevant document ids (grade above 0) across all queries that are not in {@code knownDocs}. */
    public static Set<String> unknownDocuments(List<EvalQuery> queries, Set<String> knownDocs) {
        Set<String> unknown = new LinkedHashSet<>();
        for (EvalQuery q : queries) {
            q.relevance().forEach((doc, grade) -> {
                if (grade > 0 && !knownDocs.contains(doc)) {
                    unknown.add(doc);
                }
            });
        }
        return unknown;
    }
}
