package dev.needle.embed;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import dev.needle.api.model.Hit;
import dev.needle.api.spi.Reranker;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Cross-encoder reranking through a remote {@code /rerank} endpoint with the request/response shape
 * shared by Cohere v2, Jina and vLLM (its Cohere/Jina-compatible endpoints). Note that Hugging Face
 * text-embeddings-inference (TEI) uses a different shape ({@code texts} in, a top-level array out) and is
 * not supported:
 * <pre>
 * POST {"model": "...", "query": "...", "documents": ["...", ...], "top_n": N}
 * -> {"results": [{"index": 0, "relevance_score": 0.93}, ...]}
 * </pre>
 * The full endpoint URL is configured explicitly because providers differ in path
 * (e.g. {@code https://api.cohere.com/v2/rerank}, {@code https://api.jina.ai/v1/rerank}).
 */
public final class HttpReranker implements Reranker {

    private static final ObjectMapper JSON = new ObjectMapper();

    private final HttpClient http = HttpJson.newClient();
    private final URI endpoint;
    private final String model;
    private final String apiKey;

    private HttpReranker(Builder b) {
        this.endpoint = URI.create(Objects.requireNonNull(b.url, "url"));
        this.model = Objects.requireNonNull(b.model, "model");
        this.apiKey = b.apiKey;
    }

    public static Builder builder() {
        return new Builder();
    }

    @Override
    public List<Hit> rerank(String query, List<Hit> candidates, int limit) {
        if (candidates.isEmpty()) {
            return List.of();
        }
        ObjectNode body = JSON.createObjectNode().put("model", model).put("query", query).put("top_n", limit);
        ArrayNode docs = body.putArray("documents");
        candidates.forEach(h -> docs.add(h.chunk().text()));

        String response = HttpJson.post(http, endpoint, apiKey, body.toString(), "Rerank request",
                RerankException::new);
        try {
            return parse(response, candidates, limit);
        } catch (IOException e) {
            throw new RerankException("Unreadable rerank response: " + e.getMessage(), e);
        }
    }

    private static List<Hit> parse(String response, List<Hit> candidates, int limit) throws IOException {
        JsonNode results = JSON.readTree(response).path("results");
        if (!results.isArray()) {
            throw new RerankException("Rerank response has no \"results\" array: " + HttpJson.abbreviate(response), null);
        }
        Map<Integer, Double> scores = new LinkedHashMap<>();
        for (JsonNode r : results) {
            int idx = r.path("index").asInt(-1);
            if (idx < 0 || idx >= candidates.size() || !r.path("relevance_score").isNumber()) {
                throw new RerankException("Malformed rerank result: " + HttpJson.abbreviate(r.toString()), null);
            }
            if (scores.put(idx, r.get("relevance_score").asDouble()) != null) {
                throw new RerankException("Duplicate rerank index " + idx + " in response", null);
            }
        }
        List<Map.Entry<Integer, Double>> ordered = new ArrayList<>(scores.entrySet());
        // Stable on ties: earlier fused rank wins.
        ordered.sort(Map.Entry.<Integer, Double>comparingByValue().reversed().thenComparing(Map.Entry.comparingByKey()));

        List<Hit> out = new ArrayList<>();
        for (Map.Entry<Integer, Double> e : ordered.subList(0, Math.min(limit, ordered.size()))) {
            Hit original = candidates.get(e.getKey());
            Map<String, Integer> ranks = new LinkedHashMap<>(original.stageRanks());
            ranks.put("rerank", out.size() + 1);
            out.add(new Hit(original.chunk(), e.getValue(), ranks));
        }
        return out;
    }

    public static final class Builder {
        private String url;
        private String model;
        private String apiKey;

        /** Full rerank endpoint URL, e.g. {@code https://api.jina.ai/v1/rerank}. */
        public Builder url(String url) {
            this.url = url;
            return this;
        }

        public Builder model(String model) {
            this.model = model;
            return this;
        }

        public Builder apiKey(String apiKey) {
            this.apiKey = apiKey;
            return this;
        }

        public HttpReranker build() {
            return new HttpReranker(this);
        }
    }
}
