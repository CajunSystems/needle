package dev.needle.embed;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import dev.needle.api.spi.Embedder;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;

/**
 * Embedder for any server speaking the OpenAI {@code POST /embeddings} protocol:
 * OpenAI, Ollama ({@code http://localhost:11434/v1}), vLLM, LiteLLM, Azure, etc.
 */
public final class OpenAiCompatibleEmbedder implements Embedder {

    private static final ObjectMapper JSON = new ObjectMapper();
    private static final int MAX_ATTEMPTS = 4;

    private final HttpClient http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(10)).build();
    private final URI endpoint;
    private final String model;
    private final String apiKey;
    private final Integer requestedDimensions;
    private final String queryPrefix;
    private final String documentPrefix;
    private volatile int dimensions;

    private OpenAiCompatibleEmbedder(Builder b) {
        String base = Objects.requireNonNull(b.baseUrl, "baseUrl").replaceAll("/+$", "");
        this.endpoint = URI.create(base + "/embeddings");
        this.model = Objects.requireNonNull(b.model, "model");
        this.apiKey = b.apiKey;
        this.requestedDimensions = b.dimensions;
        this.queryPrefix = b.queryPrefix;
        this.documentPrefix = b.documentPrefix;
        this.dimensions = b.dimensions == null ? 0 : b.dimensions;
    }

    public static Builder builder() {
        return new Builder();
    }

    @Override
    public int dimensions() {
        if (dimensions == 0) {
            // Not configured: probe the model once.
            dimensions = request(List.of("dimension probe")).get(0).length;
        }
        return dimensions;
    }

    @Override
    public float[] embedQuery(String query) {
        return request(List.of(queryPrefix + query)).get(0);
    }

    @Override
    public List<float[]> embedDocuments(List<String> texts) {
        return request(texts.stream().map(t -> documentPrefix + t).toList());
    }

    private List<float[]> request(List<String> inputs) {
        ObjectNode body = JSON.createObjectNode().put("model", model);
        ArrayNode in = body.putArray("input");
        inputs.forEach(in::add);
        if (requestedDimensions != null) {
            body.put("dimensions", requestedDimensions);
        }

        HttpRequest.Builder req = HttpRequest.newBuilder(endpoint)
                .timeout(Duration.ofSeconds(60))
                .header("Content-Type", "application/json");
        if (apiKey != null && !apiKey.isBlank()) {
            req.header("Authorization", "Bearer " + apiKey);
        }
        HttpRequest httpRequest = req.POST(HttpRequest.BodyPublishers.ofString(body.toString())).build();

        for (int attempt = 1; ; attempt++) {
            try {
                HttpResponse<String> res = http.send(httpRequest, HttpResponse.BodyHandlers.ofString());
                int status = res.statusCode();
                if (status == 429 || status >= 500) {
                    if (attempt < MAX_ATTEMPTS) {
                        Thread.sleep(250L << attempt);
                        continue;
                    }
                }
                if (status / 100 != 2) {
                    throw new EmbeddingException("Embedding request failed: HTTP " + status + " " + res.body());
                }
                return parse(res.body(), inputs.size(), dimensions);
            } catch (IOException e) {
                if (attempt >= MAX_ATTEMPTS) {
                    throw new EmbeddingException("Embedding request failed: " + e.getMessage(), e);
                }
                sleepQuietly(250L << attempt);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new EmbeddingException("Interrupted while embedding", e);
            }
        }
    }

    private static void sleepQuietly(long millis) {
        try {
            Thread.sleep(millis);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new EmbeddingException("Interrupted while embedding", e);
        }
    }

    /** @param expectedDims required vector length, or 0 if not yet known (probe) */
    private static List<float[]> parse(String body, int expected, int expectedDims) throws IOException {
        JsonNode data = JSON.readTree(body).path("data");
        if (!data.isArray() || data.size() != expected) {
            throw new EmbeddingException("Expected " + expected + " embeddings in response, got: " + body);
        }
        float[][] out = new float[expected][];
        for (JsonNode item : data) {
            int idx = item.path("index").asInt(-1);
            JsonNode emb = item.path("embedding");
            if (idx < 0 || idx >= expected || !emb.isArray()) {
                throw new EmbeddingException("Malformed embedding response: " + body);
            }
            if (out[idx] != null) {
                throw new EmbeddingException("Duplicate embedding index " + idx + " in response: " + body);
            }
            if (expectedDims != 0 && emb.size() != expectedDims) {
                throw new EmbeddingException("Server returned " + emb.size() + "-dimensional vectors but "
                        + expectedDims + " were expected. The server may be ignoring the 'dimensions' request "
                        + "parameter (e.g. Ollama): set dimensions to the model's native size, or omit it.");
            }
            float[] v = new float[emb.size()];
            for (int i = 0; i < v.length; i++) {
                v[i] = (float) emb.get(i).asDouble();
            }
            out[idx] = v;
        }
        return Arrays.asList(out);
    }

    public static final class Builder {
        private String baseUrl = "https://api.openai.com/v1";
        private String model;
        private String apiKey;
        private Integer dimensions;
        private String queryPrefix = "";
        private String documentPrefix = "";

        public Builder baseUrl(String baseUrl) {
            this.baseUrl = baseUrl;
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

        /** Sent to the server as {@code dimensions} (OpenAI v3 models can shorten vectors). */
        public Builder dimensions(int dimensions) {
            this.dimensions = dimensions;
            return this;
        }

        /** Text prepended to queries, e.g. {@code "query: "} for e5 models. */
        public Builder queryPrefix(String prefix) {
            this.queryPrefix = prefix;
            return this;
        }

        /** Text prepended to documents, e.g. {@code "passage: "} for e5 models. */
        public Builder documentPrefix(String prefix) {
            this.documentPrefix = prefix;
            return this;
        }

        public OpenAiCompatibleEmbedder build() {
            return new OpenAiCompatibleEmbedder(this);
        }
    }
}
