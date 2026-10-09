package dev.needle.embed;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sun.net.httpserver.HttpServer;
import dev.needle.api.model.Chunk;
import dev.needle.api.model.Hit;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

class HttpRerankerTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    private HttpServer server;
    private final List<JsonNode> requests = new CopyOnWriteArrayList<>();
    private final List<String> auth = new CopyOnWriteArrayList<>();
    private final AtomicInteger transientFailures = new AtomicInteger();
    private volatile String response;
    private volatile int errorStatus;

    @BeforeEach
    void start() throws Exception {
        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/rerank", exchange -> {
            requests.add(JSON.readTree(exchange.getRequestBody().readAllBytes()));
            auth.add(String.valueOf(exchange.getRequestHeaders().getFirst("Authorization")));
            if (transientFailures.getAndDecrement() > 0) {
                exchange.sendResponseHeaders(503, -1);
                exchange.close();
                return;
            }
            byte[] out = response.getBytes(StandardCharsets.UTF_8);
            exchange.sendResponseHeaders(errorStatus == 0 ? 200 : errorStatus, out.length);
            exchange.getResponseBody().write(out);
            exchange.close();
        });
        server.start();
    }

    @AfterEach
    void stop() {
        server.stop(0);
    }

    private HttpReranker reranker() {
        return HttpReranker.builder().url("http://127.0.0.1:" + server.getAddress().getPort() + "/rerank")
                .model("m").apiKey("secret").build();
    }

    private static Hit hit(String id, Map<String, Integer> ranks) {
        return new Hit(new Chunk(id, id, 0, "text of " + id, Map.of()), 0.1, ranks);
    }

    private static List<Hit> candidates() {
        return List.of(hit("a", Map.of("lexical", 1)), hit("b", Map.of("lexical", 2, "semantic", 1)), hit("c", Map.of()));
    }

    @Test
    void reordersByRelevanceKeepsStageRanksAndAddsTheRerankRank() {
        response = "{\"results\":[{\"index\":0,\"relevance_score\":0.2},{\"index\":2,\"relevance_score\":0.9},"
                + "{\"index\":1,\"relevance_score\":0.5}]}";

        List<Hit> out = reranker().rerank("the query", candidates(), 3);

        assertEquals(List.of("c", "b", "a"), out.stream().map(h -> h.chunk().id()).toList());
        assertEquals(0.9, out.get(0).score(), 1e-12);
        assertEquals(Map.of("lexical", 2, "semantic", 1, "rerank", 2), out.get(1).stageRanks());

        JsonNode req = requests.get(0);
        assertEquals("m", req.get("model").asText());
        assertEquals("the query", req.get("query").asText());
        assertEquals(3, req.get("top_n").asInt());
        assertEquals("text of a", req.get("documents").get(0).asText());
        assertEquals("Bearer secret", auth.get(0));
    }

    @Test
    void honoursLimitAndDropsCandidatesTheServerOmitted() {
        response = "{\"results\":[{\"index\":1,\"relevance_score\":0.7},{\"index\":0,\"relevance_score\":0.6}]}";
        assertEquals(List.of("b"), reranker().rerank("q", candidates(), 1).stream().map(h -> h.chunk().id()).toList());
        assertEquals(List.of("b", "a"), reranker().rerank("q", candidates(), 5).stream().map(h -> h.chunk().id()).toList());
    }

    @Test
    void tiesKeepTheFusedOrder() {
        response = "{\"results\":[{\"index\":1,\"relevance_score\":0.5},{\"index\":0,\"relevance_score\":0.5}]}";
        assertEquals(List.of("a", "b"), reranker().rerank("q", candidates(), 2).stream().map(h -> h.chunk().id()).toList());
    }

    @Test
    void noCandidatesMeansNoRequest() {
        assertTrue(reranker().rerank("q", List.of(), 5).isEmpty());
        assertTrue(requests.isEmpty());
    }

    @Test
    void malformedResponsesAreRerankExceptions() {
        for (String bad : new String[] {
                "{}",
                "{\"results\":[{\"index\":9,\"relevance_score\":1}]}",
                "{\"results\":[{\"index\":0}]}",
                "{\"results\":[{\"index\":0,\"relevance_score\":1},{\"index\":0,\"relevance_score\":2}]}",
                "not json"}) {
            response = bad;
            assertThrows(RerankException.class, () -> reranker().rerank("q", candidates(), 3), bad);
        }
    }

    @Test
    void retriesTransientFailures() {
        transientFailures.set(2);
        response = "{\"results\":[{\"index\":0,\"relevance_score\":1}]}";
        assertEquals(1, reranker().rerank("q", candidates(), 1).size());
        assertEquals(3, requests.size());
    }

    @Test
    void errorMessagesCarryOnlyAShortExcerptOfTheBody() {
        errorStatus = 400;
        response = "<html>" + "gateway error ".repeat(1000) + "</html>";
        RerankException e = assertThrows(RerankException.class, () -> reranker().rerank("q", candidates(), 3));
        assertTrue(e.getMessage().contains("HTTP 400") && e.getMessage().contains("more chars"), e.getMessage());
        assertTrue(e.getMessage().length() < 450, "length " + e.getMessage().length());

        errorStatus = 0;
        response = "{\"unexpected\": \"" + "x".repeat(5000) + "\"}";
        e = assertThrows(RerankException.class, () -> reranker().rerank("q", candidates(), 3));
        assertTrue(e.getMessage().length() < 450, "length " + e.getMessage().length());
    }
}
