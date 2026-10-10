package dev.needle.embed;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

class OpenAiCompatibleEmbedderTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    private HttpServer server;
    private final List<String> requestBodies = new CopyOnWriteArrayList<>();
    private final List<String> authHeaders = new CopyOnWriteArrayList<>();
    private final AtomicInteger failuresLeft = new AtomicInteger();
    private int failureStatus = 500;
    private volatile String fixedResponse;

    @BeforeEach
    void start() throws Exception {
        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/v1/embeddings", exchange -> {
            String body = new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
            requestBodies.add(body);
            authHeaders.add(String.valueOf(exchange.getRequestHeaders().getFirst("Authorization")));
            if (failuresLeft.getAndDecrement() > 0) {
                exchange.sendResponseHeaders(failureStatus, -1);
                exchange.close();
                return;
            }
            if (fixedResponse != null) {
                byte[] fixed = fixedResponse.getBytes(StandardCharsets.UTF_8);
                exchange.sendResponseHeaders(200, fixed.length);
                exchange.getResponseBody().write(fixed);
                exchange.close();
                return;
            }
            JsonNode req = JSON.readTree(body);
            // Respond out of order to prove the client honours "index".
            List<String> items = new ArrayList<>();
            for (int i = req.get("input").size() - 1; i >= 0; i--) {
                int len = req.get("input").get(i).asText().length();
                items.add("{\"index\":" + i + ",\"embedding\":[" + len + ",0.5,-1]}");
            }
            byte[] out = ("{\"data\":[" + String.join(",", items) + "]}").getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().add("Content-Type", "application/json");
            exchange.sendResponseHeaders(200, out.length);
            exchange.getResponseBody().write(out);
            exchange.close();
        });
        server.start();
    }

    @AfterEach
    void stop() {
        server.stop(0);
    }

    private OpenAiCompatibleEmbedder.Builder embedder() {
        return OpenAiCompatibleEmbedder.builder()
                .baseUrl("http://127.0.0.1:" + server.getAddress().getPort() + "/v1/")
                .model("test-model");
    }

    @Test
    void embedsDocumentsInOrderWithPrefixesAndAuth() {
        OpenAiCompatibleEmbedder e = embedder().apiKey("secret").documentPrefix("passage: ").build();
        List<float[]> vectors = e.embedDocuments(List.of("a", "bbb"));

        assertEquals(2, vectors.size());
        assertArrayEquals(new float[] {"passage: a".length(), 0.5f, -1f}, vectors.get(0));
        assertArrayEquals(new float[] {"passage: bbb".length(), 0.5f, -1f}, vectors.get(1));
        assertEquals("Bearer secret", authHeaders.get(0));
        assertTrue(requestBodies.get(0).contains("\"model\":\"test-model\""));
    }

    @Test
    void probesDimensionsWhenNotConfigured() {
        assertEquals(3, embedder().build().dimensions());
    }

    @Test
    void sendsConfiguredDimensions() {
        embedder().dimensions(3).build().embedQuery("q");
        assertTrue(requestBodies.get(0).contains("\"dimensions\":3"));
    }

    @Test
    void retriesTransientFailures() {
        failuresLeft.set(2);
        failureStatus = 503;
        assertEquals(1, embedder().build().embedDocuments(List.of("x")).size());
        assertEquals(3, requestBodies.size());
    }

    @Test
    void failsFastOnClientErrors() {
        failuresLeft.set(5);
        failureStatus = 401;
        assertThrows(EmbeddingException.class, () -> embedder().build().embedQuery("x"));
        assertEquals(1, requestBodies.size());
    }

    @Test
    void rejectsVectorsOfUnexpectedSizeNamingTheLikelyCause() {
        // The fake server returns 3-dim vectors; the caller was promised 512.
        EmbeddingException e = assertThrows(EmbeddingException.class,
                () -> embedder().dimensions(512).build().embedDocuments(List.of("x")));
        assertTrue(e.getMessage().contains("3-dimensional") && e.getMessage().contains("ignoring"), e.getMessage());
    }

    @Test
    void duplicateIndexInResponseIsAnEmbeddingExceptionNotAnNpe() {
        fixedResponse = "{\"data\":[{\"index\":0,\"embedding\":[1,2]},{\"index\":0,\"embedding\":[3,4]}]}";
        EmbeddingException e = assertThrows(EmbeddingException.class,
                () -> embedder().build().embedDocuments(List.of("a", "b")));
        assertTrue(e.getMessage().contains("Duplicate"), e.getMessage());
    }

    @Test
    void fingerprintCoversModelAndPrefixesButNotSizeOrHost() {
        java.util.function.Function<OpenAiCompatibleEmbedder.Builder, String> fp = b -> b.build().fingerprint();
        java.util.function.Supplier<OpenAiCompatibleEmbedder.Builder> base =
                () -> OpenAiCompatibleEmbedder.builder().baseUrl("http://a.example/v1").model("m");

        org.junit.jupiter.api.Assertions.assertEquals("openai-compatible:m", fp.apply(base.get()));
        org.junit.jupiter.api.Assertions.assertEquals(fp.apply(base.get()), fp.apply(base.get().dimensions(256)),
                "the index checks the size itself; requested and native sizes give the same vectors");
        org.junit.jupiter.api.Assertions.assertEquals("openai-compatible:m:q=query: :d=passage: ",
                fp.apply(base.get().queryPrefix("query: ").documentPrefix("passage: ")));
        org.junit.jupiter.api.Assertions.assertEquals(fp.apply(base.get()),
                fp.apply(base.get().baseUrl("http://b.example:11434/v1")), "another host, same vectors");
    }
}
