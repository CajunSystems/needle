package dev.needle.server;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import dev.needle.api.model.Document;
import dev.needle.core.Needle;
import dev.needle.core.chunk.FormatAwareChunker;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.Map;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class NeedleHttpServerTest {

    private static final ObjectMapper JSON = new ObjectMapper();
    private final HttpClient http = HttpClient.newHttpClient();

    private Needle needle;
    private NeedleHttpServer server;

    @BeforeEach
    void start() throws Exception {
        needle = Needle.builder().chunker(new FormatAwareChunker()).build();
        server = NeedleHttpServer.builder(needle).writable(true).port(0).version("test").start();
    }

    @AfterEach
    void stop() {
        server.close();
        needle.close();
    }

    private record Reply(int status, JsonNode body) {}

    private Reply call(String method, String path, Object body, String token) throws Exception {
        HttpRequest.Builder b = HttpRequest.newBuilder(URI.create("http://127.0.0.1:" + server.port() + path))
                .method(method, body == null ? HttpRequest.BodyPublishers.noBody()
                        : HttpRequest.BodyPublishers.ofString(body instanceof String s ? s : JSON.writeValueAsString(body)));
        if (token != null) {
            b.header("Authorization", "Bearer " + token);
        }
        HttpResponse<String> r = http.send(b.build(), HttpResponse.BodyHandlers.ofString());
        return new Reply(r.statusCode(), JSON.readTree(r.body()));
    }

    private Reply call(String method, String path, Object body) throws Exception {
        return call(method, path, body, null);
    }

    private static String id(String id) {
        return "/v1/document?id=" + URLEncoder.encode(id, StandardCharsets.UTF_8);
    }

    @Test
    void addSearchReadAndDeleteADocument() throws Exception {
        Reply put = call("PUT", id("guide/install.md"), Map.of("text",
                "# Install\n\nRun the installer script.\n\n## Upgrade\n\nRun self update.", "metadata", Map.of("team", "docs")));
        assertEquals(200, put.status(), put.body().toString());
        assertEquals(1, put.body().get("chunks").asInt());

        Reply found = call("POST", "/v1/search", Map.of("query", "self update", "mode", "lexical", "explain", true));
        assertEquals(200, found.status(), found.body().toString());
        JsonNode hit = found.body().at("/hits/0");
        assertEquals("guide/install.md", hit.get("document").asText());
        assertEquals("docs", hit.at("/metadata/team").asText());
        assertEquals("markdown", hit.at("/metadata/format").asText(), "format inferred from the .md id");
        assertTrue(hit.has("ranks") && found.body().has("trace"), "explain adds ranks and the trace");
        assertFalse(call("POST", "/v1/search", Map.of("query", "self update")).body().at("/hits/0").has("ranks"));

        assertEquals("guide/install.md", call("GET", "/v1/documents", null).body().at("/documents/0").asText());
        assertTrue(call("GET", id("guide/install.md"), null).body().get("text").asText().contains("Run self update."));
        assertEquals(1, call("GET", "/v1/health", null).body().get("documents").asInt());

        assertEquals(200, call("DELETE", id("guide/install.md"), null).status());
        assertEquals(404, call("GET", id("guide/install.md"), null).status());
        assertEquals(404, call("DELETE", id("guide/install.md"), null).status());
    }

    @Test
    void htmlIsConvertedToMarkdownAndContextIsAddedOnRequest() throws Exception {
        call("PUT", id("page.html"), Map.of("text", "<html><head><title>Page</title></head><body><h1>Cache</h1>"
                + "<p>Clean it with cache clean.</p></body></html>"));
        JsonNode hit = call("POST", "/v1/search", Map.of("query", "cache clean", "mode", "lexical",
                "context", Map.of("mode", "section", "max_chars", 500))).body().at("/hits/0");
        assertEquals("Page", hit.at("/metadata/title").asText());
        call("PUT", id("README.MD"), Map.of("text", "# Readme\n\nhello"));
        assertEquals("markdown", call("GET", id("README.MD"), null).body().at("/metadata/format").asText(),
                "the extension is matched ignoring case");
        assertTrue(hit.has("context"), hit.toString());
    }

    @Test
    void mistakesAreExplained() throws Exception {
        assertError(400, "unknown field \"topk\"", call("POST", "/v1/search", Map.of("query", "x", "topk", 3)));
        assertError(400, "query is required", call("POST", "/v1/search", Map.of("top_k", 3)));
        assertError(400, "top_k must be between 1 and 100", call("POST", "/v1/search", Map.of("query", "x", "top_k", 0)));
        assertError(400, "mode must be", call("POST", "/v1/search", Map.of("query", "x", "mode", "fuzzy")));
        assertError(400, "no reranker", call("POST", "/v1/search", Map.of("query", "x", "rerank", true)));
        assertError(400, "no agent", call("POST", "/v1/search", Map.of("query", "x", "depth", "deep")));
        assertError(400, "invalid JSON", call("POST", "/v1/search", "{\"query\": "));
        assertError(400, "a JSON body is required", call("POST", "/v1/search", null));
        assertError(400, "requires an Embedder", call("POST", "/v1/search", Map.of("query", "x", "mode", "semantic")));
        assertError(405, "use POST", call("GET", "/v1/search", null));
        assertError(404, "no such endpoint", call("GET", "/v1/nope", null));
        assertError(404, "under /v1/", call("GET", "/", null));
        assertError(400, "id query parameter is required", call("GET", "/v1/document", null));
        // The JDK server refuses a malformed escape itself, before the handler; a 400 either way, never a 409.
        assertEquals(400, rawStatus("GET /v1/document?id=50%zz"));
        assertError(400, "format must be", call("PUT", id("a.txt"), Map.of("text", "x", "format", "pdf")));
        call("PUT", id("kept.txt"), Map.of("text", "keep me"));
        assertError(400, "text is empty; to remove a document, DELETE it", call("PUT", id("kept.txt"), Map.of("text", " ")));
        assertError(400, "after converting the HTML", call("PUT", id("e.html"), Map.of("text", "<html><body></body></html>")));
        assertEquals(200, call("GET", id("kept.txt"), null).status(), "the refused PUT left the document in place");
        assertError(400, "unknown field \"context.neighbors\"",
                call("POST", "/v1/search", Map.of("query", "x", "context", Map.of("neighbors", 3))));
        assertError(400, "context.neighbours only applies to mode neighbours",
                call("POST", "/v1/search", Map.of("query", "x", "context", Map.of("mode", "section", "neighbours", 3))));
        assertError(400, "context.max_chars has no effect with mode none",
                call("POST", "/v1/search", Map.of("query", "x", "context", Map.of("mode", "none", "max_chars", 50))));
    }

    /** Sends a request line as written, since java.net.URI refuses a malformed escape before sending. */
    private int rawStatus(String requestLine) throws Exception {
        try (java.net.Socket socket = new java.net.Socket("127.0.0.1", server.port())) {
            socket.getOutputStream().write((requestLine + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                    .getBytes(StandardCharsets.US_ASCII));
            String response = new String(socket.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
            return Integer.parseInt(response.substring(9, 12));
        }
    }

    private static void assertError(int status, String message, Reply r) {
        assertEquals(status, r.status(), r.body().toString());
        assertTrue(r.body().get("error").asText().contains(message), r.body().toString());
    }

    @Test
    void aReadOnlyServerRefusesWritesAndSeesWhatAnIndexerCommits(@TempDir Path dir) throws Exception {
        try (Needle writer = Needle.builder().indexDir(dir).build()) {
            writer.index(new Document("a.txt", "alpha"));
            try (Needle reader = Needle.builder().indexDir(dir).readOnly(true).build();
                    NeedleHttpServer ro = NeedleHttpServer.builder(reader).port(0).start()) {
                NeedleHttpServer previous = server;
                server = ro;
                try {
                    assertError(403, "read-only", call("PUT", id("b.txt"), Map.of("text", "beta")));
                    writer.index(new Document("b.txt", "beta"));
                    assertEquals("b.txt", call("POST", "/v1/search", Map.of("query", "beta", "mode", "lexical"))
                            .body().at("/hits/0/document").asText());
                } finally {
                    server = previous;
                }
            }
        }
    }

    @Test
    void aTokenIsRequiredWhenSetAndBeyondLoopback() throws Exception {
        try (NeedleHttpServer secured = NeedleHttpServer.builder(needle).port(0).token("s3cret").start()) {
            NeedleHttpServer previous = server;
            server = secured;
            try {
                assertError(401, "bearer token", call("GET", "/v1/health", null));
                assertError(401, "bearer token", call("GET", "/v1/health", null, "wrong"));
                assertEquals(200, call("GET", "/v1/health", null, "s3cret").status());
            } finally {
                server = previous;
            }
        }
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> NeedleHttpServer.builder(needle).host("0.0.0.0").port(0).start());
        assertTrue(e.getMessage().contains("set a token"), e.getMessage());
    }

    @Test
    void oversizedBodiesAreRefused() throws Exception {
        String big = "{\"query\":\"" + "x".repeat(NeedleHttpServer.MAX_BODY_BYTES) + "\"}";
        assertError(413, "larger than", call("POST", "/v1/search", big));
    }
}
