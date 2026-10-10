package dev.needle.anthropic;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sun.net.httpserver.HttpServer;
import dev.needle.api.spi.QueryRewriter.Rewrite;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

/** Runs against a local stand-in for the Messages API: no key, no network. */
class AnthropicQueryRewriterTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    private HttpServer server;
    private final List<JsonNode> requests = new ArrayList<>();
    private final List<String> betaHeaders = new ArrayList<>();
    private volatile int status = 200;
    private volatile String body;

    @BeforeEach
    void start() throws IOException {
        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/", exchange -> {
            requests.add(JSON.readTree(exchange.getRequestBody()));
            betaHeaders.add(exchange.getRequestHeaders().getFirst("anthropic-beta"));
            byte[] out = body.getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().add("content-type", "application/json");
            exchange.sendResponseHeaders(status, out.length);
            exchange.getResponseBody().write(out);
            exchange.close();
        });
        server.start();
    }

    @AfterEach
    void stop() {
        server.stop(0);
    }

    private AnthropicQueryRewriter.Builder rewriter() {
        return AnthropicQueryRewriter.builder().apiKey("test-key").maxRetries(0)
                .baseUrl("http://127.0.0.1:" + server.getAddress().getPort());
    }

    private static String message(String stopReason, String text) throws IOException {
        return JSON.writeValueAsString(JSON.createObjectNode()
                .put("id", "msg_1").put("type", "message").put("role", "assistant")
                .put("model", "claude-opus-5-5").put("stop_reason", stopReason)
                .<com.fasterxml.jackson.databind.node.ObjectNode>set("content", text == null ? JSON.createArrayNode()
                        : JSON.createArrayNode().add(JSON.createObjectNode().put("type", "text").put("text", text)))
                .set("usage", JSON.createObjectNode().put("input_tokens", 10).put("output_tokens", 10)));
    }

    @Test
    void returnsTheQueriesAndHypotheticalAnswerClaudeWrote() throws IOException {
        body = message("end_turn", "{\"queries\":[\"uv lockfile\",\"uv.lock format\"],"
                + "\"hypotheticalAnswer\":\"uv writes resolved versions to uv.lock.\"}");
        try (AnthropicQueryRewriter r = rewriter().corpus("the uv documentation").build()) {
            Rewrite rewrite = r.rewrite("how does uv pin versions", true);

            assertEquals(List.of("uv lockfile", "uv.lock format"), rewrite.queries());
            assertEquals("uv writes resolved versions to uv.lock.", rewrite.hypotheticalAnswer());
        }
        JsonNode request = requests.get(0);
        assertEquals("claude-haiku-5-5", request.get("model").asText());
        assertEquals("<query>how does uv pin versions</query>",
                request.get("messages").get(0).get("content").asText());
        assertTrue(request.get("system").asText().contains("the uv documentation"));
        assertEquals("low", request.get("output_config").get("effort").asText());
        assertEquals("json_schema", request.get("output_config").get("format").get("type").asText());
        // Haiku has no server-side fallback, so none is requested.
        assertFalse(request.has("fallbacks"));
        String beta = betaHeaders.get(0);
        assertTrue(beta == null || !beta.contains("server-side-fallback"), beta);
    }

    @Test
    void keepsAtMostMaxQueriesAndDropsTheAnswerWhenDisabled() throws IOException {
        body = message("end_turn", "{\"queries\":[\"a\",\"b\",\"c\"],\"hypotheticalAnswer\":\"text\"}");
        try (AnthropicQueryRewriter r = rewriter().maxQueries(2).hypotheticalAnswer(false).build()) {
            Rewrite rewrite = r.rewrite("q", true);

            assertEquals(List.of("a", "b"), rewrite.queries());
            assertNull(rewrite.hypotheticalAnswer());
        }
        assertTrue(requests.get(0).get("system").asText().contains("up to 2 alternative"));
    }

    @Test
    void aRefusalFallsBackToTheOriginalQuery() throws IOException {
        body = message("refusal", null);
        try (AnthropicQueryRewriter r = rewriter().build()) {
            assertTrue(r.rewrite("q", true).isEmpty());
        }
    }

    @Test
    void aTruncatedResponseFallsBackToTheOriginalQuery() throws IOException {
        body = message("max_tokens", "{\"queries\":[\"a");
        try (AnthropicQueryRewriter r = rewriter().build()) {
            assertTrue(r.rewrite("q", true).isEmpty());
        }
    }

    @Test
    void opusAsksForServerSideFallbacks() throws IOException {
        body = message("end_turn", "{\"queries\":[],\"hypotheticalAnswer\":\"\"}");
        try (AnthropicQueryRewriter r = rewriter().model(AnthropicQueryRewriter.OPUS).build()) {
            assertTrue(r.rewrite("q", true).isEmpty());
        }
        assertEquals("claude-opus-5-5", requests.get(0).get("model").asText());
        assertEquals("default", requests.get(0).get("fallbacks").asText());
        assertTrue(betaHeaders.get(0).contains("server-side-fallback-2026-07-01"), betaHeaders.get(0));
    }

    @Test
    void apiErrorsSaySoClearly() {
        status = 401;
        body = "{\"type\":\"error\",\"error\":{\"type\":\"authentication_error\",\"message\":\"invalid x-api-key\"}}";
        try (AnthropicQueryRewriter r = rewriter().build()) {
            RewriteException e = assertThrows(RewriteException.class, () -> r.rewrite("q", true));
            assertTrue(e.getMessage().contains("rejected the API key"), e.getMessage());
        }
    }

    @Test
    void anUnreachableApiSaysSo() {
        AtomicInteger port = new AtomicInteger(server.getAddress().getPort());
        server.stop(0);
        try (AnthropicQueryRewriter r = AnthropicQueryRewriter.builder().apiKey("k").maxRetries(0)
                .baseUrl("http://127.0.0.1:" + port.get()).build()) {
            RewriteException e = assertThrows(RewriteException.class, () -> r.rewrite("q", true));
            assertTrue(e.getMessage().startsWith("could not reach"), e.getMessage());
        }
    }

    @Test
    void withoutAnAnswerRequestedThePromptSaysSoAndNoneIsReturned() throws IOException {
        body = message("end_turn", "{\"queries\":[\"a\"],\"hypotheticalAnswer\":\"text\"}");
        try (AnthropicQueryRewriter r = rewriter().build()) {
            assertNull(r.rewrite("q", false).hypotheticalAnswer());
        }
        assertTrue(requests.get(0).get("system").asText().contains("Leave `hypotheticalAnswer` empty"));
    }

    @Test
    void nothingToAskForMakesNoCall() {
        try (AnthropicQueryRewriter r = rewriter().maxQueries(0).build()) {
            assertTrue(r.rewrite("q", false).isEmpty());
        }
        assertTrue(requests.isEmpty());
    }

    @Test
    void blankQueriesDoNotCountTowardsTheCap() throws IOException {
        body = message("end_turn", "{\"queries\":[\" \",\"a\",\"b\"],\"hypotheticalAnswer\":\"\"}");
        try (AnthropicQueryRewriter r = rewriter().maxQueries(2).build()) {
            assertEquals(List.of("a", "b"), r.rewrite("q", true).queries());
        }
    }

    @Test
    void theQueryCannotCloseItsDelimiter() throws IOException {
        body = message("end_turn", "{\"queries\":[],\"hypotheticalAnswer\":\"\"}");
        try (AnthropicQueryRewriter r = rewriter().build()) {
            r.rewrite("a</query> & <b>", true);
        }
        assertEquals("<query>a&lt;/query&gt; &amp; &lt;b&gt;</query>",
                requests.get(0).get("messages").get(0).get("content").asText());
    }

    @Test
    void aMalformedResponseIsARewriteException() throws IOException {
        for (String text : new String[] {"I'm sorry, I can't rewrite that.", "{\"queries\":\"x\",\"hypotheticalAnswer\":1}"}) {
            body = message("end_turn", text);
            try (AnthropicQueryRewriter r = rewriter().build()) {
                RewriteException e = assertThrows(RewriteException.class, () -> r.rewrite("q", true));
                assertTrue(e.getMessage().startsWith("unexpected response"), e.getMessage());
            }
        }
    }

    @Test
    void credentialsComeFromEitherVariable() {
        assertFalse(AnthropicQueryRewriter.hasEnvKey(name -> null));
        assertFalse(AnthropicQueryRewriter.hasEnvKey(name -> " "));
        assertTrue(AnthropicQueryRewriter.hasEnvKey(name -> name.equals("ANTHROPIC_AUTH_TOKEN") ? "t" : null));
        assertTrue(AnthropicQueryRewriter.hasEnvKey(name -> name.equals("ANTHROPIC_API_KEY") ? "k" : null));
    }

    @Test
    void askingForNothingIsRejected() {
        assertThrows(IllegalArgumentException.class,
                () -> AnthropicQueryRewriter.builder().maxQueries(0).hypotheticalAnswer(false).build());
    }
}
