package dev.needle.mcp;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import dev.needle.api.model.Document;
import dev.needle.api.spi.AgentPolicy;
import dev.needle.core.Needle;
import dev.needle.core.agent.DeepSearch;
import dev.needle.core.chunk.FormatAwareChunker;
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.io.PipedInputStream;
import java.io.PipedOutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class NeedleMcpServerTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    @TempDir
    Path dir;

    private Needle writer;
    private Needle needle;

    @BeforeEach
    void index() {
        writer = Needle.builder().indexDir(dir).chunker(new FormatAwareChunker()).build();
        writer.indexAll(List.of(
                new Document("install.md", "# Install\n\nRun the installer script.\n\n## Upgrade\n\nRun self update.",
                        Map.of("format", "markdown")),
                new Document("cache.md", "# Cache\n\nClean it with cache clean.", Map.of("format", "markdown"))));
        needle = Needle.builder().indexDir(dir).readOnly(true).build();
    }

    @AfterEach
    void close() {
        needle.close();
        writer.close();
    }

    @Test
    void searchReturnsPassagesUnderTheirDocumentId() {
        String out = new SearchTools(needle, null).search(Map.of("query", "self update", "mode", "lexical"));
        assertTrue(out.startsWith("1. install.md\nInstall"), out);   // the chunk's heading path follows
        assertTrue(out.contains("Run self update."), out);
    }

    @Test
    void documentsIndexedAfterTheServerStartedAreFound() {
        SearchTools tools = new SearchTools(needle, null);
        assertEquals("No results.", tools.search(Map.of("query", "lockfile", "mode", "lexical")));
        writer.index(new Document("lock.md", "The lockfile pins versions."));
        assertTrue(tools.search(Map.of("query", "lockfile", "mode", "lexical")).contains("lock.md"));
    }

    @Test
    void badArgumentsAreExplained() {
        SearchTools tools = new SearchTools(needle, null);
        assertEquals("query is required", message(() -> tools.search(Map.of())));
        assertEquals("top_k must be between 1 and 50", message(() -> tools.search(Map.of("query", "x", "top_k", 500))));
        assertEquals("top_k must be a whole number", message(() -> tools.search(Map.of("query", "x", "top_k", 2.5))));
        assertEquals("mode must be hybrid, lexical or semantic", message(() -> tools.search(Map.of("query", "x", "mode", "fuzzy"))));
        assertEquals("filters must be an object of strings",
                message(() -> tools.search(Map.of("query", "x", "filters", Map.of("a", 1)))));
        assertTrue(message(() -> tools.search(Map.of("query", "x", "depth", "deep"))).contains("without an agent"));
        assertFalse(tools.searchSchema().toString().contains("depth"), "depth is not offered without an agent");
    }

    @Test
    void deepDepthIsOfferedAndUsedWhenAnAgentIsConfigured() {
        int[] judged = {0};
        AgentPolicy policy = (q, passages, round, last) -> {
            judged[0]++;
            return new AgentPolicy.Decision(true, List.of(), List.of());
        };
        SearchTools tools = new SearchTools(needle, new DeepSearch(needle, policy, DeepSearch.Budget.DEFAULT));
        assertTrue(tools.searchSchema().toString().contains("depth"));
        tools.search(Map.of("query", "installer", "mode", "lexical", "depth", "deep"));
        assertEquals(1, judged[0]);
    }

    @Test
    void readDocumentReturnsTheWholeTextOnceOrSaysWhereItWasCut() {
        SearchTools tools = new SearchTools(needle, null);
        String whole = tools.read(Map.of("document", "install.md"));
        assertTrue(whole.contains("Run the installer script.") && whole.contains("Run self update."), whole);
        assertFalse(whole.contains("[cut"), whole);

        String cut = tools.read(Map.of("document", "install.md", "max_chars", 10));
        assertTrue(cut.contains("[cut at 10 of "), cut);
        assertEquals("no document nope.md in the index", message(() -> tools.read(Map.of("document", "nope.md"))));
    }

    @Test
    void aLargeDocumentIsReadInLinearTime() {
        StringBuilder big = new StringBuilder();
        for (int i = 0; i < 12_000; i++) {
            big.append("Paragraph ").append(i).append(" talks about caching and locking in some detail.\n\n");
        }
        writer.index(new Document("big.txt", big.toString()));   // ~670k characters, ~700 chunks
        SearchTools tools = new SearchTools(needle, null);
        long start = System.nanoTime();
        String out = tools.read(Map.of("document", "big.txt", "max_chars", 1000));
        long ms = (System.nanoTime() - start) / 1_000_000;
        assertTrue(out.contains("[cut at 1000 of "), out.substring(out.length() - 120));
        assertTrue(ms < 3_000, "took " + ms + " ms (growing chunk by chunk takes tens of seconds here)");
    }

    private static String message(Runnable r) {
        return assertThrows(IllegalArgumentException.class, r::run).getMessage();
    }

    @Test
    void speaksMcpOverStdioAndStopsWhenTheClientCloses() throws Exception {
        PipedOutputStream toServer = new PipedOutputStream();
        PipedInputStream serverIn = new PipedInputStream(toServer, 1 << 16);
        PipedInputStream fromServer = new PipedInputStream(1 << 16);
        OutputStream serverOut = new PipedOutputStream(fromServer);
        NeedleMcpServer server = new NeedleMcpServer(needle, null, "test", "Searches the test docs.");
        Thread serving = new Thread(() -> {
            try {
                server.serve(serverIn, serverOut);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        });
        serving.start();
        BufferedReader replies = new BufferedReader(new InputStreamReader(fromServer, StandardCharsets.UTF_8));

        send(toServer, Map.of("jsonrpc", "2.0", "id", 1, "method", "initialize", "params", Map.of(
                "protocolVersion", "2025-06-18", "capabilities", Map.of(),
                "clientInfo", Map.of("name", "test", "version", "1"))));
        JsonNode init = JSON.readTree(replies.readLine());
        assertEquals("needle", init.at("/result/serverInfo/name").asText());
        assertEquals("Searches the test docs.", init.at("/result/instructions").asText());
        send(toServer, Map.of("jsonrpc", "2.0", "method", "notifications/initialized"));

        send(toServer, Map.of("jsonrpc", "2.0", "id", 2, "method", "tools/list"));
        JsonNode list = JSON.readTree(replies.readLine());
        assertEquals("search", list.at("/result/tools/0/name").asText());
        assertEquals("read_document", list.at("/result/tools/1/name").asText());
        assertTrue(list.at("/result/tools/0/annotations/readOnlyHint").asBoolean());

        send(toServer, Map.of("jsonrpc", "2.0", "id", 3, "method", "tools/call", "params",
                Map.of("name", "search", "arguments", Map.of("query", "cache clean", "mode", "lexical"))));
        JsonNode found = JSON.readTree(replies.readLine());
        assertFalse(found.at("/result/isError").asBoolean());
        assertTrue(found.at("/result/content/0/text").asText().startsWith("1. cache.md"), found.toString());

        send(toServer, Map.of("jsonrpc", "2.0", "id", 4, "method", "tools/call", "params",
                Map.of("name", "search", "arguments", Map.of("query", "x", "top_k", 0))));
        JsonNode bad = JSON.readTree(replies.readLine());
        // The SDK checks arguments against the tool's schema first; either way the agent gets a tool error.
        assertTrue(bad.at("/result/isError").asBoolean(), "a bad argument is a tool error, not a protocol error");
        assertTrue(bad.at("/result/content/0/text").asText().contains("top_k"), bad.toString());

        toServer.close();
        serving.join(TimeUnit.SECONDS.toMillis(10));
        assertFalse(serving.isAlive(), "serve returns when the client closes stdin");
    }

    private static void send(OutputStream out, Map<String, Object> message) throws Exception {
        out.write((JSON.writeValueAsString(message) + "\n").getBytes(StandardCharsets.UTF_8));
        out.flush();
    }
}
