package dev.needle.mcp;

import com.fasterxml.jackson.databind.ObjectMapper;
import dev.needle.core.Needle;
import dev.needle.core.agent.DeepSearch;
import io.modelcontextprotocol.json.jackson2.JacksonMcpJsonMapper;
import io.modelcontextprotocol.server.McpServer;
import io.modelcontextprotocol.server.McpSyncServer;
import io.modelcontextprotocol.server.transport.StdioServerTransportProvider;
import io.modelcontextprotocol.spec.McpSchema;
import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.function.Function;

/**
 * Serves a Needle index to MCP clients (Claude Code, Claude Desktop, other agents) over stdio, with two
 * read-only tools: {@code search} and {@code read_document}. The index is searched as it is on disk, and
 * documents indexed while the server runs become searchable without a restart.
 *
 * <p>Tool errors (a bad argument, an index without link data, a failed API call) are returned to the agent
 * as error results, not thrown, so one bad call does not end the session.
 */
public final class NeedleMcpServer {

    public static final String NAME = "needle";

    private final SearchTools tools;
    private final String version;
    private final String instructions;

    /**
     * @param deep         null to offer only fast search; otherwise the deep and auto depths too
     * @param version      reported to clients
     * @param instructions shown to the agent, e.g. what the index contains; may be null
     */
    public NeedleMcpServer(Needle needle, DeepSearch deep, String version, String instructions) {
        this.tools = new SearchTools(needle, deep);
        this.version = version;
        this.instructions = instructions;
    }

    /**
     * Serves until {@code in} reaches its end (the client closed the pipe), then returns. Nothing but protocol
     * messages may be written to {@code out}.
     */
    public void serve(InputStream in, OutputStream out) throws InterruptedException {
        CountDownLatch ended = new CountDownLatch(1);
        InputStream watched = new FilterInputStream(in) {
            @Override
            public int read() throws IOException {
                return ended(super.read());
            }

            @Override
            public int read(byte[] b, int off, int len) throws IOException {
                return ended(super.read(b, off, len));
            }

            private int ended(int n) {
                if (n < 0) {
                    ended.countDown();
                }
                return n;
            }
        };
        McpSyncServer server = start(new StdioServerTransportProvider(
                new JacksonMcpJsonMapper(new ObjectMapper()), watched, out));
        try {
            ended.await();
        } finally {
            server.closeGracefully();
        }
    }

    McpSyncServer start(StdioServerTransportProvider transport) {
        McpSchema.ToolAnnotations readOnly = McpSchema.ToolAnnotations.builder()
                .readOnlyHint(true).destructiveHint(false).idempotentHint(true).openWorldHint(false).build();
        McpSchema.Tool search = McpSchema.Tool.builder("search", tools.searchSchema())
                .title("Search the index")
                .description("Search the indexed documents with keyword and semantic search combined. Returns "
                        + "the best passages with their document ids; read_document returns a whole document."
                        + (tools.deepAvailable() ? " depth deep or auto takes seconds and calls an LLM." : ""))
                .annotations(readOnly)
                .build();
        McpSchema.Tool read = McpSchema.Tool.builder("read_document", tools.readSchema())
                .title("Read a document")
                .description("The full text of one indexed document, by the id search results give.")
                .annotations(readOnly)
                .build();
        McpServer.SyncSpecification<?> spec = McpServer.sync(transport)
                .serverInfo(NAME, version)
                .capabilities(McpSchema.ServerCapabilities.builder().tools(false).build())
                .toolCall(search, (exchange, request) -> call(tools::search, request))
                .toolCall(read, (exchange, request) -> call(tools::read, request));
        if (instructions != null && !instructions.isBlank()) {
            spec.instructions(instructions);
        }
        return spec.build();
    }

    private static McpSchema.CallToolResult call(Function<Map<String, Object>, String> tool,
            McpSchema.CallToolRequest request) {
        try {
            String text = tool.apply(request.arguments() == null ? Map.of() : request.arguments());
            return McpSchema.CallToolResult.builder().addTextContent(text).isError(false).build();
        } catch (IllegalArgumentException | IllegalStateException e) {
            return error(e.getMessage());
        } catch (RuntimeException e) {
            // An API or I/O failure: reported to the agent with its type, the session goes on.
            return error(e.getClass().getSimpleName() + ": " + e.getMessage());
        }
    }

    private static McpSchema.CallToolResult error(String message) {
        return McpSchema.CallToolResult.builder().addTextContent(message).isError(true).build();
    }
}
