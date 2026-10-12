package dev.needle.cli;

import dev.needle.api.spi.AgentPolicy;
import dev.needle.api.spi.Embedder;
import dev.needle.core.Needle;
import dev.needle.core.agent.DeepSearch;
import dev.needle.mcp.NeedleMcpServer;
import java.nio.file.Files;
import java.util.concurrent.Callable;
import picocli.CommandLine.Command;
import picocli.CommandLine.Mixin;
import picocli.CommandLine.Option;

@Command(name = "mcp", mixinStandardHelpOptions = true,
        description = "Serve an index to MCP clients (Claude Code, Claude Desktop, other agents) over stdio, with "
                + "the tools search and read_document. Runs until the client closes the connection. Documents "
                + "indexed meanwhile become searchable without a restart.")
final class McpCommand implements Callable<Integer> {

    @Option(names = "--describe",
            description = "What the index contains, e.g. \"the uv Python package manager docs\"; told to the agent "
                    + "so it knows when to search")
    String describe;

    @Mixin
    EmbedderOptions options;

    @Mixin
    RerankerOptions rerank;

    @Mixin
    AgentOptions agent;

    @Override
    public Integer call() {
        if (!Files.isDirectory(options.indexDir)) {
            System.err.println("No index at " + options.indexDir + " - run `needle index <path>` first.");
            return 2;
        }
        if (agent.auto) {
            System.err.println("--auto is a depth the agent chooses per search here; start the server with --deep "
                    + "to offer both deep and auto");
            return 2;
        }
        try {
            rerank.validate(); // before loading the embedder, which may mean a download
            agent.validate();
            Embedder embedder = options.build();
            try (Needle needle = rerank.apply(Needle.builder()).indexDir(options.indexDir).embedder(embedder)
                    .readOnly(true).build()) {
                AgentPolicy policy = agent.build();
                DeepSearch deep = policy == null ? null : new DeepSearch(needle, policy, agent.budget());
                String instructions = "Search " + (describe == null || describe.isBlank() ? "the indexed documents"
                        : describe.strip()) + " with the search tool before answering questions about them, and "
                        + "cite the document ids it returns. read_document gives a whole document.";
                // stdout carries the protocol; everything else goes to stderr.
                new NeedleMcpServer(needle, deep, Main.VERSION, instructions).serve(System.in, System.out);
            } finally {
                EmbedderOptions.release(embedder);
                rerank.release();
                agent.release();
            }
            return 0;
        } catch (IllegalArgumentException | IllegalStateException | dev.needle.embed.RerankException
                | dev.needle.onnx.ModelException e) {
            System.err.println(e.getMessage());
            return 2;
        } catch (java.io.UncheckedIOException e) {
            System.err.println("I/O error: " + e.getMessage());
            return 2;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return 1;
        }
    }
}
