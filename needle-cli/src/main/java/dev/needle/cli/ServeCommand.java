package dev.needle.cli;

import dev.needle.api.spi.AgentPolicy;
import dev.needle.api.spi.Embedder;
import dev.needle.api.spi.QueryRewriter;
import dev.needle.core.Needle;
import dev.needle.core.agent.DeepSearch;
import dev.needle.server.NeedleHttpServer;
import java.nio.file.Files;
import java.util.concurrent.Callable;
import java.util.concurrent.CountDownLatch;
import picocli.CommandLine.Command;
import picocli.CommandLine.Mixin;
import picocli.CommandLine.Option;

@Command(name = "serve", mixinStandardHelpOptions = true,
        description = "Serve an index as JSON over HTTP (docs/api.md), for the Python client and other languages. "
                + "Read-only unless --writable; a read-only server sees what `needle index` adds while it runs. "
                + "Runs until stopped (Ctrl-C).")
final class ServeCommand implements Callable<Integer> {

    @Option(names = "--host", defaultValue = "127.0.0.1",
            description = "Address to bind (default: ${DEFAULT-VALUE}); anything else needs --token")
    String host;

    @Option(names = "--port", defaultValue = "7700", description = "Port (default: ${DEFAULT-VALUE}; 0 picks a free one)")
    int port;

    @Option(names = "--token",
            description = "Require 'Authorization: Bearer <token>' on every request (default: the NEEDLE_TOKEN "
                    + "environment variable, if set)")
    String token;

    @Option(names = "--writable",
            description = "Allow adding and deleting documents (PUT/DELETE /v1/document); creates the index if "
                    + "missing and takes its write lock")
    boolean writable;

    @Option(names = "--chunker",
            description = "With --writable: auto (default), markdown or recursive, as for `needle index`")
    IndexCommand.ChunkerKind chunker;

    @Mixin
    EmbedderOptions options;

    @Mixin
    RerankerOptions rerank;

    @Mixin
    RewriterOptions rewriter;

    @Mixin
    AgentOptions agent;

    /** Environment lookup; replaced in tests. */
    java.util.function.Function<String, String> env = System::getenv;

    /** Counted down to stop the server; the shutdown hook does it on Ctrl-C. */
    final CountDownLatch stop = new CountDownLatch(1);

    /** Counted down once the server and the index are closed, which the shutdown hook waits for. */
    private final CountDownLatch closed = new CountDownLatch(1);

    @Override
    public Integer call() {
        if (!writable && !Files.isDirectory(options.indexDir)) {
            System.err.println("No index at " + options.indexDir + " - run `needle index <path>` first, or serve "
                    + "with --writable to start an empty one.");
            return 2;
        }
        if (chunker != null && !writable) {
            System.err.println("--chunker has no effect without --writable");
            return 2;
        }
        if (agent.auto) {
            System.err.println("--auto is a depth clients choose per search here; start the server with --deep "
                    + "to offer both deep and auto");
            return 2;
        }
        String secret = token != null ? token : env.apply("NEEDLE_TOKEN");
        if (secret != null && secret.isBlank()) {
            // A blank token would disable authentication while looking like it was set.
            System.err.println((token != null ? "--token" : "NEEDLE_TOKEN") + " is blank; give a token or leave it unset");
            return 2;
        }
        try {
            rerank.validate(); // before loading the embedder, which may mean a download
            rewriter.validate();
            agent.validate();
            Embedder embedder = options.build();
            QueryRewriter rewrites = rewriter.build();
            Needle.Builder b = rerank.apply(Needle.builder()).indexDir(options.indexDir).embedder(embedder)
                    .queryRewriter(rewrites).readOnly(!writable);
            if (writable) {
                b.chunker(IndexCommand.chunker(chunker == null ? IndexCommand.ChunkerKind.auto : chunker));
            }
            try (Needle needle = b.build()) {
                AgentPolicy policy = agent.build();
                try (NeedleHttpServer server = NeedleHttpServer.builder(needle).host(host).port(port).token(secret)
                        .writable(writable).version(Main.VERSION)
                        .deep(policy == null ? null : new DeepSearch(needle, policy, agent.budget())).start()) {
                    System.err.printf("needle: serving %s on http://%s:%d (%s%s)%n", options.indexDir, host,
                            server.port(), writable ? "writable" : "read-only", secret == null ? "" : ", token required");
                    // The JVM halts when the hooks return: wait for the index to be closed (its lock released).
                    Runtime.getRuntime().addShutdownHook(new Thread(() -> {
                        stop.countDown();
                        try {
                            closed.await(10, java.util.concurrent.TimeUnit.SECONDS);
                        } catch (InterruptedException e) {
                            Thread.currentThread().interrupt();
                        }
                    }));
                    stop.await();
                }
            } finally {
                EmbedderOptions.release(embedder);
                rerank.release();
                rewriter.release();
                agent.release();
                closed.countDown();
            }
            return 0;
        } catch (IllegalArgumentException | IllegalStateException | dev.needle.embed.RerankException
                | dev.needle.onnx.ModelException e) {
            System.err.println(e.getMessage());
            return 2;
        } catch (java.io.IOException | java.io.UncheckedIOException e) {
            System.err.println("Could not serve: " + e.getMessage());
            return 2;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return 1;
        }
    }
}
