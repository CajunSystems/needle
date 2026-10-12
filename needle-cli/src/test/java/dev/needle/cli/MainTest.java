package dev.needle.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.needle.onnx.OnnxRerankerModel;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import picocli.CommandLine;

class MainTest {

    private static String run(int expectedExit, String... args) {
        PrintStream original = System.out;
        ByteArrayOutputStream buf = new ByteArrayOutputStream();
        System.setOut(new PrintStream(buf, true));
        try {
            assertEquals(expectedExit, new CommandLine(new Main()).execute(args));
        } finally {
            System.setOut(original);
        }
        return buf.toString();
    }

    /** Runs the CLI expecting {@code expectedExit} and returns what it printed to stderr. */
    private static String runForStderr(int expectedExit, String... args) {
        PrintStream originalErr = System.err;
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        System.setErr(new PrintStream(err, true));
        try {
            run(expectedExit, args);
        } finally {
            System.setErr(originalErr);
        }
        String msg = err.toString();
        assertTrue(!msg.contains("\tat "), "no stack trace expected: " + msg);
        return msg;
    }

    @Test
    void indexThenQueryEndToEnd(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("lucene.md"), "Lucene provides BM25 ranking and HNSW vector search.");
        Files.writeString(docs.resolve("cooking.md"), "Simmer the tomato sauce for twenty minutes.");
        String index = tmp.resolve("idx").toString();

        assertTrue(run(0, "index", docs.toString(), "-i", index).contains("Indexed 2 documents"));

        String out = run(0, "query", "BM25 ranking", "-i", index, "-k", "1", "--explain");
        assertTrue(out.startsWith("1. lucene.md"), out);
        assertTrue(out.contains("fusion"), out);
    }

    @Test
    void queryWithADifferentEmbedderSizeFailsCleanlyWithoutAStackTrace(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("a.md"), "hello world");
        String index = tmp.resolve("idx").toString();
        run(0, "index", docs.toString(), "-i", index, "--embed-dims", "128");

        PrintStream originalErr = System.err;
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        System.setErr(new PrintStream(err, true));
        try {
            run(2, "query", "hello", "-i", index); // default hashing embedder = 256 dims
        } finally {
            System.setErr(originalErr);
        }
        String msg = err.toString();
        // Caught when the index opens: the fingerprint names the size, so no query-time size check is reached.
        assertTrue(msg.contains("embedder hashing:v1:128 but the configured embedder is hashing:v1:256"), msg);
        assertTrue(!msg.contains("\tat "), "no stack trace expected: " + msg);
    }

    @Test
    void queryingWithAnotherEmbeddingModelOfTheSameSizeFailsClearly(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("a.md"), "alpha");
        String index = tmp.resolve("idx").toString();
        run(0, "index", docs.toString(), "-i", index); // hashing embedder, 256 dimensions

        // Same size, different model: rejected when the index opens, before any embedding request.
        String err = runForStderr(2, "query", "alpha", "-i", index, "--embedder", "openai",
                "--embed-url", "http://127.0.0.1:1/v1", "--embed-model", "some-model", "--embed-dims", "256");
        assertTrue(err.contains("embedder hashing:v1:256 but the configured embedder is openai-compatible:some-model"),
                err);
    }

    @Test
    void anIndexFromBeforeFingerprintsKeepsTheSizeCheckAndWarnsWhenWrittenTo(@TempDir Path tmp) throws Exception {
        Path index = tmp.resolve("idx");
        // An index as the previous release wrote it: vector size recorded, no embedder fingerprint.
        new dev.needle.core.index.LuceneIndex(index, 128).close();
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("a.md"), "hello world");

        String warning = runForStderr(0, "index", docs.toString(), "-i", index.toString(), "--embed-dims", "128");
        assertTrue(warning.contains("predates embedder fingerprints"), warning);

        String err = runForStderr(2, "query", "hello", "-i", index.toString()); // default hashing = 256 dims
        assertTrue(err.contains("built with 128-dimensional") && err.contains("produces 256"), err);
    }

    @Test
    void evalComparesModesAndListsMisses(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("lucene.md"), "Lucene provides BM25 ranking and HNSW vector search.");
        Files.writeString(docs.resolve("cooking.md"), "Simmer the tomato sauce for twenty minutes.");
        Path queries = Files.writeString(tmp.resolve("q.jsonl"), """
                {"id": "q1", "query": "BM25 ranking", "relevant": ["lucene.md"]}
                {"id": "q2", "query": "tomato sauce", "relevant": {"cooking.md": 2}}
                {"id": "q3", "query": "quantum chromodynamics", "relevant": ["cooking.md"]}
                """);
        String index = tmp.resolve("idx").toString();
        run(0, "index", docs.toString(), "-i", index);

        String out = run(0, "eval", queries.toString(), "-i", index, "--modes", "LEXICAL,HYBRID",
                "--ks", "1,3", "--show-misses");
        assertTrue(out.contains("3 queries") && out.contains("LEXICAL") && out.contains("HYBRID"), out);
        assertTrue(out.contains("recall@1") && out.contains("ndcg@3") && out.contains("mrr@3"), out);
        assertTrue(out.contains("[q3] quantum chromodynamics"), "q3 matches nothing lexically: " + out);

        Path json = tmp.resolve("report.json");
        run(0, "eval", queries.toString(), "-i", index, "--modes", "LEXICAL", "--json", json.toString());
        assertTrue(Files.readString(json).contains("\"label\" : \"LEXICAL\""));
    }

    @Test
    void evalWithMalformedQueriesFailsCleanly(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("a.md"), "hello");
        String index = tmp.resolve("idx").toString();
        run(0, "index", docs.toString(), "-i", index);
        Path bad = Files.writeString(tmp.resolve("bad.jsonl"), "{\"query\": \"x\"}\n");
        run(2, "eval", bad.toString(), "-i", index);
    }

    @Test
    void queryWithoutIndexFailsCleanly(@TempDir Path tmp) {
        run(2, "query", "anything", "-i", tmp.resolve("missing").toString());
    }

    @Test
    void pruneRemovesDeletedFilesButPlainReindexKeepsThem(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("a.md"), "zebra stripes");
        Files.writeString(docs.resolve("b.md"), "giraffe neck");
        String index = tmp.resolve("idx").toString();
        run(0, "index", docs.toString(), "-i", index);

        Files.move(docs.resolve("a.md"), docs.resolve("c.md"));
        run(0, "index", docs.toString(), "-i", index);
        assertTrue(run(0, "query", "zebra", "-i", index).contains("a.md"), "without --prune the stale file stays");

        assertTrue(run(0, "index", docs.toString(), "-i", index, "--prune").contains("pruned 1"));
        String out = run(0, "query", "zebra", "-i", index);
        assertTrue(out.contains("c.md") && !out.contains("a.md"), out);
    }

    @Test
    void openAiV3ModelsDefaultToTheLuceneDimensionLimit() {
        EmbedderOptions o = parse("--embedder", "openai");
        assertEquals(1024, o.effectiveDims());
        assertEquals(256, parse("--embedder", "openai", "--embed-dims", "256").effectiveDims());
        assertEquals(null, parse("--embedder", "openai", "--embed-model", "nomic-embed-text").effectiveDims());
    }

    private static EmbedderOptions parse(String... args) {
        EmbedderOptions o = new EmbedderOptions();
        new CommandLine(o).parseArgs(args);
        return o;
    }

    /** A fake /rerank endpoint that prefers shorter documents; returns the base URL. */
    private static com.sun.net.httpserver.HttpServer rerankServer(java.util.concurrent.atomic.AtomicInteger calls)
            throws Exception {
        var server = com.sun.net.httpserver.HttpServer.create(new java.net.InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/rerank", exchange -> {
            calls.incrementAndGet();
            var req = new com.fasterxml.jackson.databind.ObjectMapper().readTree(exchange.getRequestBody().readAllBytes());
            var results = new StringBuilder();
            for (int i = 0; i < req.get("documents").size(); i++) {
                int len = req.get("documents").get(i).asText().length();
                results.append(i == 0 ? "" : ",").append("{\"index\":").append(i)
                        .append(",\"relevance_score\":").append(1.0 / len).append("}");
            }
            byte[] out = ("{\"results\":[" + results + "]}").getBytes(java.nio.charset.StandardCharsets.UTF_8);
            exchange.sendResponseHeaders(200, out.length);
            exchange.getResponseBody().write(out);
            exchange.close();
        });
        server.start();
        return server;
    }

    @Test
    void queryAndEvalUseAnHttpReranker(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("long.md"), "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda");
        Files.writeString(docs.resolve("short.md"), "alpha beta");
        String idx = tmp.resolve("idx").toString();
        run(0, "index", docs.toString(), "-i", idx, "--embedder", "none");
        Path q = queries(tmp, "{\"query\": \"alpha beta\", \"relevant\": [\"short.md\"]}\n");

        var calls = new java.util.concurrent.atomic.AtomicInteger();
        var server = rerankServer(calls);
        try {
            String url = "http://127.0.0.1:" + server.getAddress().getPort() + "/rerank";
            String[] flags = {"--embedder", "none", "--reranker", "http", "--rerank-url", url, "--rerank-model", "m"};

            String plain = run(0, "query", "alpha beta", "-i", idx, "--embedder", "none", "-k", "2");
            String reranked = run(0, concat(new String[] {"query", "alpha beta", "-i", idx, "-k", "2", "--explain"}, flags));
            assertTrue(reranked.indexOf("short.md") < reranked.indexOf("long.md"), reranked);
            assertTrue(reranked.contains("rerank=1"), "rerank rank shown with --explain: " + reranked);
            assertTrue(plain.contains("long.md") && plain.contains("short.md"));
            assertEquals(1, calls.get());

            String eval = run(0, concat(new String[] {"eval", q.toString(), "-i", idx, "--ks", "1", "--warmup", "0"}, flags));
            assertTrue(eval.contains("LEXICAL") && eval.contains("LEXICAL+rerank"), eval);
            assertTrue(eval.contains("includes reranker calls"), eval);
            assertEquals(2, calls.get(), "one more rerank call per query (warm-up 0)");
        } finally {
            server.stop(0);
        }

        // Misconfiguration is a one-line error.
        String err = runForStderr(2, "query", "x", "-i", idx, "--embedder", "none", "--reranker", "http");
        assertTrue(err.contains("--rerank-url"), err);

        // Reranker settings without a reranker must not be silently ignored (default depth included).
        for (String[] stray : new String[][] {
                {"--rerank-url", "http://localhost:1/rerank"}, {"--rerank-model", "m"}, {"--rerank-depth", "0"},
                {"--rerank-key-env", "X"}}) {
            for (String cmd : new String[] {"query", "eval"}) {
                String target = cmd.equals("query") ? "x" : q.toString();
                String[] args = concat(new String[] {cmd, target, "-i", idx, "--embedder", "none"}, stray);
                assertTrue(runForStderr(2, args).contains("no effect without --reranker onnx|http"), cmd + " " + stray[0]);
            }
        }
    }

    @Test
    void rewriterSettingsWithoutARewriterAreRefused(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("a.md"), "alpha");
        String idx = tmp.resolve("idx").toString();
        run(0, "index", docs.toString(), "-i", idx, "--embedder", "none");
        Path q = queries(tmp, "{\"query\": \"alpha\", \"relevant\": [\"a.md\"]}\n");

        for (String[] stray : new String[][] {
                {"--rewrite-model", "m"}, {"--rewrite-corpus", "docs"}, {"--rewrite-queries", "2"}, {"--no-rewrite-hyde"}}) {
            for (String cmd : new String[] {"query", "eval"}) {
                String target = cmd.equals("query") ? "x" : q.toString();
                String[] args = concat(new String[] {cmd, target, "-i", idx, "--embedder", "none"}, stray);
                assertTrue(runForStderr(2, args).contains("no effect without --rewriter anthropic"), cmd + " " + stray[0]);
            }
        }
        String err = runForStderr(2, "query", "x", "-i", idx, "--embedder", "none", "--rewriter", "anthropic",
                "--rewrite-queries", "0", "--no-rewrite-hyde");
        assertTrue(err.contains("nothing to rewrite"), err);
    }

    @Test
    void deepSettingsWithoutDeepAreRefused(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("a.md"), "alpha");
        String idx = tmp.resolve("idx").toString();
        run(0, "index", docs.toString(), "-i", idx, "--embedder", "none");
        Path q = queries(tmp, "{\"query\": \"alpha\", \"relevant\": [\"a.md\"]}\n");

        for (String[] stray : new String[][] {{"--deep-model", "m"}, {"--deep-rounds", "2"}, {"--deep-corpus", "docs"}}) {
            for (String cmd : new String[] {"query", "eval"}) {
                String target = cmd.equals("query") ? "x" : q.toString();
                String[] args = concat(new String[] {cmd, target, "-i", idx, "--embedder", "none"}, stray);
                assertTrue(runForStderr(2, args).contains("no effect without --deep"), cmd + " " + stray[0]);
            }
        }
    }

    @Test
    void autoIsRefusedWithDeepOrWithoutHybrid(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("a.md"), "alpha");
        String idx = tmp.resolve("idx").toString();
        run(0, "index", docs.toString(), "-i", idx, "--embedder", "none");
        Path q = queries(tmp, "{\"query\": \"alpha\", \"relevant\": [\"a.md\"]}\n");

        String both = runForStderr(2, "query", "x", "-i", idx, "--embedder", "none", "--deep", "--auto");
        assertTrue(both.contains("--deep and --auto are alternatives"), both);
        String lexical = runForStderr(2, "eval", q.toString(), "-i", idx, "--embedder", "none", "--modes", "LEXICAL", "--auto");
        assertTrue(lexical.contains("--auto needs HYBRID"), lexical);
    }

    @Test
    void mcpRefusesAMissingIndexAndAuto(@TempDir Path tmp) throws Exception {
        String missing = runForStderr(2, "mcp", "-i", tmp.resolve("nope").toString(), "--embedder", "none");
        assertTrue(missing.contains("No index at"), missing);

        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("a.md"), "alpha");
        String idx = tmp.resolve("idx").toString();
        run(0, "index", docs.toString(), "-i", idx, "--embedder", "none");
        String auto = runForStderr(2, "mcp", "-i", idx, "--embedder", "none", "--auto");
        assertTrue(auto.contains("start the server with --deep"), auto);
    }

    @Test
    void serveRefusesAMissingIndexAndFlagsWithoutEffect(@TempDir Path tmp) throws Exception {
        String missing = runForStderr(2, "serve", "-i", tmp.resolve("nope").toString(), "--embedder", "none");
        assertTrue(missing.contains("No index at") && missing.contains("--writable"), missing);

        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("a.md"), "alpha");
        String idx = tmp.resolve("idx").toString();
        run(0, "index", docs.toString(), "-i", idx, "--embedder", "none");
        String chunker = runForStderr(2, "serve", "-i", idx, "--embedder", "none", "--chunker", "markdown");
        assertTrue(chunker.contains("--chunker has no effect without --writable"), chunker);
        String auto = runForStderr(2, "serve", "-i", idx, "--embedder", "none", "--auto");
        assertTrue(auto.contains("start the server with --deep"), auto);
        String blank = runForStderr(2, "serve", "-i", idx, "--embedder", "none", "--token", " ");
        assertTrue(blank.contains("--token is blank"), blank);
    }

    @Test
    void contextPrintsTheSurroundingTextAndStrayContextFlagsAreRefused(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("a.md"), "# Guide\n\n## Setup\n\nInstall it first.\n\n## Errors\n\nERR_4521 means the disk is full.");
        String idx = tmp.resolve("idx").toString();
        run(0, "index", docs.toString(), "-i", idx, "--embedder", "none");

        String out = run(0, "query", "ERR_4521", "-i", idx, "--embedder", "none", "-k", "1", "--context", "neighbours");
        assertTrue(out.contains("ERR_4521") && out.contains("Install it first"), out);

        for (String[] stray : new String[][] {{"--context-neighbours", "2"}, {"--context-chars", "100"}}) {
            String err = runForStderr(2, concat(new String[] {"query", "x", "-i", idx, "--embedder", "none"}, stray));
            assertTrue(err.contains("no effect without --context"), err);
        }
        String err = runForStderr(2, "query", "x", "-i", idx, "--embedder", "none", "--context", "section",
                "--context-neighbours", "2");
        assertTrue(err.contains("only applies to --context neighbours"), err);
    }

    @Test
    void linksPullInTheLinkedPage(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("guide.md"), "# Guide\n\nLock with uv. Details in [the lockfile](ref.md#format).");
        Files.writeString(docs.resolve("ref.md"), "# Reference\n\n## Format\n\nThe file is TOML.");
        String idx = tmp.resolve("idx").toString();
        run(0, "index", docs.toString(), "-i", idx, "--embedder", "none");

        String out = run(0, "query", "lock with uv", "-i", idx, "--embedder", "none", "--links", "--explain");
        assertTrue(out.contains("ref.md") && out.contains("links="), out);
    }

    @Test
    void aMissingRerankApiKeyProducesAHintNotJustA401(@TempDir Path tmp) throws Exception {
        Path idx = smallIndex(tmp, "--embedder", "none");
        var calls = new java.util.concurrent.atomic.AtomicInteger();
        var server = rerankServer(calls);
        try {
            String url = "http://127.0.0.1:" + server.getAddress().getPort() + "/rerank";
            // run() asserts exit 0: the request still goes out without a key (local servers need none).
            PrintStream originalErr = System.err;
            ByteArrayOutputStream err = new ByteArrayOutputStream();
            System.setErr(new PrintStream(err, true));
            try {
                run(0, "query", "BM25", "-i", idx.toString(), "--embedder", "none", "--reranker", "http",
                        "--rerank-url", url, "--rerank-model", "m", "--rerank-key-env", "NEEDLE_TEST_SURELY_UNSET");
            } finally {
                System.setErr(originalErr);
            }
            assertTrue(err.toString().contains("$NEEDLE_TEST_SURELY_UNSET is not set"), err.toString());
            assertEquals(1, calls.get());
        } finally {
            server.stop(0);
        }
    }

    private static String[] concat(String[] a, String[] b) {
        String[] out = java.util.Arrays.copyOf(a, a.length + b.length);
        System.arraycopy(b, 0, out, a.length, b.length);
        return out;
    }

    private Path smallIndex(Path tmp, String... indexFlags) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("a.md"), "Lucene provides BM25 ranking.");
        Files.writeString(docs.resolve("b.md"), "Simmer the tomato sauce.");
        List<String> args = new java.util.ArrayList<>(List.of("index", docs.toString(), "-i", tmp.resolve("idx").toString()));
        args.addAll(List.of(indexFlags));
        run(0, args.toArray(String[]::new));
        return tmp.resolve("idx");
    }

    private static Path queries(Path tmp, String content) throws Exception {
        Files.createDirectories(tmp);
        return Files.writeString(tmp.resolve("q.jsonl"), content);
    }

    @Test
    void evalOnALexicalOnlyIndexRunsLexicalAndRefusesMislabelledModes(@TempDir Path tmp) throws Exception {
        Path idx = smallIndex(tmp, "--embedder", "none");
        Path q = queries(tmp, "{\"query\": \"BM25\", \"relevant\": [\"a.md\"]}\n");

        // Default embedder flag is 'hashing', but the index has no vectors: default modes must adapt to the index.
        String out = run(0, "eval", q.toString(), "-i", idx.toString());
        assertTrue(out.contains("LEXICAL") && !out.contains("HYBRID") && !out.contains("SEMANTIC"), out);

        // HYBRID would silently be LEXICAL here; refuse rather than print a mislabelled column.
        String err = runForStderr(2, "eval", q.toString(), "-i", idx.toString(), "--modes", "LEXICAL,HYBRID");
        assertTrue(err.contains("built without vectors"), err);

        // --embedder none on an index that does have vectors is refused the same way.
        Path full = smallIndex(tmp.resolve("full"));
        err = runForStderr(2, "eval", q.toString(), "-i", full.toString(), "--embedder", "none", "--modes", "HYBRID");
        assertTrue(err.contains("--embedder none"), err);
    }

    @Test
    void evalFailsOnLabelsThatAreNotInTheIndex(@TempDir Path tmp) throws Exception {
        Path idx = smallIndex(tmp);
        Path q = queries(tmp, "{\"query\": \"BM25\", \"relevant\": [\"./docs/a.md\"]}\n");

        String err = runForStderr(2, "eval", q.toString(), "-i", idx.toString());
        assertTrue(err.contains("./docs/a.md") && err.contains("not in the index") && err.contains("e.g. a.md"), err);

        // --allow-unknown-ids downgrades to a warning and still runs.
        assertTrue(run(0, "eval", q.toString(), "-i", idx.toString(), "--allow-unknown-ids").contains("recall@1"));
    }

    @Test
    void evalInputErrorsAreOneLineNotStackTraces(@TempDir Path tmp) throws Exception {
        Path idx = smallIndex(tmp);
        assertTrue(runForStderr(2, "eval", tmp.resolve("typo.jsonl").toString(), "-i", idx.toString())
                .startsWith("Queries file not found: "));
        Path q = queries(tmp, "{\"query\": \"BM25\", \"relevant\": [\"a.md\"]}\n");
        assertTrue(runForStderr(2, "eval", q.toString(), "-i", idx.toString(), "--warmup", "-3")
                .contains("warmupRuns"));
        Path dup = queries(tmp.resolve("d"), "{\"id\":\"x\",\"query\":\"a\",\"relevant\":[\"a.md\"]}\n"
                + "{\"id\":\"x\",\"query\":\"b\",\"relevant\":[\"b.md\"]}\n");
        assertTrue(runForStderr(2, "eval", dup.toString(), "-i", idx.toString()).contains("duplicate id 'x'"));
    }

    @Test
    void evalEmbedsEachQueryOnceAndWritesAValidJsonArray(@TempDir Path tmp) throws Exception {
        Path idx = smallIndex(tmp);
        Path q = queries(tmp, "{\"id\":\"q1\",\"query\":\"BM25\",\"relevant\":[\"a.md\"]}\n"
                + "{\"id\":\"q2\",\"query\":\"tomato\",\"relevant\":[\"b.md\"]}\n");
        Path json = tmp.resolve("r.json");

        String out = run(0, "eval", q.toString(), "-i", idx.toString(), "--json", json.toString());
        assertTrue(out.contains("SEMANTIC") && out.contains("excluded from latency"), out);
        assertTrue(out.contains("fewer than 20 queries"), out);

        var tree = new com.fasterxml.jackson.databind.ObjectMapper().readTree(json.toFile());
        assertTrue(tree.isArray() && tree.size() == 3, "one report per default mode: " + tree);
        assertEquals("LEXICAL", tree.get(0).get("label").asText());
    }

    @Test
    void onnxModelDirWithoutTheOnnxEmbedderIsRefused(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("a.md"), "anything");

        String err = runForStderr(2, "index", docs.toString(), "-i", tmp.resolve("idx").toString(),
                "--onnx-model-dir", tmp.toString());

        assertTrue(err.contains("--onnx-model-dir has no effect without --embedder onnx"), err);
    }

    @Test
    void embedDimsWithTheOnnxEmbedderIsRefused(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("a.md"), "anything");

        // The model's width is fixed by its weights, so honouring --embed-dims is impossible; saying so
        // beats building an index whose vectors are not the size the user asked for.
        Path parent = tmp.resolve("new");
        String err = runForStderr(2, "index", docs.toString(), "-i", parent.resolve("idx").toString(),
                "--embedder", "onnx", "--embed-dims", "256");

        assertTrue(err.contains("--embed-dims has no effect with --embedder onnx"), err);
        assertTrue(err.contains("384"), "names the model's actual width: " + err);
        assertTrue(!Files.exists(parent), "a rejected flag must not create directories");
    }

    @Test
    void modelLoadErrorsAreOneLineInEveryCommand(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("a.md"), "anything");
        Path index = Files.createDirectories(tmp.resolve("idx"));
        Path queries = tmp.resolve("q.jsonl");
        Files.writeString(queries, "{\"id\": \"q1\", \"query\": \"anything\", \"relevant\": [\"a.md\"]}\n");
        Path emptyModelDir = Files.createDirectories(tmp.resolve("model"));
        String[] onnx = {"-i", index.toString(), "--embedder", "onnx", "--onnx-model-dir", emptyModelDir.toString()};

        for (String[] command : List.of(
                new String[] {"index", docs.toString()},
                new String[] {"query", "anything"},
                new String[] {"eval", queries.toString()})) {
            String[] args = java.util.stream.Stream.concat(List.of(command).stream(), List.of(onnx).stream())
                    .toArray(String[]::new);
            String err = runForStderr(2, args);
            assertTrue(err.contains("Model directory " + emptyModelDir), command[0] + ": " + err);
        }
    }

    @Test
    void aFileThatIsNotAnOnnxModelIsOneLine(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("a.md"), "anything");
        Path modelDir = Files.createDirectories(tmp.resolve("model"));
        Files.writeString(modelDir.resolve("model.onnx"), "not a model");
        Files.write(modelDir.resolve("vocab.txt"), List.of("[PAD]", "[UNK]", "[CLS]", "[SEP]", "anything"));

        String err = runForStderr(2, "index", docs.toString(), "-i", tmp.resolve("idx").toString(),
                "--embedder", "onnx", "--onnx-model-dir", modelDir.toString());

        assertTrue(err.contains("Cannot load ONNX model"), err);
    }

    @Test
    void anUnknownOnnxModelNamesTheOnesThatExist(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("a.md"), "anything");

        String err = runForStderr(2, "index", docs.toString(), "-i", tmp.resolve("idx").toString(),
                "--embedder", "onnx", "--onnx-model", "not-a-model");

        assertTrue(err.contains("not-a-model"), err);
        assertTrue(err.contains("bge-small-en-v1.5"), "lists the known models: " + err);
    }

    @Test
    void onnxRerankerFlagsAreCheckedAgainstTheChosenReranker(@TempDir Path tmp) throws Exception {
        String idx = Files.createDirectories(tmp.resolve("idx")).toString();

        String err = runForStderr(2, "query", "x", "-i", idx, "--embedder", "none", "--reranker", "http",
                "--rerank-url", "http://localhost:1/rerank", "--rerank-model", "m",
                "--rerank-onnx-model", OnnxRerankerModel.DEFAULT_ID);
        assertTrue(err.contains("only apply to --reranker onnx"), err);

        err = runForStderr(2, "query", "x", "-i", idx, "--embedder", "none", "--reranker", "onnx",
                "--rerank-url", "http://localhost:1/rerank");
        assertTrue(err.contains("only apply to --reranker http"), err);

        err = runForStderr(2, "query", "x", "-i", idx, "--embedder", "none", "--reranker", "onnx",
                "--rerank-onnx-model", "not-a-reranker");
        assertTrue(err.contains("not-a-reranker") && err.contains(OnnxRerankerModel.DEFAULT_ID), err);
    }

    @Test
    void anOnnxRerankerModelDirWithoutTheModelIsOneLine(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("a.md"), "anything");
        String idx = tmp.resolve("idx").toString();
        run(0, "index", docs.toString(), "-i", idx, "--embedder", "none");
        Path emptyModelDir = Files.createDirectories(tmp.resolve("model"));

        String err = runForStderr(2, "query", "anything", "-i", idx, "--embedder", "none",
                "--reranker", "onnx", "--rerank-onnx-model-dir", emptyModelDir.toString());

        assertTrue(err.contains("Model directory " + emptyModelDir), err);
    }

    @Test
    void markdownIsChunkedAtHeadingsByDefault(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        Files.writeString(docs.resolve("guide.md"), "# Guide\n\n## Install\n\n" + "Run the installer. ".repeat(40)
                + "\n\n## Uninstall\n\n" + "Drag the app to the bin. ".repeat(40));
        Files.writeString(docs.resolve("page.html"), "<h1>Keys</h1><p>Rotate them often.</p><script>x()</script>");
        String index = tmp.resolve("idx").toString();

        run(0, "index", docs.toString(), "-i", index);

        String out = run(0, "query", "bin", "-i", index, "-k", "1");
        assertTrue(out.contains("Guide > Uninstall"), "the hit is prefixed with its heading path: " + out);
        out = run(0, "query", "rotate", "-i", index, "-k", "1");
        assertTrue(out.contains("Keys") && !out.contains("<h1>") && !out.contains("x()"), "HTML is converted: " + out);
    }

    @Test
    void readsOfficeDocumentsUnlessTextOnly(@TempDir Path tmp) throws Exception {
        Path docs = Files.createDirectories(tmp.resolve("docs"));
        try (var doc = new org.apache.poi.xwpf.usermodel.XWPFDocument();
                var out = Files.newOutputStream(docs.resolve("handbook.docx"))) {
            doc.createParagraph().createRun().setText("Rotate API keys every ninety days.");
            doc.write(out);
        }
        Files.writeString(docs.resolve("broken.pdf"), "%PDF-1.7\ngarbage");

        String err = runForStderr(0, "index", docs.toString(), "-i", tmp.resolve("idx").toString());
        assertTrue(err.contains("skipped (unreadable") && err.contains("broken.pdf"), err);
        assertTrue(!err.contains("SLF4J") && !err.contains("Log4j"), "no logging noise: " + err);
        String out = run(0, "query", "ninety days", "-i", tmp.resolve("idx").toString(), "-k", "1");
        assertTrue(out.startsWith("1. handbook.docx"), out);

        String textOnly = run(0, "index", docs.toString(), "-i", tmp.resolve("idx2").toString(), "--text-only");
        assertTrue(textOnly.contains("Indexed 0 documents"), textOnly);
    }

    @Test
    void helpListsTheOnnxEmbedder() {
        String out = run(0, "index", "--help");

        assertTrue(out.contains("onnx"), out);
    }
}
