package dev.needle.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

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
        assertTrue(msg.contains("built with 128-dimensional") && msg.contains("produces 256"), msg);
        assertTrue(!msg.contains("\tat "), "no stack trace expected: " + msg);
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
}
