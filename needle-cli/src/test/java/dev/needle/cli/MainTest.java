package dev.needle.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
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
}
