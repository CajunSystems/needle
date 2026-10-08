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
    void queryWithoutIndexFailsCleanly(@TempDir Path tmp) {
        run(2, "query", "anything", "-i", tmp.resolve("missing").toString());
    }
}
