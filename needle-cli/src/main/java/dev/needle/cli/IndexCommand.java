package dev.needle.cli;

import dev.needle.api.model.Document;
import dev.needle.core.Needle;
import dev.needle.ingest.FileSystemSource;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.stream.Stream;
import picocli.CommandLine.Command;
import picocli.CommandLine.Mixin;
import picocli.CommandLine.Parameters;

@Command(name = "index", mixinStandardHelpOptions = true,
        description = "Index a directory (or single file) of text documents. Safe to re-run: documents are upserted by path.")
final class IndexCommand implements Callable<Integer> {

    @Parameters(index = "0", description = "Directory or file to index")
    Path source;

    @Mixin
    EmbedderOptions options;

    @Override
    public Integer call() throws Exception {
        if (!Files.exists(source)) {
            System.err.println("No such path: " + source);
            return 2;
        }
        if (options.indexDir.getParent() != null) {
            Files.createDirectories(options.indexDir.getParent());
        }
        try (Needle needle = Needle.builder().indexDir(options.indexDir).embedder(options.build()).build();
                Stream<Document> docs = new FileSystemSource(source, FileSystemSource.DEFAULT_EXTENSIONS,
                        p -> System.err.println("skipped (not UTF-8): " + p)).documents()) {
            List<Document> all = docs.toList();
            needle.indexAll(all);
            System.out.printf("Indexed %d documents -> %d chunks in %s%n", all.size(), needle.chunkCount(),
                    options.indexDir);
        }
        return 0;
    }
}
