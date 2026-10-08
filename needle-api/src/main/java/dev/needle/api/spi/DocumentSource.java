package dev.needle.api.spi;

import dev.needle.api.model.Document;
import java.util.stream.Stream;

/** A producer of documents (filesystem, git, S3, ...). The returned stream must be closed. */
public interface DocumentSource {
    Stream<Document> documents();
}
