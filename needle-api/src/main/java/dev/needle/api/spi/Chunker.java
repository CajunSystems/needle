package dev.needle.api.spi;

import dev.needle.api.model.Chunk;
import dev.needle.api.model.Document;
import java.util.List;

/** Splits a document into retrievable chunks. Implementations must be thread-safe. */
public interface Chunker {
    List<Chunk> chunk(Document document);
}
