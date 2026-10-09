package dev.needle.core;

import dev.needle.api.model.Chunk;
import dev.needle.api.model.Document;
import dev.needle.api.model.Hit;
import dev.needle.api.model.SearchMode;
import dev.needle.api.model.SearchRequest;
import dev.needle.api.model.SearchResult;
import dev.needle.api.model.Trace;
import dev.needle.api.spi.Chunker;
import dev.needle.api.spi.Embedder;
import dev.needle.api.spi.Fuser;
import dev.needle.api.spi.Reranker;
import dev.needle.core.chunk.RecursiveChunker;
import dev.needle.core.fusion.ReciprocalRankFusion;
import dev.needle.core.index.LuceneIndex;
import java.io.Closeable;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collection;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Entry point: ingest documents and run hybrid search.
 *
 * <pre>{@code
 * try (Needle needle = Needle.builder().indexDir(Path.of(".needle")).embedder(embedder).build()) {
 *     needle.index(new Document("a", "Lucene is a search library"));
 *     SearchResult r = needle.search("search library");
 * }
 * }</pre>
 */
public final class Needle implements Closeable {

    private static final int EMBED_BATCH = 64;
    private static final int DEEPEN_FACTOR = 4;
    private static final int MAX_POOL = 1000;

    private final LuceneIndex index;
    private final Chunker chunker;
    private final Embedder embedder;
    private final Fuser fuser;
    private final Reranker reranker;
    private final boolean readOnly;
    private final int rerankDepth;

    private Needle(Builder b) {
        this.embedder = b.embedder;
        this.chunker = b.chunker;
        this.fuser = b.fuser;
        this.reranker = b.reranker;
        this.readOnly = b.readOnly;
        this.rerankDepth = b.rerankDepth;
        if (b.readOnly) {
            if (b.indexDir == null) {
                throw new IllegalArgumentException("a read-only Needle needs an indexDir");
            }
            // Dimensions come from the index itself, so no embedder.dimensions() call (which may be a paid probe).
            this.index = LuceneIndex.openReadOnly(b.indexDir);
        } else {
            this.index = new LuceneIndex(b.indexDir, embedder == null ? 0 : embedder.dimensions());
        }
    }

    public static Builder builder() {
        return new Builder();
    }

    public void index(Document document) {
        indexAll(List.of(document));
    }

    /**
     * Chunks, embeds and (re)indexes documents, then commits. Safe to repeat for the same ids.
     * Chunks from all given documents share embedding batches, so pass many documents at once.
     */
    public void indexAll(Collection<Document> documents) {
        requireWritable();
        List<Document> docs = List.copyOf(documents);
        List<List<Chunk>> chunksPerDoc = docs.stream().map(chunker::chunk).toList();
        List<Chunk> all = chunksPerDoc.stream().flatMap(List::stream).toList();
        List<float[]> vectors = embed(all);

        int offset = 0;
        for (int i = 0; i < docs.size(); i++) {
            List<Chunk> chunks = chunksPerDoc.get(i);
            List<float[]> docVectors = vectors == null ? null : vectors.subList(offset, offset + chunks.size());
            index.replaceDocument(docs.get(i).id(), chunks, docVectors);
            offset += chunks.size();
        }
        index.commit();
    }

    /**
     * Whether {@link SearchMode#SEMANTIC} (and the semantic half of HYBRID) can run: an embedder is
     * configured and the index was built with vectors. When false, HYBRID silently degrades to LEXICAL.
     */
    public boolean semanticSearchAvailable() {
        return embedder != null && index.hasVectors();
    }

    /** Ids of all indexed documents. */
    public Set<String> documentIds() {
        return index.documentIds();
    }

    public void delete(String documentId) {
        deleteAll(List.of(documentId));
    }

    /** Deletes several documents with a single commit. */
    public void deleteAll(Collection<String> documentIds) {
        requireWritable();
        documentIds.forEach(index::deleteDocument);
        index.commit();
    }

    public long chunkCount() {
        return index.chunkCount();
    }

    public SearchResult search(String query) {
        return search(SearchRequest.of(query));
    }

    public SearchResult search(SearchRequest request) {
        SearchMode mode = request.mode();
        boolean semantic = semanticSearchAvailable();
        if (mode == SearchMode.SEMANTIC && !semantic) {
            throw new IllegalStateException(
                    "SEMANTIC search requires an Embedder and an index that was built with embeddings");
        }
        if (mode == SearchMode.HYBRID && !semantic) {
            mode = SearchMode.LEXICAL;
        }

        int topK = request.topK();
        boolean rerankOn = request.rerank();
        // How many candidates the last stage wants: rerankers see the best `rerankDepth` fused candidates
        // (never fewer than the caller asked for); without reranking, just the page.
        int needed = rerankOn ? Math.max(rerankDepth, topK) : topK;
        // Over-fetch so fusion and reranking have candidates beyond the final page.
        int pool = Math.max(Math.max(topK * 5, 50), rerankOn ? rerankDepth : 0);

        float[] queryVector = null;
        long embedNanos = 0;
        if (mode != SearchMode.LEXICAL) {
            long t = System.nanoTime();
            queryVector = embedder.embedQuery(request.query());
            embedNanos = System.nanoTime() - t;
            if (queryVector.length != index.vectorDimensions()) {
                // Most often: query used a different embedder/--embed-dims than indexing did.
                throw new IllegalStateException("Index was built with " + index.vectorDimensions()
                        + "-dimensional vectors but the configured embedder produces " + queryVector.length
                        + ". Use the same embedder as when indexing, or re-index into a fresh directory.");
            }
        }

        List<Trace.Stage> stages;
        List<Hit> candidates;
        int previousCandidates = -1;
        while (true) {
            stages = new ArrayList<>();
            Map<String, List<Hit>> lists = new LinkedHashMap<>();
            if (mode != SearchMode.SEMANTIC) {
                long t = System.nanoTime();
                List<Hit> hits = index.searchLexical(request.query(), pool, request.filters());
                lists.put("lexical", hits);
                stages.add(stage("lexical", t, hits.size()));
            }
            if (mode != SearchMode.LEXICAL) {
                long t = System.nanoTime() - embedNanos; // the (one-off) query embedding counts as semantic time
                embedNanos = 0;
                List<Hit> hits = index.searchVector(queryVector, pool, request.filters());
                lists.put("semantic", hits);
                stages.add(stage("semantic", t, hits.size()));
            }

            long t = System.nanoTime();
            int total = Math.max(1, lists.values().stream().mapToInt(List::size).sum());
            candidates = fuser.fuse(lists, total);
            if (request.groupByDocument()) {
                candidates = bestChunkPerDocument(candidates);
            }
            stages.add(stage("fusion", t, candidates.size()));

            // Document-level search: if crowded chunks left too few distinct documents and a retriever
            // still had more to give, fetch deeper (once, before the reranker runs).
            int fetched = pool;
            boolean moreAvailable = lists.values().stream().anyMatch(l -> l.size() >= fetched);
            // Also stop when the deeper fetch brought no new documents: going deeper again won't either.
            boolean grew = candidates.size() > previousCandidates;
            previousCandidates = candidates.size();
            if (!request.groupByDocument() || candidates.size() >= needed || !moreAvailable || pool >= MAX_POOL
                    || !grew) {
                break;
            }
            pool = Math.min(MAX_POOL, pool * DEEPEN_FACTOR);
        }

        long t = System.nanoTime();
        Reranker active = rerankOn ? reranker : Reranker.noop();
        List<Hit> ranked = active.rerank(request.query(), candidates.subList(0, Math.min(candidates.size(), needed)), topK);
        stages.add(stage("rerank", t, ranked.size()));

        return new SearchResult(ranked, new Trace(stages));
    }

    /** Keeps the first (best-ranked) hit of each document, preserving order. */
    private static List<Hit> bestChunkPerDocument(List<Hit> hits) {
        Set<String> seen = new HashSet<>();
        List<Hit> best = new ArrayList<>();
        for (Hit hit : hits) {
            if (seen.add(hit.chunk().docId())) {
                best.add(hit);
            }
        }
        return best;
    }

    private void requireWritable() {
        if (readOnly) {
            throw new IllegalStateException("this Needle was opened read-only");
        }
    }

    private List<float[]> embed(List<Chunk> chunks) {
        if (embedder == null) {
            return null;
        }
        List<float[]> vectors = new ArrayList<>(chunks.size());
        for (int i = 0; i < chunks.size(); i += EMBED_BATCH) {
            List<String> batch =
                    chunks.subList(i, Math.min(chunks.size(), i + EMBED_BATCH)).stream().map(Chunk::text).toList();
            vectors.addAll(embedder.embedDocuments(batch));
        }
        return vectors;
    }

    private static Trace.Stage stage(String name, long startNanos, int count) {
        return new Trace.Stage(name, Duration.ofNanos(System.nanoTime() - startNanos), count);
    }

    @Override
    public void close() {
        index.close();
    }

    public static final class Builder {
        private Path indexDir;
        private Embedder embedder;
        private Chunker chunker = new RecursiveChunker();
        private Fuser fuser = new ReciprocalRankFusion();
        private Reranker reranker = Reranker.noop();
        private boolean readOnly;
        private int rerankDepth = 50;

        /**
         * How many fused candidates are sent to the {@link Reranker} (default 50; at least {@code topK}
         * are always sent). Larger values can recover more relevant results but cost more per query.
         */
        public Builder rerankDepth(int depth) {
            if (depth < 1) {
                throw new IllegalArgumentException("rerankDepth must be >= 1");
            }
            this.rerankDepth = depth;
            return this;
        }

        /**
         * Opens an existing index for searching only: no write lock, no commits, so queries can run
         * alongside an indexer. Requires {@link #indexDir}; indexing and deleting then throw.
         */
        public Builder readOnly(boolean readOnly) {
            this.readOnly = readOnly;
            return this;
        }

        /** Where to persist the index; omit for an in-memory index. */
        public Builder indexDir(Path dir) {
            this.indexDir = dir;
            return this;
        }

        /** Enables semantic search. Omit for BM25-only. */
        public Builder embedder(Embedder embedder) {
            this.embedder = embedder;
            return this;
        }

        public Builder chunker(Chunker chunker) {
            this.chunker = chunker;
            return this;
        }

        public Builder fuser(Fuser fuser) {
            this.fuser = fuser;
            return this;
        }

        public Builder reranker(Reranker reranker) {
            this.reranker = reranker;
            return this;
        }

        public Needle build() {
            return new Needle(this);
        }
    }
}
