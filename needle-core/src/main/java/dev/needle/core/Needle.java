package dev.needle.core;

import dev.needle.api.model.Chunk;
import dev.needle.api.model.Document;
import dev.needle.api.model.Hit;
import dev.needle.api.model.HitContext;
import dev.needle.api.model.SearchMode;
import dev.needle.api.model.SearchRequest;
import dev.needle.api.model.SearchResult;
import dev.needle.api.model.Trace;
import dev.needle.api.spi.Chunker;
import dev.needle.api.spi.Embedder;
import dev.needle.api.spi.Fuser;
import dev.needle.api.spi.QueryRewriter;
import dev.needle.api.spi.Reranker;
import dev.needle.core.chunk.RecursiveChunker;
import dev.needle.core.context.ContextExpander;
import dev.needle.core.links.LinkFollower;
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
    /** Fused candidates whose outgoing links are followed. */
    private static final int LINK_SOURCES = 10;

    private final LuceneIndex index;
    private final Chunker chunker;
    private final Embedder embedder;
    private final Fuser fuser;
    private final Reranker reranker;
    private final boolean rerankerConfigured;
    private final QueryRewriter rewriter;
    private final boolean readOnly;
    private final int rerankDepth;

    private Needle(Builder b) {
        this.embedder = b.embedder;
        this.chunker = b.chunker;
        this.fuser = b.fuser;
        this.reranker = b.reranker;
        this.rerankerConfigured = b.rerankerConfigured;
        this.rewriter = b.rewriter;
        this.readOnly = b.readOnly;
        this.rerankDepth = b.rerankDepth;
        if (b.readOnly) {
            if (b.indexDir == null) {
                throw new IllegalArgumentException("a read-only Needle needs an indexDir");
            }
            // Dimensions come from the index itself, so no embedder.dimensions() call (which may be a paid probe).
            this.index = LuceneIndex.openReadOnly(b.indexDir, embedder == null ? null : embedder.fingerprint());
        } else {
            if (embedder != null) {
                // Before dimensions(), which can be a billed probe: a wrong embedder is refused for free.
                LuceneIndex.checkFingerprint(LuceneIndex.recordedFingerprint(b.indexDir), embedder.fingerprint());
            }
            this.index = new LuceneIndex(b.indexDir, embedder == null ? 0 : embedder.dimensions(),
                    embedder == null ? null : embedder.fingerprint());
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

    /**
     * The fingerprint of the embedder the index's vectors were built with, or null if unknown: a lexical-only
     * index, one built by an embedder without a fingerprint, or one from before fingerprints were recorded.
     * When null, a different embedder of the same vector size is not detected.
     */
    public String indexedEmbedderFingerprint() {
        return index.embedderFingerprint();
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

    /** Whether the index records links, so {@link SearchRequest#followLinks()} can be used. */
    public boolean hasLinkData() {
        return index.hasLinkData();
    }

    /** Whether a reranker was configured, so {@link SearchRequest#rerank()} has an effect. */
    public boolean hasReranker() {
        return rerankerConfigured;
    }

    /** Whether a query rewriter was configured, so {@link SearchRequest#rewrite()} has an effect. */
    public boolean hasQueryRewriter() {
        return rewriter != null;
    }

    /**
     * For a read-only {@code Needle} that stays open: makes documents indexed since it was opened searchable.
     * Throws if the index was replaced by one built differently (see {@code LuceneIndex#refresh}).
     */
    public void refresh() {
        index.refresh();
    }

    /** Every chunk of one document, in order; empty if no such document. */
    public List<Chunk> documentChunks(String documentId) {
        return index.documentChunks(documentId);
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
        if (request.followLinks() && !index.hasLinkData()) {
            throw new IllegalStateException("This index was built without link data, so links cannot be followed. "
                    + "Re-index into a fresh directory to record them.");
        }

        int topK = request.topK();
        boolean rerankOn = request.rerank();
        // How many candidates the last stage wants: rerankers see the best `rerankDepth` fused candidates
        // (never fewer than the caller asked for); without reranking, just the page.
        int needed = rerankOn ? Math.max(rerankDepth, topK) : topK;
        // Over-fetch so fusion and reranking have candidates beyond the final page.
        int pool = Math.max(Math.max(topK * 5, 50), rerankOn ? rerankDepth : 0);

        // Stages that run once, before retrieval (which may repeat when grouping by document).
        List<Trace.Stage> before = new ArrayList<>(2);
        List<String> queries = new ArrayList<>(List.of(request.query()));
        String hypothetical = null;
        if (request.rewrite() && rewriter != null) {
            long t = System.nanoTime();
            // A hypothetical answer is only searched semantically, so keyword-only searches do not ask for one.
            QueryRewriter.Rewrite rewrite = rewriter.rewrite(request.query(), mode != SearchMode.LEXICAL);
            for (String q : rewrite.queries()) {
                if (queries.stream().noneMatch(q::equalsIgnoreCase)) {
                    queries.add(q);
                }
            }
            hypothetical = mode == SearchMode.LEXICAL ? null : rewrite.hypotheticalAnswer();
            before.add(stage("rewrite", t, queries.size() - 1 + (hypothetical == null ? 0 : 1)));
        }

        // Query i is searched as "lexical" / "semantic" for the original and "lexical:rI" / "semantic:rI" for
        // rewrite I; the hypothetical answer as "semantic:hyde". Hit.stageRanks then shows which ones found a hit.
        Map<String, float[]> vectors = new LinkedHashMap<>();
        if (mode != SearchMode.LEXICAL) {
            long t = System.nanoTime();
            for (int i = 0; i < queries.size(); i++) {
                vectors.put(listName("semantic", i), embedder.embedQuery(queries.get(i)));
            }
            if (hypothetical != null) {
                vectors.put("semantic:hyde", embedder.embedDocuments(List.of(hypothetical)).get(0));
            }
            before.add(stage("embed", t, vectors.size()));
            int dims = vectors.get("semantic").length;
            if (dims != index.vectorDimensions()) {
                // Most often: query used a different embedder/--embed-dims than indexing did.
                throw new IllegalStateException("Index was built with " + index.vectorDimensions()
                        + "-dimensional vectors but the configured embedder produces " + dims
                        + ". Use the same embedder as when indexing, or re-index into a fresh directory.");
            }
        }

        List<Trace.Stage> stages;
        List<Hit> candidates;
        int previousCandidates = -1;
        while (true) {
            stages = new ArrayList<>(before);
            Map<String, List<Hit>> lists = new LinkedHashMap<>();
            if (mode != SearchMode.SEMANTIC) {
                for (int i = 0; i < queries.size(); i++) {
                    long t = System.nanoTime();
                    List<Hit> hits = index.searchLexical(queries.get(i), pool, request.filters());
                    lists.put(listName("lexical", i), hits);
                    stages.add(stage(listName("lexical", i), t, hits.size()));
                }
            }
            for (Map.Entry<String, float[]> vector : vectors.entrySet()) {
                long t = System.nanoTime();
                List<Hit> hits = index.searchVector(vector.getValue(), pool, request.filters());
                lists.put(vector.getKey(), hits);
                stages.add(stage(vector.getKey(), t, hits.size()));
            }

            long t = System.nanoTime();
            int total = Math.max(1, lists.values().stream().mapToInt(List::size).sum());
            candidates = fuser.fuse(lists, total);
            if (request.followLinks()) {
                // The pages the best candidates link to become one more list, fused with the rest.
                long tl = System.nanoTime();
                // Linked pages obey the request's filters like every retriever does.
                Map<String, String> filters = request.filters();
                List<Hit> linked = new LinkFollower(index::outlinks, index::documentChunks).follow(candidates, LINK_SOURCES,
                        c -> filters.entrySet().stream().allMatch(f -> f.getValue().equals(c.metadata().get(f.getKey()))));
                lists.put(ReciprocalRankFusion.LINKS, linked);
                candidates = fuser.fuse(lists, total + linked.size());
                stages.add(stage("links", tl, linked.size()));
            }
            if (request.groupByDocument()) {
                candidates = bestChunkPerDocument(candidates);
            }
            stages.add(stage("fusion", t, candidates.size()));

            // Document-level search: if crowded chunks left too few distinct documents and a retriever
            // still had more to give, fetch deeper (once, before the reranker runs).
            int fetched = pool;
            // Only the retrievers' lists count: the links list is not cut at the pool size.
            boolean moreAvailable = lists.entrySet().stream()
                    .filter(e -> !e.getKey().equals(ReciprocalRankFusion.LINKS))
                    .anyMatch(e -> e.getValue().size() >= fetched);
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

        if (request.context().mode() != HitContext.Mode.NONE) {
            t = System.nanoTime();
            ranked = new ContextExpander(index::documentChunks).expand(ranked, request.context());
            stages.add(stage("context", t, ranked.size()));
        }

        return new SearchResult(ranked, new Trace(stages));
    }

    private static String listName(String retriever, int queryIndex) {
        return queryIndex == 0 ? retriever : retriever + ":r" + queryIndex;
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
        private boolean rerankerConfigured;
        private QueryRewriter rewriter;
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
            this.rerankerConfigured = reranker != null;
            return this;
        }

        /**
         * Rewrites each query into extra queries before retrieval (default: none). The original query is
         * always searched too, every extra query adds its own lexical and semantic lists to fusion, and
         * the reranker scores against the original query. Costs one rewriter call per search.
         */
        public Builder queryRewriter(QueryRewriter rewriter) {
            this.rewriter = rewriter;
            return this;
        }

        public Needle build() {
            return new Needle(this);
        }
    }
}
