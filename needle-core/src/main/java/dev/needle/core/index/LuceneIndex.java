package dev.needle.core.index;

import dev.needle.api.model.Chunk;
import dev.needle.api.model.Hit;
import dev.needle.core.links.MarkdownLinks;
import java.io.Closeable;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.analysis.TokenStream;
import org.apache.lucene.analysis.standard.StandardAnalyzer;
import org.apache.lucene.analysis.tokenattributes.CharTermAttribute;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field;
import org.apache.lucene.document.KnnFloatVectorField;
import org.apache.lucene.document.StoredField;
import org.apache.lucene.document.StringField;
import org.apache.lucene.document.TextField;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexReader;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.MultiTerms;
import org.apache.lucene.index.Term;
import org.apache.lucene.index.Terms;
import org.apache.lucene.index.TermsEnum;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.search.BooleanClause;
import org.apache.lucene.search.BooleanQuery;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.KnnFloatVectorQuery;
import org.apache.lucene.search.Query;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.search.SearcherFactory;
import org.apache.lucene.search.SearcherManager;
import org.apache.lucene.search.TermQuery;
import org.apache.lucene.search.TopDocs;
import org.apache.lucene.store.ByteBuffersDirectory;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FSDirectory;
import org.apache.lucene.util.BytesRef;
import org.apache.lucene.util.IOUtils;

/**
 * One Lucene index holding BM25 postings and an HNSW vector field side by side, so both
 * retrievers see the same chunks, the same deletes and the same metadata filters.
 */
public final class LuceneIndex implements Closeable {

    /** Lucene's HNSW format rejects larger vectors. */
    public static final int MAX_VECTOR_DIMENSIONS = 1024;

    private static final String F_ID = "id";
    private static final String F_DOC_ID = "docId";
    private static final String F_ORDINAL = "ordinal";
    private static final String F_TEXT = "text";
    private static final String F_VECTOR = "vector";
    private static final String META_PREFIX = "m.";
    private static final String COMMIT_DIMS = "needle.vectorDims";
    private static final String COMMIT_EMBEDDER = "needle.embedder";
    /** Present when every chunk was indexed with its links (indexes from before link data have none). */
    private static final String COMMIT_LINKS = "needle.links";
    private static final String F_LINK = "link";          // stored: "path#anchor" per outgoing link
    private static final String F_LINK_TO = "linkTo";     // indexed: target path, for incoming links
    private static final int MAX_QUERY_TERMS = 64;

    private final Directory directory;
    private final Analyzer analyzer;
    private final IndexWriter writer; // null when opened read-only
    private final SearcherManager searchers;
    private final int vectorDims;
    private final String embedderFingerprint;
    private final boolean linkData;

    /**
     * Opens (or creates) a writable index.
     *
     * @param path       index directory, or {@code null} for an in-memory index
     * @param vectorDims embedding dimensionality, or 0 for a lexical-only index
     */
    public LuceneIndex(Path path, int vectorDims) {
        this(path, vectorDims, null, new StandardAnalyzer());
    }

    /**
     * @param embedderFingerprint {@link dev.needle.api.spi.Embedder#fingerprint()} of the embedder writing
     *                            vectors, or null if unknown; recorded in a new index and checked against an
     *                            existing one
     */
    public LuceneIndex(Path path, int vectorDims, String embedderFingerprint) {
        this(path, vectorDims, embedderFingerprint, new StandardAnalyzer());
    }

    public LuceneIndex(Path path, int vectorDims, Analyzer analyzer) {
        this(path, vectorDims, null, analyzer);
    }

    private LuceneIndex(Path path, int vectorDims, String embedderFingerprint, Analyzer analyzer) {
        if (vectorDims < 0 || vectorDims > MAX_VECTOR_DIMENSIONS) {
            throw new IllegalArgumentException("vector dimensions must be in [0, " + MAX_VECTOR_DIMENSIONS
                    + "] (Lucene HNSW limit); use a smaller embedding size, got " + vectorDims);
        }
        this.vectorDims = vectorDims;
        this.analyzer = analyzer;
        String recorded = null;
        boolean links = false;
        Directory dir = null;
        IndexWriter w = null;
        SearcherManager sm = null;
        try {
            dir = path == null ? new ByteBuffersDirectory() : FSDirectory.open(path);
            w = new IndexWriter(dir, new IndexWriterConfig(analyzer));
            recorded = checkEmbedder(w, embedderFingerprint);
            sm = new SearcherManager(w, null);
            links = liveCommit(w).containsKey(COMMIT_LINKS);
        } catch (IOException e) {
            // Release write.lock so the caller can retry (e.g. after fixing a dimension mismatch).
            IOUtils.closeWhileHandlingException(sm, w, dir);
            throw new UncheckedIOException(e);
        } catch (RuntimeException e) {
            IOUtils.closeWhileHandlingException(sm, w, dir);
            throw e;
        }
        this.directory = dir;
        this.writer = w;
        this.searchers = sm;
        this.embedderFingerprint = recorded;
        this.linkData = links;
    }

    private static Map<String, String> liveCommit(IndexWriter w) {
        Map<String, String> data = new HashMap<>();
        for (Map.Entry<String, String> e : w.getLiveCommitData()) {
            data.put(e.getKey(), e.getValue());
        }
        return data;
    }

    private LuceneIndex(Directory directory, SearcherManager searchers, int vectorDims, String embedderFingerprint,
            boolean linkData, Analyzer analyzer) {
        this.directory = directory;
        this.writer = null;
        this.searchers = searchers;
        this.vectorDims = vectorDims;
        this.embedderFingerprint = embedderFingerprint;
        this.linkData = linkData;
        this.analyzer = analyzer;
    }

    /**
     * Opens an existing index for searching only. Takes no write lock, writes nothing, and reads the
     * vector dimensionality from the index, so any number of readers can run alongside one writer.
     */
    public static LuceneIndex openReadOnly(Path path) {
        return openReadOnly(path, null);
    }

    /**
     * Opens an existing index for searching only, and rejects an embedder that does not match the one the
     * vectors were built with (see {@link #checkFingerprint}).
     *
     * @param embedderFingerprint the fingerprint of the embedder that will embed queries, or null if none
     */
    public static LuceneIndex openReadOnly(Path path, String embedderFingerprint) {
        LuceneIndex index = openReadOnlyUnchecked(path);
        if (index.hasVectors()) {
            try {
                checkFingerprint(index.embedderFingerprint(), embedderFingerprint);
            } catch (IllegalStateException e) {
                index.close();
                throw e;
            }
        }
        return index;
    }

    /**
     * The embedder fingerprint recorded in the index at {@code path}, or null if there is no index, it has
     * none, or it is lexical-only. Takes no lock, so it can run before a writer opens the index.
     */
    public static String recordedFingerprint(Path path) {
        if (path == null) {
            return null;
        }
        try (Directory dir = FSDirectory.open(path)) {
            if (!DirectoryReader.indexExists(dir)) {
                return null;
            }
            try (DirectoryReader reader = DirectoryReader.open(dir)) {
                return reader.getIndexCommit().getUserData().get(COMMIT_EMBEDDER);
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static LuceneIndex openReadOnlyUnchecked(Path path) {
        Directory dir = null;
        DirectoryReader reader = null;
        try {
            dir = FSDirectory.open(path);
            if (!DirectoryReader.indexExists(dir)) {
                IOUtils.closeWhileHandlingException(dir);
                throw new IllegalStateException("No index found at " + path);
            }
            reader = DirectoryReader.open(dir);
            Map<String, String> commit = reader.getIndexCommit().getUserData();
            String dims = commit.get(COMMIT_DIMS);
            // Every reader a refresh opens is checked before it is published, so no search, on any thread, can
            // see an index rebuilt with other settings in this directory.
            List<String> opened = settings(commit);
            SearcherManager sm = new SearcherManager(reader, new SearcherFactory() {
                @Override
                public IndexSearcher newSearcher(IndexReader r, IndexReader previous) throws IOException {
                    if (!settings(((DirectoryReader) r).getIndexCommit().getUserData()).equals(opened)) {
                        throw replaced(null);
                    }
                    return super.newSearcher(r, previous);
                }
            });
            return new LuceneIndex(dir, sm, dims == null ? 0 : Integer.parseInt(dims), commit.get(COMMIT_EMBEDDER),
                    commit.containsKey(COMMIT_LINKS), new StandardAnalyzer());
        } catch (IOException e) {
            IOUtils.closeWhileHandlingException(reader, dir);
            throw new UncheckedIOException(e);
        }
    }

    /**
     * Records the vector size and embedder in a new index, and rejects an existing index built with a different
     * size or embedder.
     *
     * @return the embedder fingerprint the index holds (null if unknown)
     */
    private String checkEmbedder(IndexWriter w, String fingerprint) {
        Map<String, String> commitData = new HashMap<>();
        for (Map.Entry<String, String> e : w.getLiveCommitData()) {
            commitData.put(e.getKey(), e.getValue());
        }
        String existing = commitData.get(COMMIT_DIMS);
        if (existing == null) {
            commitData.put(COMMIT_DIMS, Integer.toString(vectorDims));
            commitData.put(COMMIT_LINKS, "1");                  // a new index records links from the start
            if (vectorDims > 0 && fingerprint != null) {
                commitData.put(COMMIT_EMBEDDER, fingerprint);
            }
            w.setLiveCommitData(commitData.entrySet());
            return vectorDims > 0 ? fingerprint : null;
        }
        if (Integer.parseInt(existing) != vectorDims) {
            throw new IllegalStateException("Index was built with " + existing + "-dimensional vectors but the "
                    + "configured embedder produces " + vectorDims + ". Re-index into a fresh directory.");
        }
        String recorded = commitData.get(COMMIT_EMBEDDER);
        checkFingerprint(recorded, fingerprint);
        // Matching: write nothing, so merely opening an index never creates a new commit. An index from before
        // fingerprints were recorded stays unchecked: recording one now could bless the wrong embedder.
        return recorded;
    }

    /** Rejects an embedder whose vectors are not comparable with the index's; unknown on either side passes. */
    public static void checkFingerprint(String indexed, String configured) {
        if (indexed != null && configured != null && !indexed.equals(configured)) {
            throw new IllegalStateException("Index was built with embedder " + indexed + " but the configured "
                    + "embedder is " + configured + "; their vectors are not comparable. Use the same embedder "
                    + "(model, size and prefixes) as when indexing, or re-index into a fresh directory.");
        }
    }

    private IndexWriter requireWriter() {
        if (writer == null) {
            throw new IllegalStateException("index was opened read-only");
        }
        return writer;
    }

    /** Vector size this index was built with; 0 for a lexical-only index. */
    public int vectorDimensions() {
        return vectorDims;
    }

    /** Fingerprint of the embedder that built the vectors; null if unknown or lexical-only. */
    public String embedderFingerprint() {
        return embedderFingerprint;
    }

    /**
     * Makes commits written since this index was opened visible, for a read-only index that stays open (a
     * server); a writable index sees its own commits already, so this is a no-op there. Cheap when nothing
     * changed. If the directory was emptied and rebuilt and the refresh sees the new index, it throws when that
     * index was built differently (another vector size, embedder or link setting), as its vectors would not
     * match this index's queries. The check runs before a new searcher is published, so no search on any
     * thread sees such an index; searches keep the snapshot that was open, as they do after a rebuild Lucene
     * does not notice.
     */
    public void refresh() {
        if (writer != null) {
            return;
        }
        try {
            searchers.maybeRefresh();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        } catch (org.apache.lucene.store.AlreadyClosedException e) {
            throw new IllegalStateException("This index is closed.", e);   // not a replaced index
        } catch (IllegalStateException e) {
            // Ours from the searcher factory, or Lucene's own when the new index reuses the old segment names;
            // either way the previous searcher stays in place.
            throw replaced(e);
        }
    }

    /** What a read-only index must keep across refreshes: vector size, embedder fingerprint, link data. */
    private static List<String> settings(Map<String, String> commit) {
        return java.util.Arrays.asList(commit.getOrDefault(COMMIT_DIMS, "0"), commit.get(COMMIT_EMBEDDER),
                Boolean.toString(commit.containsKey(COMMIT_LINKS)));
    }

    private static IllegalStateException replaced(Throwable cause) {
        return new IllegalStateException("The index at this directory was replaced by one built differently "
                + "since it was opened. Reopen it.", cause);
    }

    /**
     * Whether chunks carry their outgoing links. False for an index built before link data existed, even
     * if documents were added since: its older chunks have none, so following links would be incomplete.
     */
    public boolean hasLinkData() {
        return linkData;
    }

    /** Outgoing links of each chunk, by chunk id, in the order they appear in its text. */
    public Map<String, List<MarkdownLinks.Link>> outlinks(java.util.Collection<String> chunkIds) {
        return withSearcher(searcher -> {
            try {
                Map<String, List<MarkdownLinks.Link>> out = new LinkedHashMap<>();
                for (String id : chunkIds) {
                    TopDocs top = searcher.search(new TermQuery(new Term(F_ID, id)), 1);
                    List<MarkdownLinks.Link> links = new ArrayList<>();
                    if (top.scoreDocs.length > 0) {
                        for (String v : searcher.storedFields().document(top.scoreDocs[0].doc).getValues(F_LINK)) {
                            links.add(MarkdownLinks.Link.decode(v));
                        }
                    }
                    out.put(id, links);
                }
                return out;
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        });
    }

    public boolean hasVectors() {
        return vectorDims > 0;
    }

    /** Replaces every chunk of {@code docId}. {@code vectors} may be null for a lexical-only index. */
    public void replaceDocument(String docId, List<Chunk> chunks, List<float[]> vectors) {
        if (vectors != null && vectors.size() != chunks.size()) {
            throw new IllegalArgumentException("one vector per chunk required");
        }
        if (vectors == null && hasVectors() && !chunks.isEmpty()) {
            throw new IllegalArgumentException("index has vectors; chunks must be embedded");
        }
        IndexWriter w = requireWriter();
        try {
            if (chunks.isEmpty()) {
                w.deleteDocuments(new Term(F_DOC_ID, docId));
                return;
            }
            List<Document> docs = new ArrayList<>(chunks.size());
            for (int i = 0; i < chunks.size(); i++) {
                docs.add(toLucene(chunks.get(i), vectors == null ? null : vectors.get(i)));
            }
            // Atomic delete-then-add: a refresh never sees the document with zero chunks.
            w.updateDocuments(new Term(F_DOC_ID, docId), docs);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    public void deleteDocument(String docId) {
        try {
            requireWriter().deleteDocuments(new Term(F_DOC_ID, docId));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** Durably commits and makes all writes visible to searches. */
    public void commit() {
        try {
            requireWriter().commit();
            searchers.maybeRefreshBlocking();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** Ids of all indexed documents (not chunks). */
    public Set<String> documentIds() {
        return withSearcher(searcher -> {
            try {
                Set<String> ids = new LinkedHashSet<>();
                Terms terms = MultiTerms.getTerms(searcher.getIndexReader(), F_DOC_ID);
                if (terms != null) {
                    TermsEnum te = terms.iterator();
                    for (BytesRef ref = te.next(); ref != null; ref = te.next()) {
                        ids.add(ref.utf8ToString());
                    }
                }
                return ids;
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        });
    }

    /** Every chunk of one document, in order. */
    public List<Chunk> documentChunks(String docId) {
        return withSearcher(searcher -> {
            try {
                TopDocs top = searcher.search(new TermQuery(new Term(F_DOC_ID, docId)), Integer.MAX_VALUE);
                List<Chunk> chunks = new ArrayList<>(top.scoreDocs.length);
                for (ScoreDoc sd : top.scoreDocs) {
                    chunks.add(fromLucene(searcher.storedFields().document(sd.doc)));
                }
                chunks.sort(java.util.Comparator.comparingInt(Chunk::ordinal));
                return chunks;
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        });
    }

    public int chunkCount() {
        return withSearcher(s -> s.getIndexReader().numDocs());
    }

    /** BM25 over the chunk text. The query is analysed, never parsed, so user input cannot break it. */
    public List<Hit> searchLexical(String text, int k, Map<String, String> filters) {
        Set<String> terms = analyze(text);
        if (terms.isEmpty()) {
            return List.of();
        }
        BooleanQuery.Builder match = new BooleanQuery.Builder();
        for (String term : terms) {
            match.add(new TermQuery(new Term(F_TEXT, term)), BooleanClause.Occur.SHOULD);
        }
        Query filter = filterQuery(filters);
        Query query = match.build();
        if (filter != null) {
            query = new BooleanQuery.Builder()
                    .add(query, BooleanClause.Occur.MUST)
                    .add(filter, BooleanClause.Occur.FILTER)
                    .build();
        }
        return run(query, k);
    }

    /** Approximate nearest neighbours by cosine similarity. */
    public List<Hit> searchVector(float[] vector, int k, Map<String, String> filters) {
        if (!hasVectors()) {
            throw new IllegalStateException("index has no vector field");
        }
        if (vector.length != vectorDims) {
            throw new IllegalArgumentException("expected " + vectorDims + " dimensions, got " + vector.length);
        }
        return run(new KnnFloatVectorQuery(F_VECTOR, vector, k, filterQuery(filters)), k);
    }

    private List<Hit> run(Query query, int k) {
        return withSearcher(searcher -> {
            try {
                TopDocs top = searcher.search(query, k);
                List<Hit> hits = new ArrayList<>(top.scoreDocs.length);
                for (ScoreDoc sd : top.scoreDocs) {
                    hits.add(new Hit(fromLucene(searcher.storedFields().document(sd.doc)), sd.score, Map.of()));
                }
                return hits;
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        });
    }

    private <T> T withSearcher(java.util.function.Function<IndexSearcher, T> fn) {
        IndexSearcher searcher;
        try {
            searcher = searchers.acquire();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        try {
            return fn.apply(searcher);
        } finally {
            try {
                searchers.release(searcher);
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        }
    }

    private static Query filterQuery(Map<String, String> filters) {
        if (filters.isEmpty()) {
            return null;
        }
        BooleanQuery.Builder b = new BooleanQuery.Builder();
        filters.forEach((key, value) ->
                b.add(new TermQuery(new Term(META_PREFIX + key, value)), BooleanClause.Occur.FILTER));
        return b.build();
    }

    private Set<String> analyze(String text) {
        Set<String> terms = new LinkedHashSet<>();
        try (TokenStream ts = analyzer.tokenStream(F_TEXT, text)) {
            CharTermAttribute attr = ts.addAttribute(CharTermAttribute.class);
            ts.reset();
            while (ts.incrementToken() && terms.size() < MAX_QUERY_TERMS) {
                terms.add(attr.toString());
            }
            ts.end();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return terms;
    }

    private Document toLucene(Chunk chunk, float[] vector) {
        Document d = new Document();
        d.add(new StringField(F_ID, chunk.id(), Field.Store.YES));
        d.add(new StringField(F_DOC_ID, chunk.docId(), Field.Store.YES));
        d.add(new StoredField(F_ORDINAL, chunk.ordinal()));
        d.add(new TextField(F_TEXT, chunk.text(), Field.Store.YES));
        chunk.metadata().forEach((k, v) -> d.add(new StringField(META_PREFIX + k, v, Field.Store.YES)));
        for (MarkdownLinks.Link link : MarkdownLinks.extract(chunk.text(), chunk.docId())) {
            d.add(new StoredField(F_LINK, link.encode()));
            d.add(new StringField(F_LINK_TO, link.path(), Field.Store.NO));
        }
        if (vector != null) {
            d.add(new KnnFloatVectorField(F_VECTOR, vector, VectorSimilarityFunction.COSINE));
        }
        return d;
    }

    private static Chunk fromLucene(Document d) {
        Map<String, String> metadata = new HashMap<>();
        d.getFields().stream()
                .filter(f -> f.name().startsWith(META_PREFIX))
                .forEach(f -> metadata.put(f.name().substring(META_PREFIX.length()), f.stringValue()));
        return new Chunk(
                d.get(F_ID),
                d.get(F_DOC_ID),
                d.getField(F_ORDINAL).numericValue().intValue(),
                d.get(F_TEXT),
                metadata);
    }

    @Override
    public void close() {
        try {
            searchers.close();
            if (writer != null) {
                writer.close();
            }
            directory.close();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
