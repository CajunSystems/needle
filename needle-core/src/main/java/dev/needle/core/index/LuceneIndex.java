package dev.needle.core.index;

import dev.needle.api.model.Chunk;
import dev.needle.api.model.Hit;
import java.io.Closeable;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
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
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.Term;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.search.BooleanClause;
import org.apache.lucene.search.BooleanQuery;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.KnnFloatVectorQuery;
import org.apache.lucene.search.Query;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.search.SearcherManager;
import org.apache.lucene.search.TermQuery;
import org.apache.lucene.search.TopDocs;
import org.apache.lucene.store.ByteBuffersDirectory;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FSDirectory;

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
    private static final int MAX_QUERY_TERMS = 64;

    private final Directory directory;
    private final Analyzer analyzer;
    private final IndexWriter writer;
    private final SearcherManager searchers;
    private final int vectorDims;

    /**
     * @param path       index directory, or {@code null} for an in-memory index
     * @param vectorDims embedding dimensionality, or 0 for a lexical-only index
     */
    public LuceneIndex(Path path, int vectorDims) {
        this(path, vectorDims, new StandardAnalyzer());
    }

    public LuceneIndex(Path path, int vectorDims, Analyzer analyzer) {
        if (vectorDims < 0 || vectorDims > MAX_VECTOR_DIMENSIONS) {
            throw new IllegalArgumentException("vector dimensions must be in [0, " + MAX_VECTOR_DIMENSIONS
                    + "] (Lucene HNSW limit); use a smaller embedding size, got " + vectorDims);
        }
        this.vectorDims = vectorDims;
        this.analyzer = analyzer;
        try {
            this.directory = path == null ? new ByteBuffersDirectory() : FSDirectory.open(path);
            this.writer = new IndexWriter(directory, new IndexWriterConfig(analyzer));
            checkDimensions();
            this.searchers = new SearcherManager(writer, null);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private void checkDimensions() {
        Map<String, String> commitData = new HashMap<>();
        for (Map.Entry<String, String> e : writer.getLiveCommitData()) {
            commitData.put(e.getKey(), e.getValue());
        }
        String existing = commitData.get(COMMIT_DIMS);
        if (existing != null && Integer.parseInt(existing) != vectorDims) {
            throw new IllegalStateException("Index was built with " + existing + "-dimensional vectors but the "
                    + "configured embedder produces " + vectorDims + ". Re-index into a fresh directory.");
        }
        commitData.put(COMMIT_DIMS, Integer.toString(vectorDims));
        writer.setLiveCommitData(commitData.entrySet());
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
        try {
            writer.deleteDocuments(new Term(F_DOC_ID, docId));
            List<Document> docs = new ArrayList<>(chunks.size());
            for (int i = 0; i < chunks.size(); i++) {
                docs.add(toLucene(chunks.get(i), vectors == null ? null : vectors.get(i)));
            }
            writer.addDocuments(docs);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    public void deleteDocument(String docId) {
        try {
            writer.deleteDocuments(new Term(F_DOC_ID, docId));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** Durably commits and makes all writes visible to searches. */
    public void commit() {
        try {
            writer.commit();
            searchers.maybeRefreshBlocking();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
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
            writer.close();
            directory.close();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
