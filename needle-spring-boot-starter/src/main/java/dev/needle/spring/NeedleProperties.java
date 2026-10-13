package dev.needle.spring;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.springframework.boot.context.properties.ConfigurationProperties;

/** {@code needle.*} configuration. Beans of the SPI types in the context take precedence over these. */
@ConfigurationProperties(prefix = "needle")
public class NeedleProperties {

    public enum EmbedderKind {
        /** ONNX in-process when {@code needle-onnx} is on the classpath, otherwise none (keyword search). */
        AUTO,
        /** Keyword (BM25) search only. */
        NONE,
        /** The in-process ONNX embedder from {@code needle-onnx}; downloads its model once. */
        ONNX,
        /** An OpenAI-compatible embeddings endpoint, from {@code needle-embed}. */
        OPENAI,
        /** Offline hashed bag-of-words vectors from {@code needle-embed}; lexical, for tests. */
        HASHING
    }

    public enum ChunkerKind { AUTO, MARKDOWN, RECURSIVE }

    public enum RerankerKind { NONE, ONNX }

    /** Index directory. */
    private Path indexDir = Path.of(".needle");

    /** Open the index read-only (no lock, nothing written), e.g. next to a separate indexer. */
    private boolean readOnly;

    /** How text becomes vectors: auto (ONNX when needle-onnx is present, else keyword search), none, onnx, openai, hashing. */
    private EmbedderKind embedder = EmbedderKind.AUTO;

    /** How documents are split: auto (Markdown and HTML at headings, the rest by size), markdown, recursive. */
    private ChunkerKind chunker = ChunkerKind.AUTO;

    /** Reranker: none, or onnx (a cross-encoder in-process, from needle-onnx). */
    private RerankerKind reranker = RerankerKind.NONE;

    /** Candidates the reranker sees. */
    private int rerankDepth = 50;

    /** Directories indexed when the application starts (writable indexes only). */
    private List<Path> sources = new ArrayList<>();

    private final Onnx onnx = new Onnx();

    private final OpenAi openai = new OpenAi();

    public static class Onnx {
        /** Embedding model id (default: the module's default model). */
        private String model;

        /** Cross-encoder model id for {@code needle.reranker=onnx} (default: the module's default model). */
        private String rerankerModel;

        public String getModel() {
            return model;
        }

        public void setModel(String model) {
            this.model = model;
        }

        public String getRerankerModel() {
            return rerankerModel;
        }

        public void setRerankerModel(String rerankerModel) {
            this.rerankerModel = rerankerModel;
        }
    }

    public static class OpenAi {
        /** Base URL of an OpenAI-compatible embeddings API. */
        private String url = "https://api.openai.com/v1";
        /** Embedding model name. */
        private String model = "text-embedding-3-small";
        /** API key; leave unset to read OPENAI_API_KEY. */
        private String apiKey;
        /** Vector size; text-embedding-3 models default to 1024, the most the index takes. */
        private Integer dimensions;

        public String getUrl() {
            return url;
        }

        public void setUrl(String url) {
            this.url = url;
        }

        public String getModel() {
            return model;
        }

        public void setModel(String model) {
            this.model = model;
        }

        public String getApiKey() {
            return apiKey;
        }

        public void setApiKey(String apiKey) {
            this.apiKey = apiKey;
        }

        public Integer getDimensions() {
            return dimensions;
        }

        public void setDimensions(Integer dimensions) {
            this.dimensions = dimensions;
        }
    }

    /**
     * The settings that only matter when the starter builds the {@code Needle} itself, among those changed from
     * their defaults; {@code sources} is not one of them, as it works with any {@code Needle} bean.
     */
    java.util.List<String> changedBuildSettings() {
        NeedleProperties d = new NeedleProperties();
        java.util.List<String> changed = new java.util.ArrayList<>();
        if (!indexDir.equals(d.indexDir)) changed.add("needle.index-dir");
        if (readOnly != d.readOnly) changed.add("needle.read-only");
        if (embedder != d.embedder) changed.add("needle.embedder");
        if (chunker != d.chunker) changed.add("needle.chunker");
        if (reranker != d.reranker) changed.add("needle.reranker");
        if (rerankDepth != d.rerankDepth) changed.add("needle.rerank-depth");
        if (onnx.model != null || onnx.rerankerModel != null) changed.add("needle.onnx.*");
        if (openai.apiKey != null || openai.dimensions != null || !openai.url.equals(d.openai.url)
                || !openai.model.equals(d.openai.model)) changed.add("needle.openai.*");
        return changed;
    }

    public Path getIndexDir() {
        return indexDir;
    }

    public void setIndexDir(Path indexDir) {
        this.indexDir = indexDir;
    }

    public boolean isReadOnly() {
        return readOnly;
    }

    public void setReadOnly(boolean readOnly) {
        this.readOnly = readOnly;
    }

    public EmbedderKind getEmbedder() {
        return embedder;
    }

    public void setEmbedder(EmbedderKind embedder) {
        this.embedder = embedder;
    }

    public ChunkerKind getChunker() {
        return chunker;
    }

    public void setChunker(ChunkerKind chunker) {
        this.chunker = chunker;
    }

    public RerankerKind getReranker() {
        return reranker;
    }

    public void setReranker(RerankerKind reranker) {
        this.reranker = reranker;
    }

    public int getRerankDepth() {
        return rerankDepth;
    }

    public void setRerankDepth(int rerankDepth) {
        this.rerankDepth = rerankDepth;
    }

    public List<Path> getSources() {
        return sources;
    }

    public void setSources(List<Path> sources) {
        this.sources = sources;
    }

    public Onnx getOnnx() {
        return onnx;
    }

    public OpenAi getOpenai() {
        return openai;
    }
}
