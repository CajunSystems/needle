package dev.needle.spring;

import dev.needle.api.model.Document;
import dev.needle.api.spi.AgentPolicy;
import dev.needle.api.spi.Chunker;
import dev.needle.api.spi.Embedder;
import dev.needle.api.spi.QueryRewriter;
import dev.needle.api.spi.Reranker;
import dev.needle.core.Needle;
import dev.needle.core.agent.DeepSearch;
import dev.needle.core.chunk.FormatAwareChunker;
import dev.needle.core.chunk.MarkdownChunker;
import dev.needle.core.chunk.RecursiveChunker;
import dev.needle.ingest.FileSystemSource;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.stream.Stream;
import org.apache.commons.logging.Log;
import org.apache.commons.logging.LogFactory;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.boot.ApplicationRunner;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.ApplicationContext;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

/**
 * A {@link Needle} bean from {@code needle.*} properties. Any {@link Embedder}, {@link Reranker},
 * {@link Chunker} or {@link QueryRewriter} bean of the application replaces the configured one; an
 * {@link AgentPolicy} bean adds a {@link DeepSearch} bean.
 */
@AutoConfiguration
@EnableConfigurationProperties(NeedleProperties.class)
public class NeedleAutoConfiguration {

    private static final Log log = LogFactory.getLog(NeedleAutoConfiguration.class);
    private static final int BATCH_DOCS = 64;

    @Bean
    // Only for the starter's own Needle: an application that defines its Needle needs none of this built.
    @ConditionalOnMissingBean({ConfiguredComponents.class, Needle.class})
    ConfiguredComponents needleConfiguredComponents(NeedleProperties p, ObjectProvider<Embedder> embedder,
            ObjectProvider<Reranker> reranker, ApplicationContext context) {
        // Built only where the application has no bean of its own, so nothing is loaded for nothing.
        ClassLoader loader = context.getClassLoader();
        OptionalModules.refuseIneffective(p, loader, embedder.getIfAvailable() == null,
                reranker.getIfAvailable() == null);
        return ConfiguredComponents.build(
                () -> embedder.getIfAvailable() == null ? OptionalModules.embedder(p, loader) : null,
                () -> reranker.getIfAvailable() == null ? OptionalModules.reranker(p, loader) : null);
    }

    @Bean
    @ConditionalOnMissingBean
    Needle needle(NeedleProperties p, ConfiguredComponents configured, ObjectProvider<Embedder> embedder,
            ObjectProvider<Reranker> reranker, ObjectProvider<Chunker> chunker,
            ObjectProvider<QueryRewriter> rewriter) throws Exception {
        if (chunker.getIfAvailable() != null && p.getChunker() != NeedleProperties.ChunkerKind.AUTO) {
            throw new IllegalStateException("needle.chunker has no effect: the application defines its own Chunker bean");
        }
        Needle.Builder b = Needle.builder().indexDir(p.getIndexDir()).readOnly(p.isReadOnly())
                .embedder(embedder.getIfAvailable(configured::embedder))
                .chunker(chunker.getIfAvailable(() -> switch (p.getChunker()) {
                    case AUTO -> new FormatAwareChunker();
                    case MARKDOWN -> new MarkdownChunker();
                    case RECURSIVE -> new RecursiveChunker();
                }))
                .queryRewriter(rewriter.getIfAvailable());
        Reranker r = reranker.getIfAvailable(configured::reranker);
        if (r != null) {
            b.reranker(r).rerankDepth(p.getRerankDepth());
        } else if (p.getRerankDepth() != new NeedleProperties().getRerankDepth()) {
            throw new IllegalStateException("needle.rerank-depth has no effect without a reranker "
                    + "(needle.reranker=onnx, or a Reranker bean)");
        }
        if (!p.isReadOnly() && p.getIndexDir().getParent() != null) {
            Files.createDirectories(p.getIndexDir().getParent());
        }
        return b.build();
    }

    /**
     * With the application's own {@code Needle} the starter builds nothing, so settings that only shape what it
     * would build are refused rather than ignored.
     */
    @Bean
    static org.springframework.beans.factory.SmartInitializingSingleton needleUnusedSettings(
            org.springframework.beans.factory.ListableBeanFactory beans, ObjectProvider<NeedleProperties> props) {
        return () -> {
            if (beans.getBeanNamesForType(ConfiguredComponents.class).length == 0) {
                List<String> changed = props.getObject().changedBuildSettings();
                if (!changed.isEmpty()) {
                    throw new IllegalStateException(String.join(", ", changed) + " has no effect: the application "
                            + "defines its own Needle bean, which the starter does not build");
                }
            }
        };
    }

    @Bean
    @ConditionalOnBean(AgentPolicy.class)
    @ConditionalOnMissingBean
    DeepSearch needleDeepSearch(Needle needle, AgentPolicy policy) {
        return new DeepSearch(needle, policy, DeepSearch.Budget.DEFAULT);
    }

    /** Indexes {@code needle.sources} at startup, as {@code needle index} would (documents updated by path). */
    @Bean
    ApplicationRunner needleSources(NeedleProperties p, Needle needle, ApplicationContext context) {
        return args -> {
            if (p.getSources().isEmpty()) {
                return;
            }
            if (p.isReadOnly()) {
                throw new IllegalStateException("needle.sources needs a writable index; remove needle.read-only "
                        + "or index the sources elsewhere");
            }
            // A source inside another would index its files twice, under two ids; refused before anything is indexed.
            List<Path> resolved = new ArrayList<>();
            for (Path source : p.getSources()) {
                if (!Files.exists(source)) {
                    throw new IllegalStateException("needle.sources: no such path: " + source.toAbsolutePath());
                }
                Path real = source.toRealPath();
                for (Path other : resolved) {
                    if (real.startsWith(other) || other.startsWith(real)) {
                        throw new IllegalStateException("needle.sources: " + other + " and " + real
                                + (real.equals(other) ? " are the same directory" : " overlap (one is inside the other)")
                                + ", so their files would be indexed twice; list each directory once");
                    }
                }
                resolved.add(real);
            }
            // Ids are paths relative to each source, so two sources can name different files alike
            // (README.md); indexing both would silently keep only the last.
            java.util.Map<String, Path> owner = new java.util.HashMap<>();
            for (Path source : p.getSources()) {
                int count = 0;
                try (Stream<Document> docs = new FileSystemSource(source, FileSystemSource.DEFAULT_EXTENSIONS,
                        OptionalModules.parsers(context.getClassLoader()), (file, reason) -> log.warn("needle: skipped (" + reason + "): " + file))
                        .documents()) {
                    Iterator<Document> it = docs.iterator();
                    List<Document> batch = new ArrayList<>(BATCH_DOCS);
                    while (it.hasNext()) {
                        Document doc = it.next();
                        Path first = owner.putIfAbsent(doc.id(), source);
                        if (first != null && !first.equals(source)) {
                            throw new IllegalStateException("needle.sources: " + first + " and " + source
                                    + " both contain " + doc.id() + ", and documents are identified by their path "
                                    + "within a source; list their common parent directory as one source instead");
                        }
                        batch.add(doc);
                        count++;
                        if (batch.size() == BATCH_DOCS) {
                            needle.indexAll(batch);
                            batch.clear();
                        }
                    }
                    if (!batch.isEmpty()) {
                        needle.indexAll(batch);
                    }
                }
                log.info("needle: indexed " + count + " documents from " + source);
            }
        };
    }

    @Configuration(proxyBeanMethods = false)
    @ConditionalOnClass(name = "org.springframework.boot.health.contributor.HealthIndicator")
    static class Health {

        @Bean
        @ConditionalOnMissingBean(name = "needleHealthIndicator")
        NeedleHealthIndicator needleHealthIndicator(Needle needle) {
            return new NeedleHealthIndicator(needle);
        }
    }
}
