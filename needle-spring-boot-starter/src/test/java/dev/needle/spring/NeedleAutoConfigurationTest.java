package dev.needle.spring;

import static org.assertj.core.api.Assertions.assertThat;

import dev.needle.api.model.Document;
import dev.needle.api.model.SearchMode;
import dev.needle.api.model.SearchRequest;
import dev.needle.api.spi.AgentPolicy;
import dev.needle.api.spi.Embedder;
import dev.needle.core.Needle;
import dev.needle.core.agent.DeepSearch;
import dev.needle.embed.HashingEmbedder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.boot.ApplicationRunner;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.health.contributor.Health;
import org.springframework.boot.health.contributor.Status;
import org.springframework.boot.test.context.FilteredClassLoader;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;

class NeedleAutoConfigurationTest {

    @TempDir
    Path dir;

    private ApplicationContextRunner runner() {
        return new ApplicationContextRunner()
                .withConfiguration(AutoConfigurations.of(NeedleAutoConfiguration.class))
                .withPropertyValues("needle.index-dir=" + dir.resolve("index"));
    }

    @Test
    void aNeedleBeanIndexesAndSearches() {
        runner().withPropertyValues("needle.embedder=none").run(context -> {
            Needle needle = context.getBean(Needle.class);
            needle.index(new Document("a.md", "# Cache\n\nClean it with cache clean."));
            assertThat(needle.search(SearchRequest.of("cache clean").withMode(SearchMode.LEXICAL)).hits())
                    .extracting(h -> h.chunk().docId()).containsExactly("a.md");
            assertThat(context).doesNotHaveBean(DeepSearch.class);
        });
    }

    @Test
    void autoUsesKeywordSearchWithoutNeedleOnnxAndOnnxSaysWhatToAdd() {
        runner().withClassLoader(new FilteredClassLoader("dev.needle.onnx")).run(context -> {
            assertThat(context).hasNotFailed();
            assertThat(context.getBean(Needle.class).semanticSearchAvailable()).isFalse();
        });
        runner().withClassLoader(new FilteredClassLoader("dev.needle.onnx"))
                .withPropertyValues("needle.embedder=onnx").run(context -> {
                    assertThat(context).hasFailed();
                    assertThat(context.getStartupFailure()).rootCause()
                            .hasMessageContaining("needle.embedder=onnx needs dev.needle:needle-onnx");
                });
    }

    @Test
    void anEmbedderBeanOfTheApplicationIsUsedInsteadOfTheProperties() {
        runner()   // embedder=auto with needle-onnx present: would load a model, if anything were built
                .withBean(Embedder.class, HashingEmbedder::new).run(context -> {
                    assertThat(context.getBean(ConfiguredComponents.class).embedder()).isNull();
                    assertThat(context.getBean(Needle.class).semanticSearchAvailable()).isTrue();
                });
    }

    @Test
    void sourcesAreIndexedAtStartupAndReadOnlyRefusesThem() throws Exception {
        Path docs = Files.createDirectories(dir.resolve("docs"));
        Files.writeString(docs.resolve("install.md"), "# Install\n\nRun the installer script.");
        runner().withPropertyValues("needle.embedder=none", "needle.sources=" + docs).run(context -> {
            context.getBean("needleSources", ApplicationRunner.class).run(null);
            assertThat(context.getBean(Needle.class).documentIds()).containsExactly("install.md");
        });
        runner().withPropertyValues("needle.embedder=none", "needle.sources=" + dir.resolve("missing")).run(context -> {
            org.assertj.core.api.Assertions.assertThatThrownBy(
                    () -> context.getBean("needleSources", ApplicationRunner.class).run(null))
                    .hasMessageContaining("no such path");
        });
        runner().withPropertyValues("needle.embedder=none", "needle.read-only=true", "needle.sources=" + docs)
                .run(context -> org.assertj.core.api.Assertions.assertThatThrownBy(
                        () -> context.getBean("needleSources", ApplicationRunner.class).run(null))
                        .hasMessageContaining("needle.sources needs a writable index"));
    }

    @Test
    void twoSourcesWithTheSameRelativePathAreRefusedRatherThanOneOverwritingTheOther() throws Exception {
        Path docs = Files.createDirectories(dir.resolve("docs"));
        Path guides = Files.createDirectories(dir.resolve("guides"));
        Files.writeString(docs.resolve("README.md"), "docs readme");
        Files.writeString(guides.resolve("README.md"), "guides readme");
        runner().withPropertyValues("needle.embedder=none", "needle.sources=" + docs + "," + guides).run(context ->
                org.assertj.core.api.Assertions.assertThatThrownBy(
                        () -> context.getBean("needleSources", ApplicationRunner.class).run(null))
                        .hasMessageContaining("both contain README.md")
                        .hasMessageContaining("common parent directory"));
    }

    /** An embedder that records being closed, standing in for one that holds a native session. */
    static final class ClosableEmbedder implements Embedder, AutoCloseable {
        private final HashingEmbedder vectors = new HashingEmbedder();
        boolean closed;

        @Override
        public int dimensions() {
            return vectors.dimensions();
        }

        @Override
        public float[] embedQuery(String text) {
            return vectors.embedQuery(text);
        }

        @Override
        public List<float[]> embedDocuments(List<String> texts) {
            return vectors.embedDocuments(texts);
        }

        @Override
        public void close() {
            closed = true;
        }
    }

    @Test
    void nestedOrRepeatedSourcesAreRefusedBeforeAnythingIsIndexed() throws Exception {
        Path docs = Files.createDirectories(dir.resolve("docs"));
        Path api = Files.createDirectories(docs.resolve("api"));
        Files.writeString(api.resolve("auth.md"), "tokens");
        for (String sources : List.of(docs + "," + api, api + "," + docs, docs + "," + docs)) {
            runner().withPropertyValues("needle.embedder=none", "needle.sources=" + sources).run(context -> {
                org.assertj.core.api.Assertions.assertThatThrownBy(
                        () -> context.getBean("needleSources", ApplicationRunner.class).run(null))
                        .hasMessageContaining("would be indexed twice");
                assertThat(context.getBean(Needle.class).documentIds()).isEmpty();
            });
        }
    }

    @Test
    void anEmbedderBuiltBeforeTheRerankerFailsIsClosed() {
        ClosableEmbedder embedder = new ClosableEmbedder();
        org.assertj.core.api.Assertions.assertThatThrownBy(() -> ConfiguredComponents.build(() -> embedder, () -> {
            throw new IllegalStateException("no such reranker model");
        })).hasMessage("no such reranker model");
        assertThat(embedder.closed).isTrue();

        ClosableEmbedder kept = new ClosableEmbedder();
        assertThat(ConfiguredComponents.build(() -> kept, () -> null).embedder()).isSameAs(kept);
        assertThat(kept.closed).isFalse();
    }

    @Test
    void openAiDefaultsToVectorsTheIndexTakes() {
        // An address nothing listens on: the vector size must be known without asking the API.
        runner().withPropertyValues("needle.embedder=openai", "needle.openai.url=http://127.0.0.1:1/v1",
                "needle.openai.api-key=k").run(context -> {
                    assertThat(context).hasNotFailed();
                    assertThat(context.getBean(ConfiguredComponents.class).embedder().dimensions()).isEqualTo(1024);
                    assertThat(context.getBean(Needle.class).semanticSearchAvailable()).isTrue();
                });
    }

    @Test
    void anApplicationNeedleBeanMeansNothingIsBuiltFromProperties() {
        // embedder=auto with needle-onnx present would load a model, if anything were built.
        new ApplicationContextRunner().withConfiguration(AutoConfigurations.of(NeedleAutoConfiguration.class))
                .withBean(Needle.class, () -> Needle.builder().build())
                .run(context -> {
                    assertThat(context).hasNotFailed();
                    assertThat(context).doesNotHaveBean(ConfiguredComponents.class);
                    assertThat(context).hasSingleBean(NeedleHealthIndicator.class);   // still about that Needle
                });
        // ... and settings that would only shape the Needle the starter builds are refused.
        assertFailsWith(runner().withPropertyValues("needle.embedder=none")
                        .withBean(Needle.class, () -> Needle.builder().build()),
                "needle.index-dir, needle.embedder has no effect: the application defines its own Needle bean");
    }

    @Test
    void chunkerNextToAnApplicationChunkerBeanIsRefused() {
        assertFailsWith(runner().withPropertyValues("needle.embedder=none", "needle.chunker=markdown")
                        .withBean(dev.needle.api.spi.Chunker.class, dev.needle.core.chunk.RecursiveChunker::new),
                "needle.chunker has no effect: the application defines its own Chunker bean");
    }

    @Test
    void settingsThatWouldHaveNoEffectAreRefused() {
        assertFailsWith(runner().withClassLoader(new FilteredClassLoader("dev.needle.onnx"))
                .withPropertyValues("needle.onnx.model=bge-small-en-v1.5"),
                "needle.onnx.model has no effect: needle.embedder=auto uses ONNX only when dev.needle:needle-onnx");
        assertFailsWith(runner().withPropertyValues("needle.embedder=none", "needle.onnx.model=x"),
                "needle.onnx.model has no effect: needle.embedder is none");
        assertFailsWith(runner().withPropertyValues("needle.onnx.model=x").withBean(Embedder.class, HashingEmbedder::new),
                "needle.onnx.model has no effect: the application defines its own Embedder bean");
        assertFailsWith(runner().withPropertyValues("needle.embedder=onnx").withBean(Embedder.class, HashingEmbedder::new),
                "needle.embedder has no effect: the application defines its own Embedder bean");
        assertFailsWith(runner().withPropertyValues("needle.embedder=none", "needle.onnx.reranker-model=x"),
                "needle.onnx.reranker-model has no effect: set needle.reranker=onnx");
        assertFailsWith(runner().withPropertyValues("needle.embedder=none", "needle.openai.dimensions=256"),
                "needle.openai.* has no effect: set needle.embedder=openai");
        assertFailsWith(runner().withPropertyValues("needle.embedder=none", "needle.rerank-depth=20"),
                "needle.rerank-depth has no effect without a reranker");
    }

    private static void assertFailsWith(ApplicationContextRunner runner, String message) {
        runner.run(context -> {
            assertThat(context).hasFailed();
            assertThat(org.springframework.core.NestedExceptionUtils.getMostSpecificCause(context.getStartupFailure()))
                    .hasMessageContaining(message);
        });
    }

    @Test
    void anAgentPolicyBeanAddsDeepSearch() {
        AgentPolicy policy = (q, passages, round, last) -> new AgentPolicy.Decision(true, List.of(), List.of());
        runner().withPropertyValues("needle.embedder=none").withBean(AgentPolicy.class, () -> policy)
                .run(context -> assertThat(context).hasSingleBean(DeepSearch.class));
    }

    @Test
    void healthReportsTheIndexWhenSpringBootHealthIsPresent() {
        runner().withPropertyValues("needle.embedder=none").run(context -> {
            context.getBean(Needle.class).index(new Document("a.txt", "alpha"));
            Health health = context.getBean(NeedleHealthIndicator.class).health(true);
            assertThat(health.getStatus()).isEqualTo(Status.UP);
            assertThat(health.getDetails()).containsEntry("documents", 1).containsEntry("semantic", false);
        });
        runner().withPropertyValues("needle.embedder=none")
                .withClassLoader(new FilteredClassLoader("org.springframework.boot.health"))
                .run(context -> assertThat(context).doesNotHaveBean(NeedleHealthIndicator.class));
    }

    @Test
    void closingTheContextReleasesTheIndex() {
        runner().withPropertyValues("needle.embedder=none")
                .run(context -> context.getBean(Needle.class).index(new Document("a.txt", "alpha")));
        // The write lock was released: the index opens for writing again.
        try (Needle again = Needle.builder().indexDir(dir.resolve("index")).build()) {
            assertThat(again.documentIds()).containsExactly("a.txt");
        }
    }
}
