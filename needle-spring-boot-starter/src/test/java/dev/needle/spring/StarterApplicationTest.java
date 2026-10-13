package dev.needle.spring;

import static org.assertj.core.api.Assertions.assertThat;

import dev.needle.core.Needle;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.boot.SpringBootConfiguration;
import org.springframework.boot.WebApplicationType;
import org.springframework.boot.autoconfigure.EnableAutoConfiguration;
import org.springframework.boot.builder.SpringApplicationBuilder;
import org.springframework.context.ConfigurableApplicationContext;

/** As an application uses it: found through AutoConfiguration.imports, sources indexed before it is ready. */
class StarterApplicationTest {

    @SpringBootConfiguration
    @EnableAutoConfiguration
    static class App {}

    @Test
    void anApplicationGetsANeedleWithItsSourcesIndexed(@TempDir Path dir) throws Exception {
        Path docs = Files.createDirectories(dir.resolve("docs"));
        Files.writeString(docs.resolve("install.md"), "# Install\n\nRun the installer script.");
        try (ConfigurableApplicationContext context = new SpringApplicationBuilder(App.class)
                .web(WebApplicationType.NONE)
                .run("--needle.index-dir=" + dir.resolve("index"), "--needle.embedder=none",
                        "--needle.sources=" + docs)) {
            Needle needle = context.getBean(Needle.class);
            assertThat(needle.documentIds()).containsExactly("install.md");
            assertThat(needle.search("installer script").hits()).isNotEmpty();
        }
    }
}
