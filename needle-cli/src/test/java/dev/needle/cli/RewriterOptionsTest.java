package dev.needle.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.Map;
import org.junit.jupiter.api.Test;

class RewriterOptionsTest {

    private static RewriterOptions anthropic(Map<String, String> env) {
        RewriterOptions options = new RewriterOptions();
        options.kind = RewriterOptions.Kind.anthropic;
        options.env = env::get;
        return options;
    }

    @Test
    void aMissingKeyIsReportedBeforeAnythingLoads() {
        IllegalArgumentException e =
                assertThrows(IllegalArgumentException.class, () -> anthropic(Map.of()).validate());
        assertEquals("--rewriter anthropic needs an API key: set ANTHROPIC_API_KEY", e.getMessage());
    }

    @Test
    void eitherCredentialVariableIsEnough() {
        anthropic(Map.of("ANTHROPIC_API_KEY", "k")).validate();
        anthropic(Map.of("ANTHROPIC_AUTH_TOKEN", "t")).validate();
    }
}
