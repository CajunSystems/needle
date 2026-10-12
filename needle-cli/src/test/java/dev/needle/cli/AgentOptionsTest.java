package dev.needle.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.Map;
import org.junit.jupiter.api.Test;

class AgentOptionsTest {

    private static AgentOptions deep(Map<String, String> env) {
        AgentOptions options = new AgentOptions();
        options.deep = true;
        options.env = env::get;
        return options;
    }

    @Test
    void aMissingKeyIsReportedBeforeAnythingLoads() {
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class, () -> deep(Map.of()).validate());
        assertEquals("--deep needs an API key: set ANTHROPIC_API_KEY", e.getMessage());
        deep(Map.of("ANTHROPIC_AUTH_TOKEN", "t")).validate();
    }

    @Test
    void roundsSetTheBudget() {
        AgentOptions options = deep(Map.of("ANTHROPIC_API_KEY", "k"));
        options.rounds = 2;
        options.validate();
        assertEquals(2, options.budget().maxRounds());
        options.rounds = 0;
        assertThrows(IllegalArgumentException.class, options::validate);
    }
}
