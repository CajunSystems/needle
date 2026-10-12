package dev.needle.cli;

import dev.needle.anthropic.AnthropicAgentPolicy;
import dev.needle.anthropic.AnthropicQueryRewriter;
import dev.needle.api.spi.AgentPolicy;
import dev.needle.core.agent.DeepSearch;
import picocli.CommandLine.Option;

/** Optional deep search (search, judge, search again), shared by commands that search. */
final class AgentOptions {

    @Option(names = "--deep",
            description = "Deep search: Claude judges the results and asks for follow-up searches until they answer "
                    + "the query or the budget runs out. Needs ANTHROPIC_API_KEY; one API call per round, seconds per query")
    boolean deep;

    @Option(names = "--auto",
            description = "Search fast, and deep only when the keyword and vector searches disagree on the top result "
                    + "(HYBRID only). Takes the --deep-* settings. In eval, adds MODE+auto columns")
    boolean auto;

    @Option(names = "--deep-model",
            description = "Claude model for --deep (default: " + AnthropicAgentPolicy.DEFAULT_MODEL + "; "
                    + AnthropicAgentPolicy.OPUS + " judges better but is slower and costs more)")
    String model;

    @Option(names = "--deep-rounds", description = "Rounds of searching and judging, at most (default: 3)")
    Integer rounds;

    @Option(names = "--deep-corpus",
            description = "What the index contains, e.g. \"the uv Python package manager docs\"; helps the model "
                    + "word its follow-up queries")
    String corpus;

    private AnthropicAgentPolicy built;

    /** Environment lookup; replaced in tests. */
    java.util.function.Function<String, String> env = System::getenv;

    boolean enabled() {
        return deep || auto;
    }

    /** Fails fast on settings that would otherwise be silently ignored. */
    void validate() {
        if (!enabled() && (model != null || rounds != null || corpus != null)) {
            throw new IllegalArgumentException("--deep-* options have no effect without --deep or --auto");
        }
        if (rounds != null && rounds < 1) {
            throw new IllegalArgumentException("--deep-rounds must be >= 1");
        }
        if (enabled() && !AnthropicQueryRewriter.hasEnvKey(env)) {
            throw new IllegalArgumentException((deep ? "--deep" : "--auto") + " needs an API key: set ANTHROPIC_API_KEY");
        }
    }

    DeepSearch.Budget budget() {
        return rounds == null ? DeepSearch.Budget.DEFAULT : DeepSearch.Budget.DEFAULT.withMaxRounds(rounds);
    }

    /** The configured policy, or null without --deep or --auto. Call {@link #release()} when finished. */
    AgentPolicy build() {
        validate();
        if (!enabled()) {
            return null;
        }
        AnthropicAgentPolicy.Builder b = AnthropicAgentPolicy.builder().corpus(corpus)
                .maxQueries(budget().maxQueries());
        if (model != null) {
            b.model(model);
        }
        built = b.build();
        return built;
    }

    void release() {
        if (built != null) {
            built.close();
            built = null;
        }
    }
}
