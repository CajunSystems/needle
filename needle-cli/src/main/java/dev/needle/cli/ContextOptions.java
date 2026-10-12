package dev.needle.cli;

import dev.needle.api.model.HitContext;
import picocli.CommandLine.Option;

/** Text each hit carries beyond its chunk, shared by commands that search. */
final class ContextOptions {

    enum Kind { none, neighbours, section }

    @Option(names = "--context", defaultValue = "none",
            description = "Text each result carries beyond its matching chunk: none, neighbours (the chunks "
                    + "around it) or section (its Markdown section). Ranking is unaffected. Default: ${DEFAULT-VALUE}")
    Kind kind;

    @Option(names = "--context-neighbours",
            description = "Chunks on each side for --context neighbours (default: 1)")
    Integer neighbours;

    @Option(names = "--context-chars",
            description = "Most characters of context per result, its chunk included (default: "
                    + HitContext.DEFAULT_MAX_CHARS + ")")
    Integer maxChars;

    boolean enabled() {
        return kind != Kind.none;
    }

    /** Fails fast on settings that would otherwise be silently ignored. */
    HitContext build() {
        if (kind == Kind.none && (neighbours != null || maxChars != null)) {
            throw new IllegalArgumentException("--context-* options have no effect without --context neighbours|section");
        }
        if (kind != Kind.neighbours && neighbours != null) {
            throw new IllegalArgumentException("--context-neighbours only applies to --context neighbours");
        }
        HitContext context = switch (kind) {
            case none -> HitContext.NONE;
            case neighbours -> HitContext.neighbours(neighbours == null ? 1 : neighbours);
            case section -> HitContext.section();
        };
        return maxChars == null ? context : context.withMaxChars(maxChars);
    }
}
