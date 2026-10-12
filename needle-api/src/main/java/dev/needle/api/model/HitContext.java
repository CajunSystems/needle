package dev.needle.api.model;

/**
 * What text each hit carries beyond its own chunk, for callers that read the passage (a person, an LLM)
 * rather than only the ranking. Ranking is unaffected: context is added to the final hits only.
 *
 * @param mode       {@link Mode#NONE}, {@link Mode#NEIGHBOURS} or {@link Mode#SECTION}
 * @param neighbours chunks to add on each side, for {@link Mode#NEIGHBOURS}
 * @param maxChars   upper bound on the length of a hit's context as returned; text is added outward from the
 *                   chunk, nearest first, until the next piece would exceed it. The chunk itself is always
 *                   kept, so a chunk longer than this comes back alone.
 */
public record HitContext(Mode mode, int neighbours, int maxChars) {

    public enum Mode {
        /** Only the matching chunk. */
        NONE,
        /** The chunk plus up to {@code neighbours} chunks before and after it in the same document. */
        NEIGHBOURS,
        /**
         * The chunk's section: the chunks around it that share its heading path or sit under it. Falls back
         * to {@link #NEIGHBOURS} with one neighbour for chunks without a heading path (plain text).
         */
        SECTION
    }

    public static final int DEFAULT_MAX_CHARS = 4000;

    public static final HitContext NONE = new HitContext(Mode.NONE, 0, 0);

    public HitContext {
        if (mode == null) {
            throw new IllegalArgumentException("mode is required");
        }
        if (mode == Mode.NEIGHBOURS && neighbours < 1) {
            throw new IllegalArgumentException("neighbours must be >= 1");
        }
        if (mode != Mode.NONE && maxChars < 1) {
            throw new IllegalArgumentException("maxChars must be >= 1");
        }
    }

    public static HitContext neighbours(int n) {
        return new HitContext(Mode.NEIGHBOURS, n, DEFAULT_MAX_CHARS);
    }

    public static HitContext section() {
        return new HitContext(Mode.SECTION, 1, DEFAULT_MAX_CHARS);
    }

    public HitContext withMaxChars(int max) {
        return new HitContext(mode, neighbours, max);
    }
}
