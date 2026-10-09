package dev.needle.core.chunk;

import dev.needle.api.model.Chunk;
import dev.needle.api.model.Document;
import dev.needle.api.spi.Chunker;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;

/**
 * Splits on the coarsest separator that fits (paragraph, line, sentence, word, character),
 * then packs the pieces into chunks of at most {@code maxChars} with {@code overlapChars}
 * of trailing context carried into the next chunk. Sizes are in characters, not tokens.
 */
public final class RecursiveChunker implements Chunker {

    private static final String[] SEPARATORS = {"\n\n", "\n", ". ", " ", ""};

    private final int maxChars;
    private final int overlapChars;

    public RecursiveChunker() {
        this(1000, 150);
    }

    public RecursiveChunker(int maxChars, int overlapChars) {
        if (maxChars < 1) {
            throw new IllegalArgumentException("maxChars must be >= 1");
        }
        if (overlapChars < 0 || overlapChars >= maxChars) {
            throw new IllegalArgumentException("overlapChars must be in [0, maxChars)");
        }
        this.maxChars = maxChars;
        this.overlapChars = overlapChars;
    }

    public int maxChars() {
        return maxChars;
    }

    public int overlapChars() {
        return overlapChars;
    }

    @Override
    public List<Chunk> chunk(Document doc) {
        List<Chunk> chunks = new ArrayList<>();
        for (String text : splitText(doc.text())) {
            int ordinal = chunks.size();
            chunks.add(new Chunk(doc.id() + "#" + ordinal, doc.id(), ordinal, text, doc.metadata()));
        }
        return chunks;
    }

    /**
     * The chunk texts {@link #chunk} would produce, stripped and non-empty, for chunkers that apply this
     * splitting to part of a document.
     */
    public List<String> splitText(String text) {
        List<String> atoms = new ArrayList<>();
        split(text, 0, atoms);

        List<String> pieces = new ArrayList<>();
        Deque<String> window = new ArrayDeque<>();
        int len = 0;
        for (String atom : atoms) {
            if (len + atom.length() > maxChars && !window.isEmpty()) {
                pieces.add(String.join("", window));
                while (!window.isEmpty() && (len > overlapChars || len + atom.length() > maxChars)) {
                    len -= window.removeFirst().length();
                }
            }
            window.addLast(atom);
            len += atom.length();
        }
        if (!window.isEmpty()) {
            pieces.add(String.join("", window));
        }

        List<String> texts = new ArrayList<>(pieces.size());
        for (String piece : pieces) {
            String stripped = piece.strip();
            if (!stripped.isEmpty()) {
                texts.add(stripped);
            }
        }
        return texts;
    }

    /** Splits {@code text} into atoms of at most maxChars whose concatenation equals the input. */
    private void split(String text, int sepIdx, List<String> out) {
        if (text.length() <= maxChars) {
            if (!text.isEmpty()) {
                out.add(text);
            }
            return;
        }
        String sep = SEPARATORS[sepIdx];
        if (sep.isEmpty()) {
            for (int i = 0; i < text.length(); i += maxChars) {
                out.add(text.substring(i, Math.min(text.length(), i + maxChars)));
            }
            return;
        }
        int start = 0;
        while (start < text.length()) {
            int at = text.indexOf(sep, start);
            int end = at < 0 ? text.length() : at + sep.length();
            split(text.substring(start, end), sepIdx + 1, out);
            start = end;
        }
    }
}
