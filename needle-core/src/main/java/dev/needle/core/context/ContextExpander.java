package dev.needle.core.context;

import dev.needle.api.model.Chunk;
import dev.needle.api.model.Hit;
import dev.needle.api.model.HitContext;
import dev.needle.core.chunk.MarkdownChunker;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

/**
 * Adds the text around each hit's chunk (see {@link HitContext}): neighbouring chunks, or the chunk's
 * section. Pieces are added outward from the chunk, nearest first, alternating before and after, until the
 * next one would exceed the character budget. Joining drops what consecutive chunks repeat: a heading path
 * shared with the previous chunk, and the overlap a recursive chunker leaves between neighbours.
 */
public final class ContextExpander {

    private static final int MIN_OVERLAP = 20;
    private static final int MAX_OVERLAP = 1000;

    private final Function<String, List<Chunk>> documentChunks;

    /** @param documentChunks a document's chunks in ordinal order, e.g. {@code LuceneIndex::documentChunks} */
    public ContextExpander(Function<String, List<Chunk>> documentChunks) {
        this.documentChunks = documentChunks;
    }

    public List<Hit> expand(List<Hit> hits, HitContext context) {
        if (context.mode() == HitContext.Mode.NONE) {
            return hits;
        }
        Map<String, List<Chunk>> byDoc = new HashMap<>();   // several hits often share a document
        List<Hit> out = new ArrayList<>(hits.size());
        for (Hit hit : hits) {
            List<Chunk> doc = byDoc.computeIfAbsent(hit.chunk().docId(), documentChunks);
            out.add(hit.withContext(contextOf(hit.chunk(), doc, context)));
        }
        return out;
    }

    static String contextOf(Chunk hit, List<Chunk> doc, HitContext context) {
        int at = indexOf(doc, hit);
        if (at < 0) {
            // The document was re-indexed between ranking and now (ids are positional): the chunk alone.
            return hit.text();
        }
        String section = hit.metadata().get(MarkdownChunker.SECTION);
        boolean bySection = context.mode() == HitContext.Mode.SECTION && section != null;
        int reach = bySection ? Integer.MAX_VALUE : Math.max(1, context.neighbours());

        // Grow outward, nearest first, alternating before and after. The budget is checked against the
        // joined text itself, so separators and removed repetition are counted exactly.
        int lo = at, hi = at;
        String text = hit.text();
        boolean grew = true;
        while (grew) {
            grew = false;
            if (at - lo < reach && lo - 1 >= 0 && fits(doc.get(lo - 1), section, bySection)) {
                String wider = join(doc.subList(lo - 1, hi + 1));
                if (wider.length() <= context.maxChars()) {
                    lo--; text = wider; grew = true;
                }
            }
            if (hi - at < reach && hi + 1 < doc.size() && fits(doc.get(hi + 1), section, bySection)) {
                String wider = join(doc.subList(lo, hi + 2));
                if (wider.length() <= context.maxChars()) {
                    hi++; text = wider; grew = true;
                }
            }
        }
        return text;
    }

    /** In section mode, a chunk belongs if it has the hit's heading path or sits under it. */
    private static boolean fits(Chunk c, String section, boolean bySection) {
        if (!bySection) {
            return true;
        }
        String s = c.metadata().get(MarkdownChunker.SECTION);
        return s != null && (s.equals(section) || s.startsWith(section + MarkdownChunker.PATH_SEPARATOR));
    }

    /** Matches text as well as id: ids are positional, so after a re-index an id can name other text. */
    private static int indexOf(List<Chunk> doc, Chunk hit) {
        for (int i = 0; i < doc.size(); i++) {
            if (doc.get(i).id().equals(hit.id()) && doc.get(i).text().equals(hit.text())) {
                return i;
            }
        }
        return -1;
    }

    /**
     * Consecutive chunks of one document as one text, without what chunking repeats: a heading path shared
     * with the chunk before, and a chunker's overlap. Linear in the number of chunks.
     */
    public static String join(List<Chunk> chunks) {
        StringBuilder out = new StringBuilder(chunks.get(0).text());
        String previousHead = firstLine(chunks.get(0).text());
        for (Chunk c : chunks.subList(1, chunks.size())) {
            String text = c.text();
            String head = firstLine(text);
            if (head.equals(previousHead) && c.metadata().containsKey(MarkdownChunker.SECTION)) {
                text = text.substring(head.length()).stripLeading();   // same heading path as the chunk before
            }
            previousHead = head;
            int shared = overlap(out, text);
            if (shared > 0) {
                out.append(text.substring(shared));     // continues the previous chunk, often mid-sentence
            } else if (!text.isEmpty()) {
                out.append("\n\n").append(text);
            }
        }
        return out.toString();
    }

    private static String firstLine(String s) {
        int nl = s.indexOf('\n');
        return nl < 0 ? s : s.substring(0, nl);
    }

    /** Length of the longest prefix of {@code next} that {@code previous} ends with (a chunker's overlap). */
    private static int overlap(CharSequence previous, String next) {
        int max = Math.min(MAX_OVERLAP, Math.min(previous.length(), next.length()));
        String tail = previous.subSequence(previous.length() - max, previous.length()).toString();
        for (int len = max; len >= MIN_OVERLAP; len--) {
            if (tail.regionMatches(max - len, next, 0, len)) {   // compared in place, no copy per length
                return len;
            }
        }
        return 0;
    }
}
