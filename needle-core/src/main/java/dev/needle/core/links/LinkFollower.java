package dev.needle.core.links;

import dev.needle.api.model.Chunk;
import dev.needle.api.model.Hit;
import dev.needle.core.chunk.MarkdownChunker;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

/**
 * Turns the outgoing links of the best candidates into one more ranked list: the pages they point to, in the
 * order of the linking candidates. A link with an anchor lands on the target page's section with that
 * anchor; otherwise on that page's best chunk among the candidates, or its first chunk.
 */
public final class LinkFollower {

    private final Function<List<String>, Map<String, List<MarkdownLinks.Link>>> outlinks;
    private final Function<String, List<Chunk>> documentChunks;

    /**
     * @param outlinks       chunk id to its outgoing links, e.g. {@code LuceneIndex::outlinks}
     * @param documentChunks a document's chunks in order, empty if no such document
     */
    public LinkFollower(Function<List<String>, Map<String, List<MarkdownLinks.Link>>> outlinks,
            Function<String, List<Chunk>> documentChunks) {
        this.outlinks = outlinks;
        this.documentChunks = documentChunks;
    }

    /** Follows links from every candidate's page to any indexed page. */
    public List<Hit> follow(List<Hit> candidates, int sources) {
        return follow(candidates, sources, chunk -> true);
    }

    /**
     * @param candidates fused candidates, best first; the first {@code sources} are followed
     * @param allowed    which target chunks may be returned, e.g. the request's metadata filters, so a link
     *                   cannot bring in a page the search itself would exclude
     */
    public List<Hit> follow(List<Hit> candidates, int sources, java.util.function.Predicate<Chunk> allowed) {
        List<Hit> top = candidates.subList(0, Math.min(sources, candidates.size()));
        Map<String, List<MarkdownLinks.Link>> links = outlinks.apply(top.stream().map(h -> h.chunk().id()).toList());
        // Link path -> the resolved document's chunks, read once: resolving and fetching in two reads could
        // see different index snapshots, and a page deleted in between would leave an empty list.
        Map<String, List<Chunk>> byPath = new HashMap<>();
        Map<String, Hit> out = new LinkedHashMap<>();
        for (Hit source : top) {
            for (MarkdownLinks.Link link : links.getOrDefault(source.chunk().id(), List.of())) {
                List<Chunk> docChunks = byPath.computeIfAbsent(link.path(), this::resolve);
                if (docChunks.isEmpty() || docChunks.get(0).docId().equals(source.chunk().docId())) {
                    continue;                                  // not indexed, or a link back into the same page
                }
                Chunk target = target(docChunks, link.anchor(), candidates);
                if (allowed.test(target)) {
                    out.putIfAbsent(target.id(), new Hit(target, 0, Map.of()));
                }
            }
        }
        return new ArrayList<>(out.values());
    }

    /** The chunks of the first candidate id that names an indexed document; empty if none does. */
    private List<Chunk> resolve(String path) {
        for (String id : MarkdownLinks.candidates(path)) {
            List<Chunk> chunks = documentChunks.apply(id);
            if (!chunks.isEmpty()) {
                return chunks;
            }
        }
        return List.of();
    }

    private static Chunk target(List<Chunk> doc, String anchor, List<Hit> candidates) {
        if (!anchor.isEmpty()) {
            String want = MarkdownLinks.anchorKey(anchor);
            for (Chunk c : doc) {
                String section = c.metadata().get(MarkdownChunker.SECTION);
                if (section != null) {
                    String[] headings = section.split(java.util.regex.Pattern.quote(MarkdownChunker.PATH_SEPARATOR));
                    if (MarkdownLinks.anchorKey(MarkdownLinks.slug(headings[headings.length - 1])).equals(want)) {
                        return c;
                    }
                }
            }
        }
        String docId = doc.get(0).docId();
        return candidates.stream().map(Hit::chunk).filter(c -> c.docId().equals(docId)).findFirst().orElse(doc.get(0));
    }
}
