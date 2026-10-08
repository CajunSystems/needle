package dev.needle.api.spi;

import dev.needle.api.model.Hit;
import java.util.List;
import java.util.Map;

/** Merges ranked lists from several retrievers into one ranking. */
public interface Fuser {

    /**
     * @param rankedLists retriever name to its hits, best first
     * @param limit       maximum number of fused hits to return
     */
    List<Hit> fuse(Map<String, List<Hit>> rankedLists, int limit);
}
