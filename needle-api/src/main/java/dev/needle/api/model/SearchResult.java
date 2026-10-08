package dev.needle.api.model;

import java.util.List;

public record SearchResult(List<Hit> hits, Trace trace) {

    public SearchResult {
        hits = List.copyOf(hits);
    }
}
