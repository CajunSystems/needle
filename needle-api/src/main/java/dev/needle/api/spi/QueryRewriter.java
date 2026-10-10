package dev.needle.api.spi;

import java.util.List;
import java.util.Objects;

/**
 * Turns a query into extra queries before retrieval, typically with an LLM. The original query is always
 * searched as well; every extra query adds its own ranked lists to fusion, and the reranker still scores
 * against the original query.
 */
public interface QueryRewriter {

    /**
     * @param hypotheticalAnswer whether a hypothetical answer will be searched; false for keyword-only
     *                           searches, where an implementation should not spend time writing one
     * @return never null; {@link Rewrite#NONE} searches the original query only
     */
    Rewrite rewrite(String query, boolean hypotheticalAnswer);

    /** Searches the original query only. */
    static QueryRewriter none() {
        return (query, hypotheticalAnswer) -> Rewrite.NONE;
    }

    /**
     * @param queries            alternative phrasings, each searched lexically and semantically
     * @param hypotheticalAnswer a passage that would answer the query, searched semantically as if it were
     *                           a document (HyDE: answers resemble answers more than questions do); null for none
     */
    record Rewrite(List<String> queries, String hypotheticalAnswer) {

        public static final Rewrite NONE = new Rewrite(List.of(), null);

        public Rewrite {
            queries = queries == null ? List.of()
                    : queries.stream().filter(Objects::nonNull).map(String::strip).filter(q -> !q.isEmpty()).toList();
            hypotheticalAnswer = hypotheticalAnswer == null || hypotheticalAnswer.isBlank() ? null
                    : hypotheticalAnswer.strip();
        }

        public boolean isEmpty() {
            return queries.isEmpty() && hypotheticalAnswer == null;
        }
    }
}
