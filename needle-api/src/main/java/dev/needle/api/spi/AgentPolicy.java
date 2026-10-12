package dev.needle.api.spi;

import dev.needle.api.model.Hit;
import java.util.List;
import java.util.Objects;

/**
 * Decides, between rounds of a deep search, whether what has been found answers the question and what to
 * search for next; typically an LLM. Each round it sees the passages judged useful so far plus the best new
 * ones, and judges them afresh, so an implementation can be stateless.
 */
public interface AgentPolicy {

    /**
     * @param question  the user's query
     * @param passages  the passages to judge: those kept from earlier rounds first, then new ones
     * @param round     1 for the judgement after the first search
     * @param lastRound whether no further search will follow, so {@link Decision#queries()} will be ignored
     * @return never null
     */
    Decision judge(String question, List<Hit> passages, int round, boolean lastRound);

    /**
     * @param sufficient whether the kept passages answer the question; ends the search
     * @param keep       chunk ids of the passages that help answer the question, most useful first; these
     *                   lead the final ranking, and only ids among the judged passages count
     * @param queries    what to search for next when not sufficient, each a standalone search query
     */
    record Decision(boolean sufficient, List<String> keep, List<String> queries) {

        /**
         * No judgement (the model refused or was cut off): the search ends with what it has, keeping the
         * passages kept so far. Compared by identity.
         */
        public static final Decision ABSTAIN = new Decision(true, List.of(), List.of());

        public Decision {
            keep = keep == null ? List.of() : keep.stream().filter(Objects::nonNull).distinct().toList();
            queries = queries == null ? List.of()
                    : queries.stream().filter(Objects::nonNull).map(String::strip).filter(q -> !q.isEmpty()).toList();
        }
    }
}
