package dev.needle.core.agent;

import dev.needle.api.model.Hit;
import dev.needle.api.spi.AgentPolicy;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Decorator that remembers judgements by their exact inputs (question, round, last-round flag and the ids of
 * the passages shown), bounded LRU. A deep search strips context before searching, so the same request with
 * and without context gets the same judgements and the same ranking, as an evaluation comparing the two
 * needs, instead of a second set of API calls that vary on their own. Failures are not cached; concurrent
 * callers with the same inputs may both call the delegate.
 */
public final class CachingAgentPolicy implements AgentPolicy {

    private record Key(String question, int round, boolean lastRound, List<String> passageIds) {}

    private final AgentPolicy delegate;
    private final Map<Key, Decision> cache;

    public CachingAgentPolicy(AgentPolicy delegate, int maxEntries) {
        this.delegate = delegate;
        this.cache = new LinkedHashMap<>(16, 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(Map.Entry<Key, Decision> eldest) {
                return size() > maxEntries;
            }
        };
    }

    @Override
    public Decision judge(String question, List<Hit> passages, int round, boolean lastRound) {
        Key key = new Key(question, round, lastRound, passages.stream().map(h -> h.chunk().id()).toList());
        synchronized (cache) {
            Decision cached = cache.get(key);
            if (cached != null) {
                return cached;
            }
        }
        Decision d = delegate.judge(question, passages, round, lastRound);
        synchronized (cache) {
            cache.put(key, d);
        }
        return d;
    }
}
