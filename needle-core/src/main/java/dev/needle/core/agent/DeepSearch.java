package dev.needle.core.agent;

import dev.needle.api.model.Hit;
import dev.needle.api.model.HitContext;
import dev.needle.api.model.SearchMode;
import dev.needle.api.model.SearchRequest;
import dev.needle.api.model.SearchResult;
import dev.needle.api.model.Trace;
import dev.needle.api.spi.AgentPolicy;
import dev.needle.api.spi.Fuser;
import dev.needle.core.Needle;
import dev.needle.core.context.ContextExpander;
import dev.needle.core.fusion.ReciprocalRankFusion;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.function.LongSupplier;

/**
 * The slow path: search, let an {@link AgentPolicy} judge what was found, and search again with the queries
 * it asks for, until it judges the passages sufficient or the budget runs out. The passages it kept lead the
 * result, best first; every other passage found follows, ranked by fusing all the rounds' searches.
 *
 * <p>Each search is an ordinary {@link Needle#search} with the request's settings (mode, filters, links,
 * reranking, grouping); follow-up queries are not rewritten again, as the policy wrote them. Context per hit
 * is added once, to the final hits.
 */
public final class DeepSearch {

    /**
     * @param maxRounds         searches-then-judgements, at most; round 1 is the original query
     * @param maxQueries        follow-up queries searched per round, at most
     * @param passagesPerRound  new passages shown to the policy per round, besides those it kept
     * @param timeLimit         no new round starts after this; a round in progress finishes
     */
    public record Budget(int maxRounds, int maxQueries, int passagesPerRound, Duration timeLimit) {

        public static final Budget DEFAULT = new Budget(3, 3, 10, Duration.ofSeconds(60));

        public Budget {
            if (maxRounds < 1 || maxQueries < 1 || passagesPerRound < 1) {
                throw new IllegalArgumentException("maxRounds, maxQueries and passagesPerRound must be >= 1");
            }
            Objects.requireNonNull(timeLimit, "timeLimit");
        }

        public Budget withMaxRounds(int rounds) {
            return new Budget(rounds, maxQueries, passagesPerRound, timeLimit);
        }
    }

    /** Name of the stage-rank entry giving a kept passage's position in the policy's judgement. */
    public static final String KEPT = "kept";

    private final Needle needle;
    private final AgentPolicy policy;
    private final Budget budget;
    private final Fuser fuser = new ReciprocalRankFusion();
    private final LongSupplier clock;

    public DeepSearch(Needle needle, AgentPolicy policy, Budget budget) {
        this(needle, policy, budget, System::nanoTime);
    }

    DeepSearch(Needle needle, AgentPolicy policy, Budget budget, LongSupplier clock) {
        this.needle = Objects.requireNonNull(needle, "needle");
        this.policy = Objects.requireNonNull(policy, "policy");
        this.budget = Objects.requireNonNull(budget, "budget");
        this.clock = clock;
    }

    public SearchResult search(SearchRequest request) {
        return search(request, null);
    }

    /** Each search returns at least a round's worth of passages; context is added at the end. */
    private SearchRequest base(SearchRequest request) {
        return request.withContext(HitContext.NONE).withTopK(Math.max(request.topK(), budget.passagesPerRound()));
    }

    /** @param firstRound round 1's hits when already searched (by {@link #searchAuto}), else null */
    private SearchResult search(SearchRequest request, List<Hit> firstRound) {
        long start = clock.getAsLong();
        long deadline = start + budget.timeLimit().toNanos();
        List<Trace.Stage> stages = new ArrayList<>();
        SearchRequest base = base(request);

        Map<String, List<Hit>> lists = new LinkedHashMap<>();
        Set<String> searched = new HashSet<>();
        // Passages the policy has been shown. A hit retrieved but not shown (past passagesPerRound) stays
        // eligible, so a later round that ranks it higher can still show it.
        Set<String> shown = new HashSet<>();
        List<Hit> kept = List.of();
        List<String> next = List.of(request.query());
        for (int round = 1; ; round++) {
            long t = clock.getAsLong();
            List<Hit> fresh = new ArrayList<>();
            Map<String, List<Hit>> roundLists = new LinkedHashMap<>();
            for (String q : next) {
                if (!searched.add(q.toLowerCase(java.util.Locale.ROOT))) {
                    continue;
                }
                SearchRequest r = round == 1 ? base : base.withQuery(q).withRewrite(false);
                List<Hit> hits = round == 1 && firstRound != null ? firstRound : needle.search(r).hits();
                String name = round == 1 ? "deep" : "deep:" + lists.size();
                lists.put(name, hits);
                roundLists.put(name, hits);
            }
            if (roundLists.isEmpty()) {
                break;                                          // every follow-up was searched already
            }
            for (Hit h : fuser.fuse(roundLists, Integer.MAX_VALUE)) {
                if (fresh.size() < budget.passagesPerRound() && shown.add(h.chunk().id())) {
                    fresh.add(h);
                }
            }
            // The stage's count is the new passages this round found, which is what the policy is shown.
            stages.add(new Trace.Stage("search" + round, Duration.ofNanos(clock.getAsLong() - t), fresh.size()));

            boolean last = round >= budget.maxRounds() || clock.getAsLong() >= deadline;
            List<Hit> passages = new ArrayList<>(kept);
            passages.addAll(fresh);
            t = clock.getAsLong();
            AgentPolicy.Decision d = policy.judge(request.query(), passages, round, last);
            if (d == AgentPolicy.Decision.ABSTAIN) {
                stages.add(new Trace.Stage("judge" + round + ":abstained", Duration.ofNanos(clock.getAsLong() - t),
                        kept.size()));
                break;
            }
            Map<String, Hit> byId = new LinkedHashMap<>();
            passages.forEach(h -> byId.put(h.chunk().id(), h));
            kept = d.keep().stream().map(byId::get).filter(Objects::nonNull).toList();
            stages.add(new Trace.Stage("judge" + round, Duration.ofNanos(clock.getAsLong() - t), kept.size()));

            next = d.queries().stream().limit(budget.maxQueries()).toList();
            if (d.sufficient() || last || next.isEmpty() || clock.getAsLong() >= deadline) {
                break;
            }
        }

        List<Hit> ranked = rank(kept, fuser.fuse(lists, Integer.MAX_VALUE), request.groupByDocument());
        ranked = ranked.subList(0, Math.min(request.topK(), ranked.size()));
        if (request.context().mode() != HitContext.Mode.NONE) {
            long t = clock.getAsLong();
            ranked = new ContextExpander(needle::documentChunks).expand(ranked, request.context());
            stages.add(new Trace.Stage("context", Duration.ofNanos(clock.getAsLong() - t), ranked.size()));
        }
        return new SearchResult(ranked, new Trace(stages));
    }

    /**
     * The {@code auto} depth: the fast search, escalated to {@link #search} only when it looks unsure. It is
     * sure when the keyword and the vector search, each on its own, rank the fused top document first: two
     * extra one-document searches, a few milliseconds. Needs HYBRID, where there are two searches to agree.
     */
    public SearchResult searchAuto(SearchRequest request) {
        if (request.mode() != SearchMode.HYBRID || !needle.semanticSearchAvailable()) {
            throw new IllegalArgumentException("auto depth needs HYBRID search on an index with vectors: it "
                    + "escalates when the keyword and vector searches disagree on the top result");
        }
        long t = clock.getAsLong();
        // The fast search is run as a deep search's round 1 would run it, so on escalation its hits are round
        // 1's and the query is rewritten and reranked once, not twice.
        SearchResult fast = needle.search(base(request));
        boolean sure = !fast.hits().isEmpty() && agreesOnTop(request, fast.hits().get(0).chunk().docId());
        Trace.Stage decision = new Trace.Stage(sure ? "auto:fast" : "auto:deep", Duration.ofNanos(clock.getAsLong() - t),
                fast.hits().size());
        List<Trace.Stage> stages = new ArrayList<>();
        stages.add(decision);
        if (!sure) {
            SearchResult deep = search(request, fast.hits());
            stages.addAll(deep.trace().stages());
            return new SearchResult(deep.hits(), new Trace(stages));
        }
        stages.addAll(fast.trace().stages());
        List<Hit> hits = fast.hits().subList(0, Math.min(request.topK(), fast.hits().size()));
        if (request.context().mode() != HitContext.Mode.NONE) {
            long tc = clock.getAsLong();
            hits = new ContextExpander(needle::documentChunks).expand(hits, request.context());
            stages.add(new Trace.Stage("context", Duration.ofNanos(clock.getAsLong() - tc), hits.size()));
        }
        return new SearchResult(hits, new Trace(stages));
    }

    private boolean agreesOnTop(SearchRequest request, String topDocument) {
        SearchRequest one = request.withTopK(1).withGroupByDocument(true).withRewrite(false).withRerank(false)
                .withFollowLinks(false).withContext(HitContext.NONE);
        for (SearchMode mode : List.of(SearchMode.LEXICAL, SearchMode.SEMANTIC)) {
            List<Hit> top = needle.search(one.withMode(mode)).hits();
            if (top.isEmpty() || !top.get(0).chunk().docId().equals(topDocument)) {
                return false;
            }
        }
        return true;
    }

    /** Kept passages first, in the policy's order, then the fused rest; one per document when grouping. */
    static List<Hit> rank(List<Hit> kept, List<Hit> fused, boolean groupByDocument) {
        Map<String, Hit> fusedById = new LinkedHashMap<>();
        fused.forEach(h -> fusedById.put(h.chunk().id(), h));
        List<Hit> out = new ArrayList<>();
        Set<String> ids = new HashSet<>();
        Set<String> docs = new HashSet<>();
        for (int i = 0; i < kept.size(); i++) {
            Hit h = fusedById.getOrDefault(kept.get(i).chunk().id(), kept.get(i));
            Map<String, Integer> ranks = new LinkedHashMap<>(h.stageRanks());
            ranks.put(KEPT, i + 1);
            add(new Hit(h.chunk(), h.score(), ranks, h.context()), out, ids, docs, groupByDocument);
        }
        for (Hit h : fused) {
            add(h, out, ids, docs, groupByDocument);
        }
        return out;
    }

    private static void add(Hit h, List<Hit> out, Set<String> ids, Set<String> docs, boolean groupByDocument) {
        if (ids.add(h.chunk().id()) && (!groupByDocument || docs.add(h.chunk().docId()))) {
            out.add(h);
        }
    }
}
