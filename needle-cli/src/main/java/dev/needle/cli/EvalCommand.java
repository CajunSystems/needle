package dev.needle.cli;

import dev.needle.api.model.HitContext;
import dev.needle.api.model.SearchMode;
import dev.needle.api.model.SearchResult;
import dev.needle.api.spi.AgentPolicy;
import dev.needle.api.spi.Embedder;
import dev.needle.api.spi.QueryRewriter;
import dev.needle.core.Needle;
import dev.needle.core.agent.CachingAgentPolicy;
import dev.needle.core.agent.DeepSearch;
import dev.needle.core.rewrite.CachingQueryRewriter;
import dev.needle.embed.CachingEmbedder;
import dev.needle.eval.EvalQuery;
import dev.needle.eval.EvalReport;
import dev.needle.eval.Evaluator;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.Callable;
import picocli.CommandLine.Command;
import picocli.CommandLine.Mixin;
import picocli.CommandLine.Option;
import picocli.CommandLine.Parameters;

@Command(name = "eval", mixinStandardHelpOptions = true,
        description = "Measure retrieval quality (recall, nDCG, MRR) and latency of an existing index against "
                + "labelled queries, comparing search modes side by side.")
final class EvalCommand implements Callable<Integer> {

    @Parameters(index = "0", description = "JSON Lines file: {\"id\":\"q1\",\"query\":\"...\",\"relevant\":[\"doc/path.md\"]} "
            + "or \"relevant\":{\"doc.md\":2,\"other.md\":1} for graded judgments. Document ids are the paths shown by `needle query`. "
            + "Optional \"answers\":[\"phrase\", ...] adds answer@k: the share of those phrases found in the returned text.")
    Path queriesFile;

    @Option(names = "--modes", split = ",", description = "Modes to compare. Default: LEXICAL, plus SEMANTIC and HYBRID "
            + "when the index has vectors and an embedder is configured. Explicitly requested modes that cannot run are an error.")
    List<SearchMode> modes;

    @Option(names = "--ks", split = ",", defaultValue = "1,5,10", description = "Cut-offs (default: ${DEFAULT-VALUE})")
    List<Integer> ks;

    @Option(names = "--warmup", defaultValue = "1",
            description = "Untimed warm-up passes per mode before measuring latency (default: ${DEFAULT-VALUE})")
    int warmup;

    @Option(names = "--allow-unknown-ids",
            description = "Only warn (instead of failing) when judgments reference documents that are not in the index")
    boolean allowUnknownIds;

    @Option(names = "--json", description = "Also write the full per-query reports to this file")
    Path jsonOut;

    @Option(names = "--show-misses", description = "List queries for which no relevant document was retrieved")
    boolean showMisses;

    @Option(names = "--links", description = "Also report every mode with link following (MODE+links)")
    boolean links;

    @Mixin
    EmbedderOptions options;

    @Mixin
    RerankerOptions rerank;

    @Mixin
    RewriterOptions rewriter;

    @Mixin
    ContextOptions context;

    @Mixin
    AgentOptions agent;

    @Override
    public Integer call() {
        if (!Files.isDirectory(options.indexDir)) {
            System.err.println("No index at " + options.indexDir + " - run `needle index <path>` first.");
            return 2;
        }
        try {
            return evaluate();
        } catch (IllegalArgumentException | IllegalStateException | dev.needle.embed.RerankException
                | dev.needle.onnx.ModelException | dev.needle.anthropic.RewriteException
                | dev.needle.anthropic.AgentException e) {
            System.err.println(e.getMessage());
            return 2;
        } catch (UncheckedIOException | IOException e) {
            System.err.println("I/O error: " + e.getMessage());
            return 2;
        }
    }

    private int evaluate() throws IOException {
        List<EvalQuery> queries = EvalQuery.loadJsonl(queriesFile);
        Evaluator evaluator = new Evaluator(ks, warmup); // validates ks and warmup before any work

        rerank.validate(); // before loading the embedder, which may mean a download
        rewriter.validate();
        if (agent.auto && modes != null && !modes.contains(SearchMode.HYBRID)) {
            throw autoNeedsHybrid();
        }
        agent.validate();
        context.build(); // validate flags before loading anything
        Embedder embedder = options.build();
        try {
            return evaluate(queries, evaluator, embedder);
        } finally {
            EmbedderOptions.release(embedder);
            rerank.release();
            rewriter.release();
            agent.release();
        }
    }

    private int evaluate(List<EvalQuery> queries, Evaluator evaluator, Embedder embedder) throws IOException {
        Embedder cached = embedder == null ? null : new CachingEmbedder(embedder, 100_000);
        QueryRewriter built = rewriter.build();
        QueryRewriter rewrites = built == null ? null : new CachingQueryRewriter(built, 100_000);
        AgentPolicy policy = agent.build();
        int[] judgements = {0};
        AgentPolicy counting = policy == null ? null : (q, passages, round, last) -> {
            judgements[0]++;
            return policy.judge(q, passages, round, last);
        };
        // Deep columns are measured once, without warm-up: every pass would pay for the API calls again.
        Evaluator deepEvaluator = new Evaluator(ks, 0);
        List<EvalReport> reports = new ArrayList<>();
        try (Needle needle = rerank.apply(Needle.builder()).indexDir(options.indexDir).embedder(cached)
                .queryRewriter(rewrites).readOnly(true).build()) {
            checkJudgments(queries, needle.documentIds());

            boolean semantic = needle.semanticSearchAvailable();
            List<SearchMode> toRun = modes != null ? modes
                    : semantic ? List.of(SearchMode.LEXICAL, SearchMode.SEMANTIC, SearchMode.HYBRID)
                            : List.of(SearchMode.LEXICAL);
            if (!semantic && toRun.stream().anyMatch(m -> m != SearchMode.LEXICAL)) {
                // Needle would quietly turn HYBRID into LEXICAL, producing a mislabelled column.
                throw new IllegalStateException("Cannot evaluate " + toRun.stream().filter(m -> m != SearchMode.LEXICAL).toList()
                        + ": " + (cached == null ? "--embedder none was given"
                                : "this index was built without vectors") + ". Use --modes LEXICAL, or re-index with an embedder.");
            }

            if (agent.auto && !toRun.contains(SearchMode.HYBRID)) {
                throw autoNeedsHybrid();   // the default modes on an index without vectors
            }
            List<String> notes = new ArrayList<>();
            long withAnswers = queries.stream().filter(q -> !q.answers().isEmpty()).count();
            if (withAnswers > 0) {
                notes.add(String.format("answer@k: share of answer phrases in the returned text, over the %d of %d "
                        + "queries that list answers", withAnswers, queries.size()));
            }
            if (rewrites != null) {
                // Rewrite every query once up front: every mode and pass then searches the same rewrite, and
                // the API call stays out of the per-mode latency (it is reported here instead).
                long start = System.nanoTime();
                // Needle asks for a hypothetical answer only when the mode searches semantically.
                toRun.stream().map(m -> m != SearchMode.LEXICAL).distinct()
                        .forEach(answer -> queries.forEach(q -> rewrites.rewrite(q.query(), answer)));
                notes.add(String.format("query rewriting (excluded from latency): %.1f ms/query avg",
                        (System.nanoTime() - start) / 1e6 / queries.size()));
            }
            if (semantic) {
                // Embed every query once up front: all modes then see identical, cached query vectors,
                // no paid call is repeated, and network time stays out of the per-mode latency.
                long start = System.nanoTime();
                queries.forEach(q -> cached.embedQuery(q.query()));
                notes.add(String.format("query embedding (excluded from latency): %.1f ms/query avg",
                        (System.nanoTime() - start) / 1e6 / queries.size()));
            }
            for (SearchMode mode : toRun) {
                // One Needle (one index snapshot, same cached query vectors and rewrites); only the rewrite
                // and rerank stages differ between columns.
                HitContext hitContext = context.build();
                for (boolean rewrite : rewrites == null ? List.of(false) : List.of(false, true)) {
                    for (boolean withLinks : links ? List.of(false, true) : List.of(false)) {
                        // A deep column and its +context twin share cached judgements, and only they do: a deep
                        // search strips context, so the twin sees the same passages and must get the same
                        // judgements rather than a second set that varies on its own. Other columns call the
                        // API afresh, so each one's call count and latency are its own.
                        Map<Boolean, AgentPolicy> judged = new HashMap<>();
                        for (boolean withContext : context.enabled() ? List.of(false, true) : List.of(false)) {
                            Evaluator.Searcher searcher = request -> needle.search(request.withRewrite(rewrite)
                                    .withFollowLinks(withLinks).withContext(withContext ? hitContext : HitContext.NONE));
                            String label = mode.name() + (rewrite ? "+rewrite" : "") + (withLinks ? "+links" : "")
                                    + (withContext ? "+context" : "");
                            reports.add(evaluator.run(label, searcher, queries, mode, false));
                            if (rerank.enabled()) {
                                reports.add(evaluator.run(label + "+rerank", searcher, queries, mode, true));
                            }
                            if (counting != null) {
                                for (boolean reranked : rerank.enabled() ? List.of(false, true) : List.of(false)) {
                                    DeepSearch deep = new DeepSearch(needle, judged.computeIfAbsent(reranked,
                                            r -> new CachingAgentPolicy(counting, 100_000)), agent.budget());
                                    Evaluator.Searcher deepSearcher = request -> deep.search(request.withRewrite(rewrite)
                                            .withFollowLinks(withLinks).withContext(withContext ? hitContext : HitContext.NONE));
                                    for (boolean auto : depths(mode)) {
                                        String deepLabel = label + (reranked ? "+rerank" : "") + (auto ? "+auto" : "+deep");
                                        int[] escalated = {0};
                                        Evaluator.Searcher depthSearcher = !auto ? deepSearcher : request -> {
                                            SearchResult r = deep.searchAuto(request.withRewrite(rewrite)
                                                    .withFollowLinks(withLinks).withContext(withContext ? hitContext : HitContext.NONE));
                                            if (r.trace().stages().get(0).name().equals("auto:deep")) {
                                                escalated[0]++;
                                            }
                                            return r;
                                        };
                                        int before = judgements[0];
                                        reports.add(deepEvaluator.run(deepLabel, depthSearcher, queries, mode, reranked));
                                        int calls = judgements[0] - before;
                                        String share = auto ? String.format("%d of %d queries escalated", escalated[0],
                                                queries.size()) : "";
                                        if (auto && agent.deep) {
                                            // Escalated queries replay the +deep column's judgements: the two columns then
                                            // differ only in which queries went deep, not in how the judge varied.
                                            notes.add(deepLabel + ": " + share + ", judged as in the +deep column "
                                                    + "(latency excludes the judgements)");
                                        } else if (calls > 0 || !withContext) {
                                            notes.add(String.format("%s: %.2f judgements/query (each one API call)%s, latency "
                                                    + "includes them", deepLabel, calls / (double) queries.size(),
                                                    share.isEmpty() ? "" : ", " + share));
                                        } else {
                                            notes.add(deepLabel + ": the same judgements as without context (latency "
                                                    + "excludes them)" + (share.isEmpty() ? "" : ", " + share));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            print(reports, notes, rerank.enabled());
        }
        if (showMisses) {
            reports.forEach(this::printMisses);
        }
        if (jsonOut != null) {
            Files.writeString(jsonOut, EvalReport.toJson(reports));
        }
        return 0;
    }

    private static IllegalArgumentException autoNeedsHybrid() {
        return new IllegalArgumentException("--auto needs HYBRID among the modes: it escalates when the keyword "
                + "and vector searches disagree on the top result");
    }

    /** Which depth columns to add for {@code mode}: false for +deep, true for +auto (HYBRID only). */
    private List<Boolean> depths(SearchMode mode) {
        List<Boolean> d = new ArrayList<>(2);
        if (agent.deep) {
            d.add(false);
        }
        if (agent.auto && mode == SearchMode.HYBRID) {
            d.add(true);
        }
        return d;
    }

    private void checkJudgments(List<EvalQuery> queries, Set<String> indexed) {
        Set<String> unknown = EvalQuery.unknownDocuments(queries, indexed);
        if (unknown.isEmpty()) {
            return;
        }
        String shown = String.join(", ", unknown.stream().limit(10).toList()) + (unknown.size() > 10 ? ", ..." : "");
        String examples = String.join(", ", indexed.stream().sorted().limit(3).toList());
        String message = unknown.size() + " relevant document id(s) in " + queriesFile + " are not in the index: " + shown
                + ". Document ids are paths relative to the indexed root with '/' separators"
                + (examples.isEmpty() ? "" : ", e.g. " + examples) + ".";
        if (!allowUnknownIds) {
            throw new IllegalArgumentException(message + " Fix the labels, or pass --allow-unknown-ids to continue.");
        }
        System.err.println("warning: " + message);
    }

    private static void print(List<EvalReport> reports, List<String> notes, boolean reranked) {
        System.out.printf("%d queries%n%n", reports.get(0).queryCount());
        System.out.printf("%-12s", "metric");
        // Wide enough for labels like "SEMANTIC+rewrite+rerank".
        int width = Math.max(16, reports.stream().mapToInt(r -> r.label().length() + 2).max().orElse(0));
        reports.forEach(r -> System.out.printf("%" + width + "s", r.label()));
        System.out.println();
        for (String metric : reports.get(0).metrics().keySet()) {
            if (metric.startsWith("hit@")) {
                continue; // reported via misses; keep the table to the standard metrics
            }
            System.out.printf("%-12s", metric);
            reports.forEach(r -> System.out.printf("%" + width + ".3f", r.metrics().get(metric)));
            System.out.println();
        }
        System.out.printf("%-12s", "p50 ms");
        reports.forEach(r -> System.out.printf("%" + width + ".1f", r.latencyP50Ms()));
        System.out.printf("%n%-12s", "p95 ms");
        reports.forEach(r -> System.out.printf("%" + width + ".1f", r.latencyP95Ms()));
        System.out.println();
        if (!notes.isEmpty()) {
            System.out.println();
            notes.forEach(System.out::println);
        }
        if (reranked) {
            System.out.println("note: +rerank latency includes reranker calls (network round trips for a remote reranker). "
                    + "Each query is reranked once per warm-up pass and once when measured, per mode.");
        }
        if (reports.get(0).queryCount() < 20) {
            System.out.println("note: fewer than 20 queries, so p95 is essentially the slowest query.");
        }
    }

    private void printMisses(EvalReport report) {
        List<EvalReport.QueryResult> misses = report.misses();
        System.out.printf("%n%s: %d queries with no relevant result%n", report.label(), misses.size());
        misses.forEach(m -> System.out.printf("  [%s] %s%n", m.id(), m.query()));
    }
}
