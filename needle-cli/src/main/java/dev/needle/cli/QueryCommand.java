package dev.needle.cli;

import dev.needle.api.model.Hit;
import dev.needle.api.model.HitContext;
import dev.needle.api.model.SearchMode;
import dev.needle.api.model.SearchRequest;
import dev.needle.api.model.SearchResult;
import dev.needle.api.spi.AgentPolicy;
import dev.needle.api.spi.Embedder;
import dev.needle.api.spi.QueryRewriter;
import dev.needle.core.Needle;
import dev.needle.core.agent.DeepSearch;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Callable;
import picocli.CommandLine.Command;
import picocli.CommandLine.Mixin;
import picocli.CommandLine.Option;
import picocli.CommandLine.Parameters;

@Command(name = "query", mixinStandardHelpOptions = true, description = "Search an index.")
final class QueryCommand implements Callable<Integer> {

    @Parameters(index = "0", description = "Query text")
    String query;

    @Option(names = {"-k", "--top"}, defaultValue = "5", description = "Number of results (default: ${DEFAULT-VALUE})")
    int topK;

    @Option(names = "--mode", defaultValue = "HYBRID", description = "HYBRID, LEXICAL or SEMANTIC (default: ${DEFAULT-VALUE})")
    SearchMode mode;

    @Option(names = {"-f", "--filter"}, description = "Metadata filter key=value, repeatable, e.g. -f filename=a.md")
    Map<String, String> filters = new LinkedHashMap<>();

    @Option(names = "--explain", description = "Show per-stage ranks and timings")
    boolean explain;

    @Option(names = "--links", description = "Also rank the pages the best results link to (needs an index "
            + "built with link data)")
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
        try {
            return search();
        } catch (IllegalStateException | IllegalArgumentException | dev.needle.embed.RerankException
                | dev.needle.onnx.ModelException | dev.needle.anthropic.RewriteException
                | dev.needle.anthropic.AgentException e) {
            System.err.println(e.getMessage());
            return 2;
        } catch (java.io.UncheckedIOException e) {
            System.err.println("I/O error: " + e.getMessage());
            return 2;
        }
    }

    private int search() {
        if (!Files.isDirectory(options.indexDir)) {
            System.err.println("No index at " + options.indexDir + " - run `needle index <path>` first.");
            return 2;
        }
        rerank.validate(); // before loading the embedder, which may mean a download
        rewriter.validate();
        if (agent.deep && agent.auto) {
            throw new IllegalArgumentException("--deep and --auto are alternatives: --deep always searches deep, "
                    + "--auto only when the fast result looks unsure");
        }
        agent.validate();
        HitContext hitContext = context.build();
        Embedder embedder = options.build();
        QueryRewriter built = rewriter.build();
        List<QueryRewriter.Rewrite> rewrites = new ArrayList<>(1);
        QueryRewriter recording = built == null ? null : (q, answer) -> {
            QueryRewriter.Rewrite r = built.rewrite(q, answer);
            rewrites.add(r);
            return r;
        };
        AgentPolicy policy = agent.build();
        List<String> judgements = new ArrayList<>();
        AgentPolicy recordingPolicy = policy == null ? null : (q, passages, round, last) -> {
            AgentPolicy.Decision d = policy.judge(q, passages, round, last);
            judgements.add(d == AgentPolicy.Decision.ABSTAIN ? "round " + round + ": no judgement (refused or cut off)"
                    : "round " + round + ": kept " + d.keep().size() + " of " + passages.size()
                            + (d.sufficient() ? ", sufficient" : "")
                            + (d.queries().isEmpty() || last ? "" : ", next: " + String.join(" | ", d.queries())));
            return d;
        };
        try (Needle needle = rerank.apply(Needle.builder()).indexDir(options.indexDir).embedder(embedder)
                .queryRewriter(recording).readOnly(true).build()) {
            SearchRequest request = new SearchRequest(query, topK, mode, filters).withContext(hitContext)
                    .withFollowLinks(links);
            DeepSearch deep = recordingPolicy == null ? null : new DeepSearch(needle, recordingPolicy, agent.budget());
            SearchResult result = deep == null ? needle.search(request)
                    : agent.auto ? deep.searchAuto(request) : deep.search(request);
            int i = 1;
            for (Hit hit : result.hits()) {
                System.out.printf("%d. %s  (score %.4f%s)%n", i++, hit.chunk().metadata().getOrDefault("path",
                        hit.chunk().docId()), hit.score(), explain ? ", ranks " + hit.stageRanks() : "");
                System.out.println("   " + (context.enabled() ? hit.text().replace("\n", "\n   ") : snippet(hit.chunk().text())));
            }
            if (result.hits().isEmpty()) {
                System.out.println("No results.");
            }
            if (explain) {
                System.out.println();
                rewrites.forEach(r -> {
                    r.queries().forEach(q -> System.out.println("  rewritten: " + q));
                    if (r.hypotheticalAnswer() != null) {
                        System.out.println("  hyde: " + snippet(r.hypotheticalAnswer()));
                    }
                });
                judgements.forEach(j -> System.out.println("  deep " + j));
                result.trace().stages().forEach(s -> System.out.printf("  %-14s %6.1f ms  %d results%n",
                        s.name(), s.elapsed().toNanos() / 1e6, s.resultCount()));
            }
        } finally {
            EmbedderOptions.release(embedder);
            rerank.release();
            rewriter.release();
            agent.release();
        }
        return 0;
    }

    private static String snippet(String text) {
        String flat = text.replaceAll("\\s+", " ");
        return flat.length() <= 200 ? flat : flat.substring(0, 197) + "...";
    }
}
