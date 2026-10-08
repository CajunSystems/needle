package dev.needle.cli;

import dev.needle.api.model.SearchMode;
import dev.needle.core.Needle;
import dev.needle.eval.EvalQuery;
import dev.needle.eval.EvalReport;
import dev.needle.eval.Evaluator;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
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
            + "or \"relevant\":{\"doc.md\":2,\"other.md\":1} for graded judgments. Document ids are the paths shown by `needle query`.")
    Path queriesFile;

    @Option(names = "--modes", split = ",", description = "Modes to compare (default: all that the index supports)")
    List<SearchMode> modes;

    @Option(names = "--ks", split = ",", defaultValue = "1,5,10", description = "Cut-offs (default: ${DEFAULT-VALUE})")
    List<Integer> ks;

    @Option(names = "--warmup", defaultValue = "0", description = "Untimed warm-up passes before measuring latency")
    int warmup;

    @Option(names = "--json", description = "Also write the full per-query reports to this file")
    Path jsonOut;

    @Option(names = "--show-misses", description = "List queries for which no relevant document was retrieved")
    boolean showMisses;

    @Mixin
    EmbedderOptions options;

    @Override
    public Integer call() {
        if (!Files.isDirectory(options.indexDir)) {
            System.err.println("No index at " + options.indexDir + " - run `needle index <path>` first.");
            return 2;
        }
        try {
            List<EvalQuery> queries = EvalQuery.loadJsonl(queriesFile);
            List<SearchMode> toRun = modes != null ? modes
                    : options.kind == EmbedderOptions.Kind.none ? List.of(SearchMode.LEXICAL)
                            : List.of(SearchMode.LEXICAL, SearchMode.SEMANTIC, SearchMode.HYBRID);

            List<EvalReport> reports = new ArrayList<>();
            try (Needle needle = Needle.builder().indexDir(options.indexDir).embedder(options.build())
                    .readOnly(true).build()) {
                Evaluator evaluator = new Evaluator(ks, warmup);
                for (SearchMode mode : toRun) {
                    reports.add(evaluator.run(mode.name(), needle::search, queries, mode));
                }
            }
            print(reports);
            if (showMisses) {
                reports.forEach(this::printMisses);
            }
            if (jsonOut != null) {
                Files.writeString(jsonOut, "[" + String.join(",", reports.stream().map(EvalReport::toJson).toList()) + "]");
            }
            return 0;
        } catch (IllegalArgumentException | IllegalStateException e) {
            System.err.println(e.getMessage());
            return 2;
        } catch (java.io.IOException e) {
            System.err.println("Could not write " + jsonOut + ": " + e.getMessage());
            return 2;
        }
    }

    private static void print(List<EvalReport> reports) {
        System.out.printf("%d queries%n%n", reports.get(0).queryCount());
        System.out.printf("%-12s", "metric");
        reports.forEach(r -> System.out.printf("%10s", r.label()));
        System.out.println();
        for (String metric : reports.get(0).metrics().keySet()) {
            if (metric.startsWith("hit@")) {
                continue; // reported via misses; keep the table to the standard metrics
            }
            System.out.printf("%-12s", metric);
            reports.forEach(r -> System.out.printf("%10.3f", r.metrics().get(metric)));
            System.out.println();
        }
        System.out.printf("%-12s", "p50 ms");
        reports.forEach(r -> System.out.printf("%10.1f", r.latencyP50Ms()));
        System.out.printf("%n%-12s", "p95 ms");
        reports.forEach(r -> System.out.printf("%10.1f", r.latencyP95Ms()));
        System.out.println();
    }

    private void printMisses(EvalReport report) {
        List<EvalReport.QueryResult> misses = report.misses();
        System.out.printf("%n%s: %d queries with no relevant result%n", report.label(), misses.size());
        misses.forEach(m -> System.out.printf("  [%s] %s%n", m.id(), m.query()));
    }
}
