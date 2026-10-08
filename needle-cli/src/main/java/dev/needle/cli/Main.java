package dev.needle.cli;

import picocli.CommandLine;
import picocli.CommandLine.Command;

@Command(name = "needle", mixinStandardHelpOptions = true, version = "needle 0.1.0",
        description = "Hybrid (BM25 + vector) search over your documents.",
        subcommands = {IndexCommand.class, QueryCommand.class, EvalCommand.class})
public final class Main implements Runnable {

    public static void main(String[] args) {
        System.exit(new CommandLine(new Main()).execute(args));
    }

    @Override
    public void run() {
        new CommandLine(this).usage(System.out);
    }
}
