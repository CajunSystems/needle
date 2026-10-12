package dev.needle.cli;

import picocli.CommandLine;
import picocli.CommandLine.Command;

@Command(name = "needle", mixinStandardHelpOptions = true, version = "needle " + Main.VERSION,
        description = "Hybrid (BM25 + vector) search over your documents.",
        subcommands = {IndexCommand.class, QueryCommand.class, EvalCommand.class, McpCommand.class, ServeCommand.class})
public final class Main implements Runnable {

    static final String VERSION = "0.1.0";

    public static void main(String[] args) {
        System.exit(new CommandLine(new Main()).execute(args));
    }

    @Override
    public void run() {
        new CommandLine(this).usage(System.out);
    }
}
