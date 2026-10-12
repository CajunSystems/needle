package dev.needle.anthropic;

/** Judging passages in a deep search failed: the API could not be reached, rejected the key, or returned an error. */
public final class AgentException extends RuntimeException {

    public AgentException(String message, Throwable cause) {
        super(message, cause);
    }
}
