package dev.needle.anthropic;

/** Query rewriting failed: the API could not be reached, rejected the key, or returned an error. */
public final class RewriteException extends RuntimeException {

    public RewriteException(String message, Throwable cause) {
        super(message, cause);
    }
}
