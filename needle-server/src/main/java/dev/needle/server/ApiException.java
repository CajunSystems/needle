package dev.needle.server;

/** A request the API refuses, with the HTTP status and a message meant for the developer calling it. */
final class ApiException extends RuntimeException {

    final int status;

    ApiException(int status, String message) {
        super(message);
        this.status = status;
    }

    static ApiException badRequest(String message) {
        return new ApiException(400, message);
    }
}
