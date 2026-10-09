package dev.needle.embed;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.function.BiFunction;

/** Minimal JSON-over-HTTP POST with retries, shared by the remote model clients. */
final class HttpJson {

    private static final int MAX_ATTEMPTS = 4;

    private HttpJson() {}

    static HttpClient newClient() {
        return HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(10)).build();
    }

    /**
     * POSTs {@code json} and returns the response body. Retries 429, 5xx and I/O errors with
     * exponential backoff; other non-2xx statuses fail immediately.
     *
     * @param what  short description used in error messages, e.g. "Embedding request"
     * @param error creates the exception to throw, so each client keeps its own exception type
     */
    static String post(HttpClient http, URI endpoint, String apiKey, String json, String what,
                       BiFunction<String, Throwable, RuntimeException> error) {
        HttpRequest.Builder req = HttpRequest.newBuilder(endpoint)
                .timeout(Duration.ofSeconds(60))
                .header("Content-Type", "application/json");
        if (apiKey != null && !apiKey.isBlank()) {
            req.header("Authorization", "Bearer " + apiKey);
        }
        HttpRequest request = req.POST(HttpRequest.BodyPublishers.ofString(json)).build();

        for (int attempt = 1; ; attempt++) {
            try {
                HttpResponse<String> res = http.send(request, HttpResponse.BodyHandlers.ofString());
                int status = res.statusCode();
                if ((status == 429 || status >= 500) && attempt < MAX_ATTEMPTS) {
                    sleep(250L << attempt, what, error);
                    continue;
                }
                if (status / 100 != 2) {
                    throw error.apply(what + " failed: HTTP " + status + " " + abbreviate(res.body()), null);
                }
                return res.body();
            } catch (IOException e) {
                if (attempt >= MAX_ATTEMPTS) {
                    throw error.apply(what + " failed: " + e.getMessage(), e);
                }
                sleep(250L << attempt, what, error);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw error.apply("Interrupted during " + what.toLowerCase(), e);
            }
        }
    }

    /** Trims a response body for use in an error message (proxies can return whole HTML pages). */
    static String abbreviate(String body) {
        String flat = body.strip().replaceAll("\\s+", " ");
        return flat.length() <= 300 ? flat : flat.substring(0, 300) + "... [" + (flat.length() - 300) + " more chars]";
    }

    private static void sleep(long millis, String what, BiFunction<String, Throwable, RuntimeException> error) {
        try {
            Thread.sleep(millis);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw error.apply("Interrupted during " + what.toLowerCase(), e);
        }
    }
}
