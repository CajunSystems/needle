package dev.needle.server;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.PropertyNamingStrategies;
import com.fasterxml.jackson.databind.exc.UnrecognizedPropertyException;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import dev.needle.core.Needle;
import dev.needle.core.agent.DeepSearch;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Serves a {@link Needle} as JSON over HTTP (see docs/api.md), on the JDK's HTTP server with a virtual
 * thread per request. Read-only unless built {@link Builder#writable writable}. Binding to anything but
 * loopback requires a bearer token, so an index is never exposed to a network unauthenticated.
 */
public final class NeedleHttpServer implements AutoCloseable {

    /** Request bodies larger than this are refused (413). */
    static final int MAX_BODY_BYTES = 16 * 1024 * 1024;

    private static final ObjectMapper JSON = new ObjectMapper()
            .setPropertyNamingStrategy(PropertyNamingStrategies.SNAKE_CASE)
            .enable(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES);

    private final HttpServer server;
    private final ExecutorService executor;
    private final Api api;
    private final byte[] token;

    private NeedleHttpServer(Builder b) throws IOException {
        InetAddress address = InetAddress.getByName(b.host);
        if (!address.isLoopbackAddress() && b.token == null) {
            throw new IllegalArgumentException("binding to " + b.host + " exposes the index beyond this machine: "
                    + "set a token (--token or NEEDLE_TOKEN) so clients must authenticate");
        }
        this.api = new Api(b.needle, b.deep, b.writable, b.version);
        this.token = b.token == null ? null : b.token.getBytes(StandardCharsets.UTF_8);
        this.executor = Executors.newVirtualThreadPerTaskExecutor();
        this.server = HttpServer.create(new InetSocketAddress(address, b.port), 0);
        server.setExecutor(executor);
        server.createContext("/v1/", this::handle);
        server.createContext("/", exchange -> respond(exchange, 404, Map.of("error",
                "not found: the API lives under /v1/ (GET /v1/health, POST /v1/search, ...)")));
        server.start();
    }

    public static Builder builder(Needle needle) {
        return new Builder(needle);
    }

    /** The port actually bound (useful with port 0). */
    public int port() {
        return server.getAddress().getPort();
    }

    @Override
    public void close() {
        server.stop(1);
        executor.close();
    }

    private void handle(HttpExchange exchange) throws IOException {
        try {
            if (token != null && !authorized(exchange.getRequestHeaders().getFirst("Authorization"))) {
                exchange.getResponseHeaders().add("WWW-Authenticate", "Bearer");
                throw new ApiException(401, "missing or wrong bearer token (Authorization: Bearer <token>)");
            }
            String path = exchange.getRequestURI().getPath();
            String method = exchange.getRequestMethod();
            Map<String, String> query = query(exchange.getRequestURI().getRawQuery());
            Object body = switch (path) {
                case "/v1/health" -> only(method, "GET", api::health);
                case "/v1/search" -> only(method, "POST", () -> api.search(read(exchange, Api.SearchBody.class)));
                case "/v1/documents" -> only(method, "GET", api::documents);
                case "/v1/document" -> switch (method) {
                    case "GET" -> api.document(query.get("id"));
                    case "PUT" -> api.put(query.get("id"), read(exchange, Api.DocumentBody.class));
                    case "DELETE" -> api.delete(query.get("id"));
                    default -> throw new ApiException(405, method + " is not allowed here; use GET, PUT or DELETE");
                };
                default -> throw new ApiException(404, "no such endpoint: " + path);
            };
            respond(exchange, 200, body);
        } catch (ApiException e) {
            respond(exchange, e.status, Map.of("error", e.getMessage()));
        } catch (IllegalStateException | IllegalArgumentException e) {
            // From the index: a replaced index on refresh, a closed index, an invalid document.
            respond(exchange, 409, Map.of("error", Objects.requireNonNullElse(e.getMessage(), e.toString())));
        } catch (RuntimeException e) {
            respond(exchange, 500, Map.of("error", e.getClass().getSimpleName() + ": " + e.getMessage()));
        } finally {
            exchange.close();
        }
    }

    private boolean authorized(String header) {
        if (header == null || !header.startsWith("Bearer ")) {
            return false;
        }
        // Constant-time comparison, so the token cannot be guessed from response times.
        return MessageDigest.isEqual(token, header.substring(7).strip().getBytes(StandardCharsets.UTF_8));
    }

    private static Object only(String method, String allowed, java.util.function.Supplier<Object> op) {
        if (!method.equals(allowed)) {
            throw new ApiException(405, method + " is not allowed here; use " + allowed);
        }
        return op.get();
    }

    private static <T> T read(HttpExchange exchange, Class<T> type) {
        try (InputStream in = exchange.getRequestBody()) {
            byte[] bytes = in.readNBytes(MAX_BODY_BYTES + 1);
            if (bytes.length > MAX_BODY_BYTES) {
                throw new ApiException(413, "request body larger than " + MAX_BODY_BYTES / (1024 * 1024) + " MB");
            }
            if (bytes.length == 0) {
                throw ApiException.badRequest("a JSON body is required");
            }
            return JSON.readValue(bytes, type);
        } catch (UnrecognizedPropertyException e) {
            throw ApiException.badRequest("unknown field \"" + e.getPropertyName() + "\"; known fields: "
                    + e.getKnownPropertyIds());
        } catch (JsonProcessingException e) {
            throw ApiException.badRequest("invalid JSON: " + e.getOriginalMessage());
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static Map<String, String> query(String raw) {
        Map<String, String> out = new java.util.HashMap<>();
        if (raw == null) {
            return out;
        }
        for (String pair : raw.split("&")) {
            int eq = pair.indexOf('=');
            String k = eq < 0 ? pair : pair.substring(0, eq);
            String v = eq < 0 ? "" : pair.substring(eq + 1);
            try {
                out.put(URLDecoder.decode(k, StandardCharsets.UTF_8), URLDecoder.decode(v, StandardCharsets.UTF_8));
            } catch (IllegalArgumentException e) {
                throw ApiException.badRequest("malformed query string: " + pair + " (encode ids with "
                        + "URL encoding, e.g. %25 for %)");
            }
        }
        return out;
    }

    private static void respond(HttpExchange exchange, int status, Object body) throws IOException {
        byte[] bytes = JSON.writeValueAsBytes(body);
        exchange.getResponseHeaders().set("Content-Type", "application/json; charset=utf-8");
        exchange.sendResponseHeaders(status, bytes.length);
        try (OutputStream out = exchange.getResponseBody()) {
            out.write(bytes);
        }
    }

    public static final class Builder {
        private final Needle needle;
        private DeepSearch deep;
        private boolean writable;
        private String host = "127.0.0.1";
        private int port = 7700;
        private String token;
        private String version = "dev";

        private Builder(Needle needle) {
            this.needle = Objects.requireNonNull(needle, "needle");
        }

        /** Offer {@code depth: deep} and {@code auto} in searches. */
        public Builder deep(DeepSearch deep) {
            this.deep = deep;
            return this;
        }

        /** Allow adding and deleting documents; the {@code Needle} must have been opened writable. */
        public Builder writable(boolean writable) {
            this.writable = writable;
            return this;
        }

        /** Default 127.0.0.1. Any other address needs a {@link #token}. */
        public Builder host(String host) {
            this.host = Objects.requireNonNull(host, "host");
            return this;
        }

        /** Default 7700; 0 picks a free port. */
        public Builder port(int port) {
            this.port = port;
            return this;
        }

        /** Require {@code Authorization: Bearer <token>} on every request. */
        public Builder token(String token) {
            this.token = token == null || token.isBlank() ? null : token;
            return this;
        }

        public Builder version(String version) {
            this.version = Objects.requireNonNull(version, "version");
            return this;
        }

        /** Binds and starts serving. */
        public NeedleHttpServer start() throws IOException {
            return new NeedleHttpServer(this);
        }
    }
}
