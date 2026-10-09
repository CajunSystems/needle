package dev.needle.onnx;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.util.HexFormat;
import java.util.Objects;

/**
 * Keeps model files on local disk, fetching them from Hugging Face the first time they are needed.
 *
 * <p>Models are too large to ship inside a jar (the default is ~127 MB), so the alternative to a cache
 * is making every user fetch weights out of band before search works at all. Downloads are verified
 * against the digests pinned in {@link OnnxModel}, written through a temporary file so an interrupted
 * download never leaves a half-written model that looks valid, and never repeated once cached - so only
 * the first run touches the network, and indexing or querying offline afterwards works.
 *
 * <p>Cache root resolution, in order: the explicit constructor argument, {@code $NEEDLE_CACHE_DIR},
 * then {@code ~/.needle/models}. Set {@code $NEEDLE_OFFLINE=1} to fail instead of downloading, and
 * {@code $HF_ENDPOINT} to point at a mirror.
 */
public final class ModelCache {

    private static final String DEFAULT_ENDPOINT = "https://huggingface.co";
    private static final Duration CONNECT_TIMEOUT = Duration.ofSeconds(20);
    /** Large enough for a slow link to finish a ~130 MB file, short enough to not hang a CI job forever. */
    private static final Duration REQUEST_TIMEOUT = Duration.ofMinutes(30);
    private static final long PROGRESS_THRESHOLD_BYTES = 8L << 20;

    private final Path root;
    private final String endpoint;
    private final boolean offline;

    public ModelCache() {
        this(null);
    }

    /** @param root cache root, or null to resolve from the environment */
    public ModelCache(Path root) {
        this(root, env("HF_ENDPOINT", DEFAULT_ENDPOINT), "1".equals(System.getenv("NEEDLE_OFFLINE")));
    }

    ModelCache(Path root, String endpoint, boolean offline) {
        this.root = root != null ? root : defaultRoot();
        this.endpoint = endpoint.replaceAll("/+$", "");
        this.offline = offline;
    }

    private static Path defaultRoot() {
        String configured = System.getenv("NEEDLE_CACHE_DIR");
        return configured != null && !configured.isBlank()
                ? Path.of(configured)
                : Path.of(System.getProperty("user.home"), ".needle", "models");
    }

    private static String env(String name, String fallback) {
        String value = System.getenv(name);
        return value == null || value.isBlank() ? fallback : value;
    }

    public Path root() {
        return root;
    }

    /**
     * Ensures every file of {@code model} is present and verified, and returns the directory holding
     * them. Safe to call repeatedly; after the first success it only hashes nothing and does no I/O
     * beyond an existence check.
     */
    public Path ensure(OnnxModel model) {
        Objects.requireNonNull(model, "model");
        Path dir = directoryFor(model);
        for (String file : model.files()) {
            ensureFile(model, dir, file);
        }
        return dir;
    }

    /** {@code <root>/<repo with '/' replaced>/<revision>}, so revisions and repos never collide. */
    public Path directoryFor(OnnxModel model) {
        return root.resolve(model.repo().replace('/', '_')).resolve(model.revision());
    }

    /** The local path of one repo-relative file, flattened so {@code onnx/model.onnx} needs no subdirectory. */
    public Path resolve(OnnxModel model, String repoPath) {
        return directoryFor(model).resolve(repoPath.substring(repoPath.lastIndexOf('/') + 1));
    }

    private void ensureFile(OnnxModel model, Path dir, String repoPath) {
        Path target = resolve(model, repoPath);
        if (Files.isRegularFile(target)) {
            return;
        }
        if (offline) {
            throw new ModelException("NEEDLE_OFFLINE=1 but " + target + " is not cached. Run once with network "
                    + "access, or copy a prepared model directory there and pass it as the model directory.");
        }
        URI uri = URI.create(endpoint + "/" + model.repo() + "/resolve/" + model.revision() + "/" + repoPath);
        String expected = model.sha256().get(repoPath);
        try {
            Files.createDirectories(dir);
            Path part = Files.createTempFile(dir, target.getFileName() + ".", ".part");
            try {
                String actual = download(uri, part, repoPath);
                if (expected != null && !expected.equalsIgnoreCase(actual)) {
                    throw new ModelException("Checksum mismatch for " + uri + System.lineSeparator()
                            + "  expected sha256 " + expected + System.lineSeparator()
                            + "  actual   sha256 " + actual + System.lineSeparator()
                            + "The file served does not match the pinned revision. Nothing was cached.");
                }
                move(part, target);
            } finally {
                Files.deleteIfExists(part);
            }
        } catch (IOException e) {
            throw new ModelException("Cannot fetch " + uri + ": " + e.getMessage(), e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new ModelException("Interrupted while fetching " + uri, e);
        }
    }

    private static void move(Path from, Path to) throws IOException {
        try {
            Files.move(from, to, StandardCopyOption.ATOMIC_MOVE);
        } catch (AtomicMoveNotSupportedException e) {
            Files.move(from, to, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    /** Streams the response to {@code target} and returns its SHA-256, so the file is hashed as it arrives. */
    private String download(URI uri, Path target, String label) throws IOException, InterruptedException {
        try (HttpClient http = HttpClient.newBuilder()
                .connectTimeout(CONNECT_TIMEOUT)
                .followRedirects(HttpClient.Redirect.NORMAL)
                .build()) {
            HttpRequest request = HttpRequest.newBuilder(uri).timeout(REQUEST_TIMEOUT).GET().build();
            HttpResponse<InputStream> response = http.send(request, HttpResponse.BodyHandlers.ofInputStream());
            if (response.statusCode() != 200) {
                try (InputStream body = response.body()) {
                    body.readAllBytes(); // drain so the connection can be reused/closed cleanly
                }
                throw new ModelException("Download of " + uri + " failed with HTTP " + response.statusCode());
            }
            long total = response.headers().firstValueAsLong("content-length").orElse(-1);
            MessageDigest digest = sha256();
            try (DigestInputStream in = new DigestInputStream(response.body(), digest);
                    OutputStream out = Files.newOutputStream(target)) {
                copyWithProgress(in, out, total, label);
            }
            return HexFormat.of().formatHex(digest.digest());
        }
    }

    /**
     * Copies the stream, reporting progress on stderr for files big enough that a silent multi-minute
     * wait would look like a hang.
     */
    private static void copyWithProgress(InputStream in, OutputStream out, long total, String label)
            throws IOException {
        boolean report = total >= PROGRESS_THRESHOLD_BYTES;
        if (report) {
            System.err.printf("needle: downloading %s (%.0f MB), one time only%n", label, total / 1048576.0);
        }
        byte[] buffer = new byte[1 << 16];
        long copied = 0;
        int nextPercent = 10;
        int read;
        while ((read = in.read(buffer)) >= 0) {
            out.write(buffer, 0, read);
            copied += read;
            if (report && total > 0) {
                int percent = (int) (copied * 100 / total);
                if (percent >= nextPercent) {
                    System.err.printf("needle: %s %d%%%n", label, percent);
                    nextPercent = percent - percent % 10 + 10;
                }
            }
        }
        if (report) {
            System.err.println("needle: downloaded " + label);
        }
    }

    private static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 is required of every JVM", e);
        }
    }
}
