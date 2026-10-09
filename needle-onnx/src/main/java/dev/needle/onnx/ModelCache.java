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
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.Locale;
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
 * <p>Cached files are re-verified too, not trusted because they exist: a file replaced by hand, cut short
 * by an interrupted copy, or corrupted on disk would otherwise fail later with an obscure ONNX Runtime
 * error, or worse, load and embed with the wrong weights. Hashing the default model takes a fraction of a
 * second, so the digest is recorded in a {@code .verified} marker beside the file together with its size
 * and modification time, and the file is only hashed again when either changes.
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
     * them. Safe to call repeatedly; once verified, a file that has not changed costs a stat and a read of
     * its marker. A cached file whose digest no longer matches is downloaded again, or refused offline.
     */
    public Path ensure(OnnxModel model) {
        Objects.requireNonNull(model, "model");
        Path dir = directoryFor(model);
        List<String> missing = new ArrayList<>();
        for (String file : model.files()) {
            if (!isCachedAndValid(model, file)) {
                missing.add(file);
            }
        }
        if (missing.isEmpty()) {
            return dir;
        }
        if (offline) {
            throw new ModelException("NEEDLE_OFFLINE=1 but " + resolve(model, missing.get(0)) + " is not cached "
                    + "(or failed verification). Run once with network access, or copy a prepared model "
                    + "directory there and pass it as the model directory.");
        }
        // One client for every file, so they share a connection and the redirect to the CDN.
        try (HttpClient http = HttpClient.newBuilder()
                .connectTimeout(CONNECT_TIMEOUT)
                .followRedirects(HttpClient.Redirect.NORMAL)
                .build()) {
            for (String file : missing) {
                download(http, model, dir, file);
            }
        }
        return dir;
    }

    /** {@code <root>/<repo with '/' replaced>/<revision>}, so revisions and repos never collide. */
    public Path directoryFor(OnnxModel model) {
        return root.resolve(model.repo().replace('/', '_')).resolve(model.revision());
    }

    /** The local path of one repo-relative file, flattened so {@code onnx/model.onnx} needs no subdirectory. */
    public Path resolve(OnnxModel model, String repoPath) {
        return directoryFor(model).resolve(fileName(repoPath));
    }

    /**
     * The flat file name a repo-relative path is stored under. A model directory given in place of the
     * cache uses the same rule, so one copied out of the cache resolves unchanged.
     */
    static String fileName(String repoPath) {
        return repoPath.substring(repoPath.lastIndexOf('/') + 1);
    }

    private static Path markerFor(Path file) {
        return file.resolveSibling("." + file.getFileName() + ".verified");
    }

    /**
     * True if the file is present and matches its pinned digest. A file with no pinned digest cannot be
     * checked and is trusted as it is. A file that fails is deleted, so it is fetched again.
     */
    private boolean isCachedAndValid(OnnxModel model, String repoPath) {
        Path target = resolve(model, repoPath);
        if (!Files.isRegularFile(target)) {
            return false;
        }
        String expected = model.sha256().get(repoPath);
        if (expected == null) {
            return true;
        }
        Path marker = markerFor(target);
        try {
            String stamp = stamp(target, expected);
            if (Files.isRegularFile(marker) && Files.readString(marker).equals(stamp)) {
                return true;
            }
            String actual = sha256(target);
            if (expected.equalsIgnoreCase(actual)) {
                Files.writeString(marker, stamp);
                return true;
            }
            System.err.println("needle: cached " + target + " does not match its pinned sha256 (expected "
                    + expected + ", found " + actual + "); discarding it");
            Files.deleteIfExists(marker);
            Files.delete(target);
            return false;
        } catch (IOException e) {
            throw new ModelException("Cannot verify cached " + target + ": " + e.getMessage(), e);
        }
    }

    /** What a marker records: the verified digest plus enough metadata to notice the file changing. */
    private static String stamp(Path file, String digest) throws IOException {
        return digest.toLowerCase(Locale.ROOT) + " " + Files.size(file) + " "
                + Files.getLastModifiedTime(file).toMillis();
    }

    private void download(HttpClient http, OnnxModel model, Path dir, String repoPath) {
        Path target = resolve(model, repoPath);
        URI uri = URI.create(endpoint + "/" + model.repo() + "/resolve/" + model.revision() + "/" + repoPath);
        String expected = model.sha256().get(repoPath);
        try {
            Files.createDirectories(dir);
            Path part = Files.createTempFile(dir, target.getFileName() + ".", ".part");
            try {
                String actual = fetch(http, uri, part, repoPath);
                if (expected != null && !expected.equalsIgnoreCase(actual)) {
                    throw new ModelException("Checksum mismatch for " + uri + System.lineSeparator()
                            + "  expected sha256 " + expected + System.lineSeparator()
                            + "  actual   sha256 " + actual + System.lineSeparator()
                            + "The file served does not match the pinned revision. Nothing was cached.");
                }
                move(part, target);
                if (expected != null) {
                    Files.writeString(markerFor(target), stamp(target, expected));
                }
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
    private static String fetch(HttpClient http, URI uri, Path target, String label)
            throws IOException, InterruptedException {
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

    private static String sha256(Path file) throws IOException {
        MessageDigest digest = sha256();
        try (DigestInputStream in = new DigestInputStream(Files.newInputStream(file), digest)) {
            in.transferTo(OutputStream.nullOutputStream());
        }
        return HexFormat.of().formatHex(digest.digest());
    }

    private static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 is required of every JVM", e);
        }
    }
}
