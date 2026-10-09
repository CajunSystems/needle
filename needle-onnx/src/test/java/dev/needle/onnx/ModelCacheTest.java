package dev.needle.onnx;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class ModelCacheTest {

    private static final String ONNX_BODY = "not really a model, but bytes all the same";
    private static final String VOCAB_BODY = "[PAD]\n[UNK]\n[CLS]\n[SEP]\nplay\n";

    private HttpServer server;
    private String endpoint;
    private final AtomicInteger requests = new AtomicInteger();
    private volatile int errorStatus;
    private volatile String onnxBody = ONNX_BODY;

    @BeforeEach
    void start() throws IOException {
        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/", exchange -> {
            requests.incrementAndGet();
            if (errorStatus != 0) {
                exchange.sendResponseHeaders(errorStatus, -1);
                exchange.close();
                return;
            }
            String path = exchange.getRequestURI().getPath();
            String body = path.endsWith("vocab.txt") ? VOCAB_BODY : onnxBody;
            byte[] out = body.getBytes(StandardCharsets.UTF_8);
            exchange.sendResponseHeaders(200, out.length);
            exchange.getResponseBody().write(out);
            exchange.close();
        });
        server.start();
        endpoint = "http://127.0.0.1:" + server.getAddress().getPort();
    }

    @AfterEach
    void stop() {
        server.stop(0);
    }

    private static String sha256(String text) {
        try {
            return HexFormat.of().formatHex(
                    MessageDigest.getInstance("SHA-256").digest(text.getBytes(StandardCharsets.UTF_8)));
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }

    /** A stand-in for a real model: same shape, tiny payloads, digests computed from them. */
    private static OnnxModel testModel() {
        return new OnnxModel("tiny", "acme/tiny", "rev1", "onnx/model.onnx", "vocab.txt",
                4, Pooling.CLS, "q: ", true, 512,
                Map.of("onnx/model.onnx", sha256(ONNX_BODY), "vocab.txt", sha256(VOCAB_BODY)));
    }

    private ModelCache cache(Path root) {
        return new ModelCache(root, endpoint, false);
    }

    @Test
    void downloadsAndCachesEveryFile(@TempDir Path root) throws IOException {
        OnnxModel model = testModel();
        Path dir = cache(root).ensure(model);

        assertEquals(ONNX_BODY, Files.readString(dir.resolve("model.onnx")));
        assertEquals(VOCAB_BODY, Files.readString(dir.resolve("vocab.txt")));
        assertEquals(2, requests.get());
    }

    @Test
    void separatesReposAndRevisions(@TempDir Path root) {
        OnnxModel model = testModel();
        Path dir = cache(root).directoryFor(model);

        assertEquals("rev1", dir.getFileName().toString());
        assertEquals("acme_tiny", dir.getParent().getFileName().toString());
        assertTrue(dir.startsWith(root));
    }

    @Test
    void flattensNestedRepoPaths(@TempDir Path root) {
        OnnxModel model = testModel();
        // onnx/model.onnx lands beside vocab.txt rather than in an onnx/ subdirectory.
        assertEquals("model.onnx", cache(root).resolve(model, "onnx/model.onnx").getFileName().toString());
    }

    @Test
    void doesNotDownloadTwice(@TempDir Path root) {
        OnnxModel model = testModel();
        cache(root).ensure(model);
        int afterFirst = requests.get();

        cache(root).ensure(model); // a second, independent cache over the same root
        assertEquals(afterFirst, requests.get());
    }

    @Test
    void refusesAFileThatFailsItsChecksumAndCachesNothing(@TempDir Path root) {
        onnxBody = "tampered payload";
        OnnxModel model = testModel();
        ModelCache cache = cache(root);

        ModelException e = assertThrows(ModelException.class, () -> cache.ensure(model));

        assertTrue(e.getMessage().contains("Checksum mismatch"), e.getMessage());
        assertTrue(e.getMessage().contains(sha256(ONNX_BODY)), "names the expected digest");
        assertFalse(Files.exists(cache.resolve(model, "onnx/model.onnx")),
                "a rejected download must not be left behind");
    }

    @Test
    void leavesNoPartialFilesBehindAfterAFailure(@TempDir Path root) throws IOException {
        onnxBody = "tampered payload";
        OnnxModel model = testModel();
        ModelCache cache = cache(root);
        assertThrows(ModelException.class, () -> cache.ensure(model));

        Path dir = cache.directoryFor(model);
        try (var entries = Files.list(dir)) {
            List<String> leftovers = entries.map(p -> p.getFileName().toString())
                    .filter(name -> name.contains(".part"))
                    .toList();
            assertEquals(List.of(), leftovers);
        }
    }

    @Test
    void surfacesHttpErrors(@TempDir Path root) {
        errorStatus = 404;
        OnnxModel model = testModel();
        ModelCache cache = cache(root);

        ModelException e = assertThrows(ModelException.class, () -> cache.ensure(model));
        assertTrue(e.getMessage().contains("404"), e.getMessage());
    }

    @Test
    void offlineRefusesToDownload(@TempDir Path root) {
        OnnxModel model = testModel();
        ModelCache offline = new ModelCache(root, endpoint, true);

        ModelException e = assertThrows(ModelException.class, () -> offline.ensure(model));

        assertTrue(e.getMessage().contains("NEEDLE_OFFLINE"), e.getMessage());
        assertEquals(0, requests.get(), "offline must not touch the network");
    }

    @Test
    void offlineUsesAnAlreadyPopulatedCache(@TempDir Path root) throws IOException {
        OnnxModel model = testModel();
        cache(root).ensure(model);
        int afterWarmUp = requests.get();

        Path dir = new ModelCache(root, endpoint, true).ensure(model);

        assertEquals(ONNX_BODY, Files.readString(dir.resolve("model.onnx")));
        assertEquals(afterWarmUp, requests.get());
    }

    @Test
    void downloadsAgainWhenACachedFileNoLongerMatchesItsDigest(@TempDir Path root) throws IOException {
        OnnxModel model = testModel();
        Path dir = cache(root).ensure(model);
        int afterFirst = requests.get();
        Files.writeString(dir.resolve("model.onnx"), "corrupted on disk");

        cache(root).ensure(model);

        assertEquals(ONNX_BODY, Files.readString(dir.resolve("model.onnx")));
        assertEquals(afterFirst + 1, requests.get(), "only the bad file is fetched again");
    }

    @Test
    void offlineRefusesACachedFileThatFailsVerification(@TempDir Path root) throws IOException {
        OnnxModel model = testModel();
        Path dir = cache(root).ensure(model);
        int afterFirst = requests.get();
        Files.writeString(dir.resolve("model.onnx"), "corrupted on disk");
        ModelCache offline = new ModelCache(root, endpoint, true);

        ModelException e = assertThrows(ModelException.class, () -> offline.ensure(model));

        assertTrue(e.getMessage().contains("NEEDLE_OFFLINE"), e.getMessage());
        assertEquals(afterFirst, requests.get());
    }

    @Test
    void acceptsCorrectFilesCopiedInByHand(@TempDir Path root) throws IOException {
        OnnxModel model = testModel();
        ModelCache offline = new ModelCache(root, endpoint, true);
        Path dir = Files.createDirectories(offline.directoryFor(model));
        Files.writeString(dir.resolve("model.onnx"), ONNX_BODY);
        Files.writeString(dir.resolve("vocab.txt"), VOCAB_BODY);

        assertEquals(dir, offline.ensure(model)); // verified by digest, no marker needed
        assertEquals(0, requests.get());
    }

    @Test
    void downloadsFilesWithNoPinnedDigest(@TempDir Path root) throws IOException {
        // A caller-defined model may omit digests; the download must still work, just unverified.
        OnnxModel unpinned = new OnnxModel("tiny", "acme/tiny", "rev1", "onnx/model.onnx", "vocab.txt",
                4, Pooling.CLS, "q: ", true, 512, Map.of());
        Path dir = cache(root).ensure(unpinned);

        assertEquals(ONNX_BODY, Files.readString(dir.resolve("model.onnx")));
    }

    @Test
    void rootFallsBackToTheHomeDirectory() {
        assumeTrue(System.getenv("NEEDLE_CACHE_DIR") == null, "NEEDLE_CACHE_DIR overrides the default");
        ModelCache cache = new ModelCache(null, "https://example.invalid", true);
        // Only asserts the shape of the default, not that anything exists there.
        assertTrue(cache.root().endsWith(Path.of(".needle", "models")), cache.root().toString());
    }
}
