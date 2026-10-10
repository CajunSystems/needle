package dev.needle.onnx;

import static org.junit.jupiter.api.Assertions.assertAll;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;

/**
 * End-to-end inference against the real model.
 *
 * <p>Skipped unless the model is already in the cache, because downloading ~127 MB is not something a
 * test run should do behind the user's back. Populate it once with {@code needle index --embedder onnx}
 * (or any other run that uses it) and these tests start running; set {@code NEEDLE_ONNX_TEST=download}
 * to let the test fetch it itself.
 */
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
class OnnxEmbedderTest {

    private static final OnnxModel MODEL = OnnxModel.BGE_SMALL_EN_V15;

    private OnnxEmbedder embedder;

    @BeforeAll
    void load() {
        ModelCache cache = new ModelCache();
        boolean cached = MODEL.files().stream()
                .allMatch(file -> Files.isRegularFile(cache.resolve(MODEL, file)));
        assumeTrue(cached || "download".equals(System.getenv("NEEDLE_ONNX_TEST")),
                () -> "model not cached under " + cache.directoryFor(MODEL)
                        + "; run once with --embedder onnx, or set NEEDLE_ONNX_TEST=download");
        embedder = OnnxEmbedder.builder().model(MODEL).build();
    }

    @AfterAll
    void release() {
        if (embedder != null) {
            embedder.close();
        }
    }

    private static double cosine(float[] a, float[] b) {
        double dot = 0;
        for (int i = 0; i < a.length; i++) {
            dot += (double) a[i] * b[i];
        }
        return dot;
    }

    private static double length(float[] v) {
        return Math.sqrt(cosine(v, v));
    }

    @Test
    void fingerprintCoversEverySettingThatChangesTheVectors() {
        assertEquals("onnx:bge-small-en-v1.5@" + MODEL.revision() + ":cls:lower=true:q="
                + MODEL.queryPrefix() + ":max=" + MODEL.maxTokens(), embedder.fingerprint());
        try (OnnxEmbedder shorter = OnnxEmbedder.builder().model(MODEL).maxTokens(128).build()) {
            assertNotEquals(embedder.fingerprint(), shorter.fingerprint(), "a lower token limit truncates documents");
        }
    }

    @Test
    void reportsTheModelsDimensions() {
        assertEquals(384, embedder.dimensions());
    }

    @Test
    void embedsAQueryAsAUnitVectorOfThatWidth() {
        float[] vector = embedder.embedQuery("how do I rotate API keys");

        assertAll(
                () -> assertEquals(384, vector.length),
                () -> assertEquals(1.0, length(vector), 1e-4));
    }

    @Test
    void ranksAParaphraseAboveAnUnrelatedPassage() {
        // The whole point of a semantic embedder: no term overlap with the query, yet it must win.
        float[] query = embedder.embedQuery("how do I rotate API keys");
        float[] paraphrase = embedder.embedDocuments(
                List.of("To change your credentials, generate a new token and revoke the old one.")).get(0);
        float[] unrelated = embedder.embedDocuments(
                List.of("The cafeteria serves lunch between 12 and 2pm.")).get(0);

        assertTrue(cosine(query, paraphrase) > cosine(query, unrelated),
                "paraphrase " + cosine(query, paraphrase) + " should beat unrelated " + cosine(query, unrelated));
    }

    @Test
    void appliesTheQueryPrefixOnlyToQueries() {
        String text = "rotate api keys";

        float[] asQuery = embedder.embedQuery(text);
        float[] asDocument = embedder.embedDocuments(List.of(text)).get(0);

        assertTrue(cosine(asQuery, asDocument) < 0.9999,
                "identical text embedded as a query and as a document must differ, or the asymmetric "
                        + "prefix is not being applied");
    }

    /**
     * Batching pads rows to the longest row and masks the padding. If the mask were wrong, a text's
     * vector would depend on what it was batched with - so batched and single results must agree.
     */
    @Test
    void batchingDoesNotChangeAnyVector() {
        List<String> texts = List.of(
                "short",
                "a considerably longer passage about key rotation, signing secrets and redeployment",
                "medium length sentence here");

        List<float[]> batched = embedder.embedDocuments(texts);

        for (int i = 0; i < texts.size(); i++) {
            float[] alone = embedder.embedDocuments(List.of(texts.get(i))).get(0);
            assertEquals(1.0, cosine(batched.get(i), alone), 1e-4,
                    "batched vector differs from the single-text vector for: " + texts.get(i));
        }
    }

    @Test
    void embedsAsManyVectorsAsTexts() {
        List<String> texts = List.of("one", "two", "three", "four", "five");

        assertEquals(texts.size(), embedder.embedDocuments(texts).size());
    }

    @Test
    void embedsAnEmptyListWithoutCallingTheModel() {
        assertEquals(List.of(), embedder.embedDocuments(List.of()));
    }

    @Test
    void truncatesTextLongerThanTheModelsPositionLimit() {
        String tooLong = "key rotation ".repeat(400); // far beyond 512 tokens

        float[] vector = embedder.embedQuery(tooLong);

        assertEquals(1.0, length(vector), 1e-4);
    }

    @Test
    void embedsBlankTextWithoutFailing() {
        assertEquals(384, embedder.embedQuery("").length);
    }

    @Test
    void loadsFromAnExplicitDirectoryWithoutTouchingTheCache() {
        Path dir = new ModelCache().directoryFor(MODEL);

        try (OnnxEmbedder local = OnnxEmbedder.builder().model(MODEL).modelDir(dir).build()) {
            assertEquals(384, local.embedQuery("local load").length);
        }
    }

    @Test
    void rejectsADirectoryWithoutTheModelFiles(@org.junit.jupiter.api.io.TempDir Path empty) {
        ModelException e = assertThrows(ModelException.class,
                () -> OnnxEmbedder.builder().model(MODEL).modelDir(empty).build());

        assertTrue(e.getMessage().contains("model.onnx"), e.getMessage());
    }

    @Test
    void refusesBothACacheAndADirectory() {
        OnnxEmbedder.Builder builder = OnnxEmbedder.builder()
                .modelDir(Path.of("somewhere"))
                .cache(new ModelCache());

        assertThrows(IllegalArgumentException.class, builder::build);
    }

    @Test
    void rejectsAnUnknownModelId() {
        assertThrows(IllegalArgumentException.class, () -> OnnxEmbedder.builder().model("no-such-model"));
    }
}
