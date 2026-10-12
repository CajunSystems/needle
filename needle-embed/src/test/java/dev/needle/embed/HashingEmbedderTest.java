package dev.needle.embed;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

class HashingEmbedderTest {

    private final HashingEmbedder embedder = new HashingEmbedder(256);

    private static double dot(float[] a, float[] b) {
        double s = 0;
        for (int i = 0; i < a.length; i++) {
            s += a[i] * b[i];
        }
        return s;
    }

    @Test
    void deterministicAndUnitLength() {
        float[] a = embedder.embedQuery("The quick brown fox");
        assertArrayEquals(a, embedder.embedQuery("the QUICK brown fox"));
        assertEquals(1.0, dot(a, a), 1e-5);
    }

    @Test
    void overlappingTextIsCloserThanUnrelatedText() {
        float[] q = embedder.embedQuery("quick brown fox");
        float[] near = embedder.embedQuery("a quick brown fox jumps");
        float[] far = embedder.embedQuery("quarterly revenue forecast");
        assertTrue(dot(q, near) > dot(q, far) + 0.3);
    }

    @Test
    void emptyTextStillProducesAValidVector() {
        float[] v = embedder.embedQuery("");
        assertEquals(1.0, dot(v, v), 1e-6);
    }

    @Test
    void fingerprintNamesTheSchemeAndSize() {
        org.junit.jupiter.api.Assertions.assertEquals("hashing:v1:256", new HashingEmbedder().fingerprint());
        org.junit.jupiter.api.Assertions.assertEquals("hashing:v1:64", new HashingEmbedder(64).fingerprint());
        org.junit.jupiter.api.Assertions.assertEquals("hashing:v1:64",
                new CachingEmbedder(new HashingEmbedder(64), 10).fingerprint());
    }
}
