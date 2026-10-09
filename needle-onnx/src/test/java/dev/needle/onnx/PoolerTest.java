package dev.needle.onnx;

import static org.junit.jupiter.api.Assertions.assertAll;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import org.junit.jupiter.api.Test;

class PoolerTest {

    private static final double TOLERANCE = 1e-6;

    private static double norm(float[] v) {
        double sum = 0;
        for (float x : v) {
            sum += (double) x * x;
        }
        return Math.sqrt(sum);
    }

    @Test
    void clsPoolingTakesTheFirstTokenOnly() {
        float[][][] batch = {{
                {3f, 4f},   // [CLS]
                {99f, 99f}, // must be ignored
        }};
        long[][] mask = {{1, 1}};

        List<float[]> pooled = Pooler.pool(batch, mask, Pooling.CLS, 2, "m");

        // (3,4) has length 5, so the unit vector is (0.6, 0.8).
        assertAll(
                () -> assertEquals(0.6f, pooled.get(0)[0], TOLERANCE),
                () -> assertEquals(0.8f, pooled.get(0)[1], TOLERANCE));
    }

    @Test
    void meanPoolingAveragesTokens() {
        float[][][] batch = {{
                {1f, 0f},
                {0f, 1f},
        }};
        long[][] mask = {{1, 1}};

        float[] pooled = Pooler.pool(batch, mask, Pooling.MEAN, 2, "m").get(0);

        // Mean is (0.5, 0.5), which normalises to (0.7071, 0.7071).
        assertAll(
                () -> assertEquals(Math.sqrt(0.5), pooled[0], TOLERANCE),
                () -> assertEquals(Math.sqrt(0.5), pooled[1], TOLERANCE));
    }

    @Test
    void meanPoolingIgnoresPadding() {
        float[][][] padded = {{
                {1f, 0f},
                {0f, 1f},
                {50f, 50f}, // padding: must not move the result
        }};
        float[][][] unpadded = {{
                {1f, 0f},
                {0f, 1f},
        }};

        float[] withPadding = Pooler.pool(padded, new long[][] {{1, 1, 0}}, Pooling.MEAN, 2, "m").get(0);
        float[] without = Pooler.pool(unpadded, new long[][] {{1, 1}}, Pooling.MEAN, 2, "m").get(0);

        assertAll(
                () -> assertEquals(without[0], withPadding[0], TOLERANCE),
                () -> assertEquals(without[1], withPadding[1], TOLERANCE));
    }

    @Test
    void everyPooledVectorIsUnitLength() {
        float[][][] batch = {
                {{3f, 4f}},
                {{-2f, 0f}},
                {{0.001f, 0.002f}},
        };
        long[][] mask = {{1}, {1}, {1}};

        for (float[] vector : Pooler.pool(batch, mask, Pooling.CLS, 2, "m")) {
            assertEquals(1.0, norm(vector), 1e-5);
        }
    }

    @Test
    void poolsEveryRowOfABatch() {
        float[][][] batch = {{{1f, 0f}}, {{0f, 2f}}};
        long[][] mask = {{1}, {1}};

        List<float[]> pooled = Pooler.pool(batch, mask, Pooling.CLS, 2, "m");

        assertAll(
                () -> assertEquals(2, pooled.size()),
                () -> assertEquals(1f, pooled.get(0)[0], TOLERANCE),
                () -> assertEquals(1f, pooled.get(1)[1], TOLERANCE));
    }

    @Test
    void leavesAnAllZeroVectorAloneRatherThanProducingNaN() {
        float[][][] batch = {{{0f, 0f}}};

        float[] pooled = Pooler.pool(batch, new long[][] {{1}}, Pooling.CLS, 2, "m").get(0);

        assertAll(
                () -> assertEquals(0f, pooled[0]),
                () -> assertEquals(0f, pooled[1]));
    }

    @Test
    void doesNotMutateTheModelOutput() {
        float[][][] batch = {{{3f, 4f}}};

        Pooler.pool(batch, new long[][] {{1}}, Pooling.CLS, 2, "m");

        assertAll(
                () -> assertEquals(3f, batch[0][0][0], "CLS pooling must copy, not normalise in place"),
                () -> assertEquals(4f, batch[0][0][1]));
    }

    @Test
    void rejectsAWidthThatContradictsTheModel() {
        float[][][] batch = {{{1f, 2f, 3f}}};

        ModelException e = assertThrows(ModelException.class,
                () -> Pooler.pool(batch, new long[][] {{1}}, Pooling.CLS, 384, "bge-small-en-v1.5"));

        assertTrue(e.getMessage().contains("384"), e.getMessage());
        assertTrue(e.getMessage().contains("bge-small-en-v1.5"), e.getMessage());
    }

    @Test
    void rejectsARowWithNoTokens() {
        float[][][] batch = {new float[0][]};

        assertThrows(ModelException.class,
                () -> Pooler.pool(batch, new long[][] {{}}, Pooling.CLS, 2, "m"));
    }

    @Test
    void rejectsAFullyMaskedRowUnderMeanPooling() {
        float[][][] batch = {{{1f, 1f}}};

        assertThrows(ModelException.class,
                () -> Pooler.pool(batch, new long[][] {{0}}, Pooling.MEAN, 2, "m"));
    }
}
