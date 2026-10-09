package dev.needle.onnx;

import java.util.ArrayList;
import java.util.List;

/**
 * Collapses a model's per-token output into one unit vector per text.
 *
 * <p>Separate from {@link OnnxEmbedder} so this arithmetic - the part most likely to be quietly wrong -
 * can be tested without loading a model.
 */
final class Pooler {

    private Pooler() {
    }

    /**
     * @param tokenVectors {@code [batch][tokens][hidden]}, the encoder's last hidden state
     * @param attentionMask {@code [batch][tokens]}, 0 where a row is padding
     * @param expectedDimensions the model's declared width, checked to catch a mismatched model early
     */
    static List<float[]> pool(float[][][] tokenVectors, long[][] attentionMask, Pooling pooling,
            int expectedDimensions, String modelId) {
        List<float[]> out = new ArrayList<>(tokenVectors.length);
        for (int row = 0; row < tokenVectors.length; row++) {
            float[][] tokens = tokenVectors[row];
            if (tokens.length == 0) {
                throw new ModelException("Model returned no token vectors for batch row " + row);
            }
            if (tokens[0].length != expectedDimensions) {
                throw new ModelException("Model produced " + tokens[0].length + "-dimensional vectors but "
                        + modelId + " is declared as " + expectedDimensions + "-dimensional");
            }
            out.add(normalize(switch (pooling) {
                case CLS -> tokens[0].clone();
                case MEAN -> mean(tokens, attentionMask[row]);
            }));
        }
        return out;
    }

    /** Mean over real tokens only; averaging in padding would shift vectors by batch composition. */
    private static float[] mean(float[][] tokens, long[] mask) {
        float[] sum = new float[tokens[0].length];
        int counted = 0;
        for (int t = 0; t < tokens.length; t++) {
            if (mask[t] == 0L) {
                continue;
            }
            counted++;
            for (int d = 0; d < sum.length; d++) {
                sum[d] += tokens[t][d];
            }
        }
        if (counted == 0) {
            throw new ModelException("Every token in a batch row was masked out; nothing to pool");
        }
        for (int d = 0; d < sum.length; d++) {
            sum[d] /= counted;
        }
        return sum;
    }

    /**
     * L2-normalises in place, so a dot product is the cosine similarity that Lucene's dot-product
     * vector comparison expects. An all-zero vector is left alone rather than producing NaNs.
     */
    private static float[] normalize(float[] vector) {
        double sumOfSquares = 0;
        for (float v : vector) {
            sumOfSquares += (double) v * v;
        }
        double norm = Math.sqrt(sumOfSquares);
        if (norm > 0) {
            for (int i = 0; i < vector.length; i++) {
                vector[i] = (float) (vector[i] / norm);
            }
        }
        return vector;
    }
}
