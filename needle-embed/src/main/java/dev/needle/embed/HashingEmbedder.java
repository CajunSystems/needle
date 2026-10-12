package dev.needle.embed;

import dev.needle.api.spi.Embedder;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Offline, dependency-free feature-hashing embedder over word unigrams and bigrams.
 * It captures lexical overlap only - NOT meaning - so use it for tests, demos and
 * zero-setup trials, and switch to a real model for semantic quality.
 */
public final class HashingEmbedder implements Embedder {

    private static final Pattern TOKEN = Pattern.compile("[\\p{L}\\p{N}]+");

    private final int dimensions;

    public HashingEmbedder() {
        this(256);
    }

    public HashingEmbedder(int dimensions) {
        if (dimensions < 8) {
            throw new IllegalArgumentException("dimensions must be >= 8");
        }
        this.dimensions = dimensions;
    }

    @Override
    public int dimensions() {
        return dimensions;
    }

    @Override
    public String fingerprint() {
        // Bump the version if the tokenisation or hashing ever changes.
        return "hashing:v1:" + dimensions;
    }

    @Override
    public float[] embedQuery(String query) {
        return embed(query);
    }

    @Override
    public List<float[]> embedDocuments(List<String> texts) {
        return texts.stream().map(this::embed).toList();
    }

    private float[] embed(String text) {
        float[] v = new float[dimensions];
        String previous = null;
        Matcher m = TOKEN.matcher(text.toLowerCase(Locale.ROOT));
        while (m.find()) {
            String token = m.group();
            add(v, token);
            if (previous != null) {
                add(v, previous + ' ' + token);
            }
            previous = token;
        }
        double norm = 0;
        for (float x : v) {
            norm += x * x;
        }
        if (norm == 0) {
            v[0] = 1f; // Lucene's cosine similarity rejects zero vectors
            return v;
        }
        float inv = (float) (1.0 / Math.sqrt(norm));
        for (int i = 0; i < v.length; i++) {
            v[i] *= inv;
        }
        return v;
    }

    private void add(float[] v, String feature) {
        long h = fnv1a(feature);
        int bucket = (int) Long.remainderUnsigned(h, dimensions);
        v[bucket] += ((h >>> 63) == 0) ? 1f : -1f;
    }

    private static long fnv1a(String s) {
        long h = 0xcbf29ce484222325L;
        for (int i = 0; i < s.length(); i++) {
            h ^= s.charAt(i);
            h *= 0x100000001b3L;
        }
        // final avalanche so the sign bit is well mixed
        h ^= h >>> 33;
        h *= 0xff51afd7ed558ccdL;
        h ^= h >>> 33;
        return h;
    }
}
