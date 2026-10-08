package dev.needle.core;

import dev.needle.api.spi.Embedder;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** Test double: maps synonyms onto the same dimension, standing in for a real semantic model. */
final class ConceptEmbedder implements Embedder {

    private static final Map<String, Integer> CONCEPTS = Map.of(
            "car", 0, "automobile", 0, "vehicle", 0,
            "cat", 1, "kitten", 1, "feline", 1,
            "invoice", 2, "bill", 2, "receipt", 2);

    @Override
    public int dimensions() {
        return 4;
    }

    @Override
    public float[] embedQuery(String query) {
        float[] v = new float[4];
        v[3] = 0.01f; // keeps the vector non-zero for texts without known concepts
        for (String token : query.toLowerCase(Locale.ROOT).split("\\W+")) {
            Integer dim = CONCEPTS.get(token);
            if (dim != null) {
                v[dim] += 1f;
            }
        }
        return v;
    }

    @Override
    public List<float[]> embedDocuments(List<String> texts) {
        return texts.stream().map(this::embedQuery).toList();
    }
}
