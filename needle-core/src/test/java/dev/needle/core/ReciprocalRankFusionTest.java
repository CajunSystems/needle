package dev.needle.core;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import dev.needle.api.model.Chunk;
import dev.needle.api.model.Hit;
import dev.needle.core.fusion.ReciprocalRankFusion;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class ReciprocalRankFusionTest {

    private static Hit hit(String id) {
        return new Hit(new Chunk(id, id, 0, id, Map.of()), 1.0, Map.of());
    }

    @Test
    void agreementBeatsASingleTopRank() {
        Map<String, List<Hit>> lists = new LinkedHashMap<>();
        lists.put("lexical", List.of(hit("a"), hit("b"), hit("c")));
        lists.put("semantic", List.of(hit("c"), hit("b"), hit("d")));

        List<Hit> fused = new ReciprocalRankFusion().fuse(lists, 10);

        // c: 1/63 + 1/61, b: 1/62 + 1/62, a: 1/61 (one list only), d: 1/63 (one list only)
        assertEquals(List.of("c", "b", "a", "d"), fused.stream().map(h -> h.chunk().id()).toList());
        assertEquals(1.0 / 63 + 1.0 / 61, fused.get(0).score(), 1e-12);
        assertEquals(Map.of("lexical", 3, "semantic", 1), fused.get(0).stageRanks());
    }

    @Test
    void honoursWeightsAndLimit() {
        Map<String, List<Hit>> lists = new LinkedHashMap<>();
        lists.put("lexical", List.of(hit("a")));
        lists.put("semantic", List.of(hit("b")));

        List<Hit> fused = new ReciprocalRankFusion(60, Map.of("semantic", 2.0)).fuse(lists, 1);

        assertEquals(1, fused.size());
        assertEquals("b", fused.get(0).chunk().id());
    }

    @Test
    void rejectsInvalidK() {
        assertThrows(IllegalArgumentException.class, () -> new ReciprocalRankFusion(0, Map.of()));
    }
}
