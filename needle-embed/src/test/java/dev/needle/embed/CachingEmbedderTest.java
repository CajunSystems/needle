package dev.needle.embed;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;

import dev.needle.api.spi.Embedder;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;

class CachingEmbedderTest {

    private final AtomicInteger queryCalls = new AtomicInteger();
    private final AtomicInteger docCalls = new AtomicInteger();
    private final Embedder counting = new Embedder() {
        public int dimensions() { return 2; }
        public float[] embedQuery(String q) { queryCalls.incrementAndGet(); return new float[] {q.length(), 1}; }
        public List<float[]> embedDocuments(List<String> t) { docCalls.incrementAndGet(); return t.stream().map(this::embedQuery).toList(); }
    };

    @Test
    void repeatedQueriesHitTheDelegateOnceAndReturnCopies() {
        CachingEmbedder cached = new CachingEmbedder(counting, 10);
        float[] first = cached.embedQuery("abc");
        first[0] = 99; // mutating the returned array must not corrupt the cache
        float[] second = cached.embedQuery("abc");

        assertEquals(1, queryCalls.get());
        assertArrayEquals(new float[] {3, 1}, second);
        assertNotSame(first, second);
        assertEquals(2, cached.dimensions());
    }

    @Test
    void evictsLeastRecentlyUsedAndDoesNotCacheDocuments() {
        CachingEmbedder cached = new CachingEmbedder(counting, 2);
        cached.embedQuery("a");
        cached.embedQuery("b");
        cached.embedQuery("a"); // a is now most recent
        cached.embedQuery("c"); // evicts b
        int before = queryCalls.get();
        cached.embedQuery("a");
        assertEquals(before, queryCalls.get(), "a should still be cached");
        cached.embedQuery("b");
        assertEquals(before + 1, queryCalls.get(), "b was evicted");

        cached.embedDocuments(List.of("x"));
        cached.embedDocuments(List.of("x"));
        assertEquals(2, docCalls.get());
    }
}
