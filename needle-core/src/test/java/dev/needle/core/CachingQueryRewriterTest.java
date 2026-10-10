package dev.needle.core;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

import dev.needle.api.spi.QueryRewriter;
import dev.needle.core.rewrite.CachingQueryRewriter;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;

class CachingQueryRewriterTest {

    @Test
    void concurrentIdenticalQueriesShareOneCall() throws Exception {
        AtomicInteger calls = new AtomicInteger();
        CountDownLatch release = new CountDownLatch(1);
        QueryRewriter slow = (q, answer) -> {
            calls.incrementAndGet();
            try {
                release.await(5, TimeUnit.SECONDS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            return new QueryRewriter.Rewrite(List.of(q + "!"), null);
        };
        CachingQueryRewriter cached = new CachingQueryRewriter(slow, 10);
        ExecutorService pool = Executors.newFixedThreadPool(3);
        try {
            List<Future<QueryRewriter.Rewrite>> results = List.of(
                    pool.submit(() -> cached.rewrite("q", true)),
                    pool.submit(() -> cached.rewrite("q", true)),
                    pool.submit(() -> cached.rewrite("q", true)));
            Thread.sleep(200); // all three are now waiting: one in the delegate, two on its result
            release.countDown();
            for (Future<QueryRewriter.Rewrite> f : results) {
                assertEquals(List.of("q!"), f.get(5, TimeUnit.SECONDS).queries());
            }
        } finally {
            pool.shutdownNow();
        }
        assertEquals(1, calls.get());
        cached.rewrite("q", false);
        assertEquals(2, calls.get(), "with and without an answer are different requests");
    }

    @Test
    void failuresAreNotCached() {
        AtomicInteger calls = new AtomicInteger();
        QueryRewriter flaky = (q, answer) -> {
            if (calls.incrementAndGet() == 1) {
                throw new IllegalStateException("down");
            }
            return QueryRewriter.Rewrite.NONE;
        };
        CachingQueryRewriter cached = new CachingQueryRewriter(flaky, 10);
        assertThrows(IllegalStateException.class, () -> cached.rewrite("q", true));
        assertSame(QueryRewriter.Rewrite.NONE, cached.rewrite("q", true));
        assertSame(QueryRewriter.Rewrite.NONE, cached.rewrite("q", true));
        assertEquals(2, calls.get());
    }
}
