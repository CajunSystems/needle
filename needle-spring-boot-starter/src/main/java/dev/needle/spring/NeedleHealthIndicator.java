package dev.needle.spring;

import dev.needle.core.Needle;
import org.springframework.boot.health.contributor.AbstractHealthIndicator;
import org.springframework.boot.health.contributor.Health;

/** Reports the index as up when it can be read, with its size and capabilities. */
public class NeedleHealthIndicator extends AbstractHealthIndicator {

    private final Needle needle;

    public NeedleHealthIndicator(Needle needle) {
        this.needle = needle;
    }

    @Override
    protected void doHealthCheck(Health.Builder builder) {
        builder.up()
                .withDetail("documents", needle.documentIds().size())
                .withDetail("chunks", needle.chunkCount())
                .withDetail("semantic", needle.semanticSearchAvailable())
                .withDetail("links", needle.hasLinkData());
    }
}
