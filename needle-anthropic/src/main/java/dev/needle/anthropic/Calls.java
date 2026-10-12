package dev.needle.anthropic;

import com.anthropic.client.AnthropicClient;
import com.anthropic.client.okhttp.AnthropicOkHttpClient;
import com.anthropic.core.JsonValue;
import com.anthropic.errors.AnthropicInvalidDataException;
import com.anthropic.errors.AnthropicIoException;
import com.anthropic.errors.AnthropicServiceException;
import com.anthropic.errors.NoCredentialsException;
import com.anthropic.errors.PermissionDeniedException;
import com.anthropic.errors.RateLimitException;
import com.anthropic.errors.UnauthorizedException;
import com.anthropic.models.beta.messages.BetaStopReason;
import com.anthropic.models.beta.messages.MessageCreateParams;
import com.anthropic.models.beta.messages.StructuredMessage;
import com.anthropic.models.beta.messages.StructuredMessageCreateParams;
import java.time.Duration;
import java.util.Objects;
import java.util.Set;
import java.util.function.BiFunction;

/** What the Claude-backed stages share: the client, server-side fallbacks, and turning failures into messages. */
final class Calls {

    /** Models that accept the server-side {@code fallbacks: "default"} parameter. */
    private static final Set<String> FALLBACK_MODELS =
            Set.of("claude-opus-5-5", "claude-opus-5", "claude-fable-5-1", "claude-sonnet-5-5");
    private static final String FALLBACK_BETA = "server-side-fallback-2026-07-01";

    private Calls() {}

    static AnthropicClient client(String apiKey, String baseUrl, Duration timeout, int maxRetries) {
        AnthropicOkHttpClient.Builder client = AnthropicOkHttpClient.builder().fromEnv()
                .timeout(timeout).maxRetries(maxRetries);
        if (apiKey != null) {
            client.apiKey(apiKey);
        }
        if (baseUrl != null) {
            client.baseUrl(baseUrl);
        }
        return client.build();
    }

    /** If a safety classifier declines the request, the API re-runs it on a suitable model instead. */
    static void allowFallbacks(MessageCreateParams.Builder params, String model) {
        if (FALLBACK_MODELS.contains(model)) {
            params.addBeta(FALLBACK_BETA).putAdditionalBodyProperty("fallbacks", JsonValue.from("default"));
        }
    }

    /**
     * Sends the request and returns the structured output, or null when the model refused or was cut off.
     *
     * @param what    the stage, for messages, e.g. "query rewriting"
     * @param failure builds the exception thrown for API and network failures
     */
    static <T> T create(AnthropicClient client, StructuredMessageCreateParams<T> request, boolean keyConfigured,
            String what, BiFunction<String, Throwable, RuntimeException> failure) {
        StructuredMessage<T> response;
        try {
            response = client.beta().messages().create(request);
        } catch (NoCredentialsException e) {
            throw failure.apply("no Anthropic API key: set ANTHROPIC_API_KEY", e);
        } catch (UnauthorizedException | PermissionDeniedException e) {
            throw failure.apply(keyConfigured
                    ? "the Anthropic API rejected the API key (HTTP " + e.statusCode() + ")"
                    : "no Anthropic API key: set ANTHROPIC_API_KEY (HTTP " + e.statusCode() + ")", e);
        } catch (RateLimitException e) {
            throw failure.apply("rate limited by the Anthropic API, even after retries", e);
        } catch (AnthropicServiceException e) {
            throw failure.apply(what + " failed: HTTP " + e.statusCode() + ": " + e.getMessage(), e);
        } catch (AnthropicIoException e) {
            throw failure.apply("could not reach the Anthropic API: " + e.getMessage(), e);
        } catch (AnthropicInvalidDataException e) {
            throw unexpected(e, failure);
        }
        if (!BetaStopReason.END_TURN.equals(response.stopReason().orElse(null))) {
            return null;
        }
        try {
            return response.content().stream()
                    .flatMap(block -> block.text().stream())
                    .map(text -> text.text())
                    .filter(Objects::nonNull)
                    .findFirst()
                    .orElse(null);
        } catch (AnthropicInvalidDataException e) {
            // Structured output makes this near impossible from the API itself; a proxy can still do it.
            throw unexpected(e, failure);
        }
    }

    private static RuntimeException unexpected(AnthropicInvalidDataException e,
            BiFunction<String, Throwable, RuntimeException> failure) {
        return failure.apply("unexpected response from the Anthropic API: " + e.getMessage(), e);
    }

    /** XML-escapes text placed between tags in a prompt, so it cannot close them. */
    static String escape(String text) {
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;");
    }
}
