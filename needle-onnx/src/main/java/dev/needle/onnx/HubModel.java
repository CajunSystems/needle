package dev.needle.onnx;

import java.util.List;
import java.util.Map;

/**
 * Files of a model on the Hugging Face Hub, pinned to one commit: what {@link ModelCache} needs to fetch
 * and verify them, whatever the model is for.
 */
public interface HubModel {

    /** Repository, e.g. {@code BAAI/bge-small-en-v1.5}. */
    String repo();

    /** Commit hash, never a branch: weights must not change under an existing index or a pinned build. */
    String revision();

    /** Repo-relative paths of every file the model needs. */
    List<String> files();

    /** Repo-relative path to expected SHA-256; a file absent here is downloaded unverified. */
    Map<String, String> sha256();
}
