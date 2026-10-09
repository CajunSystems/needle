package dev.needle.onnx;

/**
 * How per-token vectors are collapsed into one vector per text. This must match how the model was
 * trained - using mean pooling on a CLS-pooled model silently degrades quality rather than failing -
 * so it is a property of {@link OnnxModel}, not a user-facing knob.
 */
public enum Pooling {

    /** The first token's vector. Used by the bge family. */
    CLS,

    /** The mean of the non-padding token vectors. Used by all-MiniLM and the e5 family. */
    MEAN
}
