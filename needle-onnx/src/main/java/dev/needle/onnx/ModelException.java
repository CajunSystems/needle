package dev.needle.onnx;

/** A model could not be fetched, verified, loaded or run. */
public class ModelException extends RuntimeException {

    public ModelException(String message) {
        super(message);
    }

    public ModelException(String message, Throwable cause) {
        super(message, cause);
    }
}
