package dev.needle.onnx;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Pattern;

/**
 * BERT WordPiece tokenizer in pure Java, equivalent to Hugging Face {@code BertTokenizer} for the
 * uncased English models Needle ships.
 *
 * <p>This is deliberately not a binding to the Rust {@code tokenizers} library: that would add a native
 * dependency whose platform coverage is narrower than ONNX Runtime's (no Intel macOS build since DJL
 * 0.29.0), for an algorithm that is a few hundred lines. {@code WordPieceTokenizerTest} pins the output
 * against token ids taken from the reference implementation.
 *
 * <p>Thread-safe and immutable once built.
 */
public final class WordPieceTokenizer {

    /** Longer "words" than this are emitted as {@code [UNK]} wholesale, as the reference does. */
    private static final int MAX_CHARS_PER_WORD = 100;

    private static final Pattern COMBINING_MARKS = Pattern.compile("\\p{Mn}+");
    private static final Pattern WHITESPACE = Pattern.compile("\\s+");

    private final Map<String, Integer> vocab;
    private final boolean lowercase;
    private final int clsId;
    private final int sepId;
    private final int padId;
    private final int unkId;

    private WordPieceTokenizer(Map<String, Integer> vocab, boolean lowercase) {
        this.vocab = vocab;
        this.lowercase = lowercase;
        this.clsId = require(vocab, "[CLS]");
        this.sepId = require(vocab, "[SEP]");
        this.padId = require(vocab, "[PAD]");
        this.unkId = require(vocab, "[UNK]");
    }

    private static int require(Map<String, Integer> vocab, String token) {
        Integer id = vocab.get(token);
        if (id == null) {
            throw new ModelException("vocab.txt is missing the special token " + token
                    + "; it does not look like a BERT WordPiece vocabulary");
        }
        return id;
    }

    /**
     * Reads a {@code vocab.txt} (one token per line, line number = token id).
     *
     * @param lowercase true for uncased models, which also strips accents, as the reference does
     */
    public static WordPieceTokenizer fromVocab(Path vocabTxt, boolean lowercase) {
        Map<String, Integer> vocab = new HashMap<>(32_768);
        try (var lines = Files.lines(vocabTxt, StandardCharsets.UTF_8)) {
            int[] id = {0};
            lines.forEach(line -> vocab.putIfAbsent(line, id[0]++));
        } catch (IOException e) {
            throw new UncheckedIOException("Cannot read vocabulary " + vocabTxt, e);
        }
        if (vocab.isEmpty()) {
            throw new ModelException("Empty vocabulary: " + vocabTxt);
        }
        return new WordPieceTokenizer(Map.copyOf(vocab), lowercase);
    }

    public int vocabSize() {
        return vocab.size();
    }

    /**
     * Encodes one text as {@code [CLS] tokens... [SEP]}, truncated so the result never exceeds
     * {@code maxTokens} (the model's position-embedding limit).
     */
    public int[] encode(String text, int maxTokens) {
        if (maxTokens < 2) {
            throw new IllegalArgumentException("maxTokens must leave room for [CLS] and [SEP]: " + maxTokens);
        }
        List<Integer> pieces = pieces(text);
        int body = Math.min(pieces.size(), maxTokens - 2);
        int[] ids = new int[body + 2];
        ids[0] = clsId;
        for (int i = 0; i < body; i++) {
            ids[i + 1] = pieces.get(i);
        }
        ids[ids.length - 1] = sepId;
        return ids;
    }

    /**
     * Encodes a batch into the rectangular {@code int64} tensors a BERT ONNX graph expects, padding every
     * row to the longest row in this batch (not to {@code maxTokens}, so short batches stay cheap) and
     * marking the padding in {@code attentionMask}.
     */
    public Batch encodeBatch(List<String> texts, int maxTokens) {
        if (texts.isEmpty()) {
            throw new IllegalArgumentException("Cannot encode an empty batch");
        }
        int[][] rows = new int[texts.size()][];
        for (int i = 0; i < texts.size(); i++) {
            rows[i] = encode(texts.get(i), maxTokens);
        }
        long[][][] tensors = pad(rows, null);
        return new Batch(tensors[0], tensors[1]);
    }

    /**
     * Encodes {@code [CLS] first [SEP] second [SEP]}, the input a cross-encoder scores, truncated to
     * {@code maxTokens} the way the reference's {@code longest_first} strategy does.
     */
    public Pair encodePair(String first, String second, int maxTokens) {
        return pair(pieces(first), pieces(second), maxTokens);
    }

    /**
     * Encodes one query against each of several passages, tokenizing the query only once, into padded
     * tensors whose {@code tokenTypeIds} mark the passage segment with 1.
     */
    public PairBatch encodePairBatch(String first, List<String> seconds, int maxTokens) {
        return encodePairBatch(tokenize(first), seconds, maxTokens);
    }

    /**
     * As {@link #encodePairBatch(String, List, int)}, with the first text already {@link #tokenize tokenized},
     * so a caller scoring one query in several batches tokenizes it once.
     */
    public PairBatch encodePairBatch(int[] first, List<String> seconds, int maxTokens) {
        if (seconds.isEmpty()) {
            throw new IllegalArgumentException("Cannot encode an empty batch");
        }
        List<Integer> query = new ArrayList<>(first.length);
        for (int id : first) {
            query.add(id);
        }
        int[][] rows = new int[seconds.size()][];
        int[] firstSegment = new int[seconds.size()];
        for (int i = 0; i < seconds.size(); i++) {
            Pair pair = pair(query, pieces(seconds.get(i)), maxTokens);
            rows[i] = pair.inputIds();
            firstSegment[i] = pair.firstSegmentLength();
        }
        long[][][] tensors = pad(rows, firstSegment);
        return new PairBatch(tensors[0], tensors[1], tensors[2]);
    }

    private Pair pair(List<Integer> a, List<Integer> b, int maxTokens) {
        if (maxTokens < 3) {
            throw new IllegalArgumentException("maxTokens must leave room for [CLS] and two [SEP]: " + maxTokens);
        }
        int budget = maxTokens - 3;
        int na = a.size();
        int nb = b.size();
        if (na + nb > budget) {
            // Hugging Face tokenizers' LongestFirst: keep the shorter side whole when the longer one can
            // absorb the cut, otherwise split the budget evenly (the odd token going to the second text).
            boolean swap = na > nb;
            int shorter = swap ? nb : na;
            int longer;
            if (shorter > budget) {
                longer = shorter;
            } else {
                longer = Math.max(shorter, budget - shorter);
            }
            if (shorter + longer > budget) {
                shorter = budget / 2;
                longer = shorter + budget % 2;
            }
            na = Math.min(na, swap ? longer : shorter);
            nb = Math.min(nb, swap ? shorter : longer);
        }
        int[] ids = new int[na + nb + 3];
        int i = 0;
        ids[i++] = clsId;
        for (int k = 0; k < na; k++) {
            ids[i++] = a.get(k);
        }
        ids[i++] = sepId;
        for (int k = 0; k < nb; k++) {
            ids[i++] = b.get(k);
        }
        ids[i] = sepId;
        return new Pair(ids, na + 2);
    }

    /**
     * Pads rows to the widest one. Returns ids, mask and, when {@code firstSegment} is given, token types
     * (0 for the first {@code firstSegment[r]} positions of row r, 1 for the rest of its real tokens).
     */
    private long[][][] pad(int[][] rows, int[] firstSegment) {
        int width = 0;
        for (int[] row : rows) {
            width = Math.max(width, row.length);
        }
        long[][] ids = new long[rows.length][width];
        long[][] mask = new long[rows.length][width];
        long[][] types = firstSegment == null ? null : new long[rows.length][width];
        for (int r = 0; r < rows.length; r++) {
            for (int c = 0; c < width; c++) {
                boolean real = c < rows[r].length;
                ids[r][c] = real ? rows[r][c] : padId;
                mask[r][c] = real ? 1L : 0L;
                if (types != null && real && c >= firstSegment[r]) {
                    types[r][c] = 1L;
                }
            }
        }
        return new long[][][] {ids, mask, types};
    }

    /** Token ids and the attention mask that goes with them. */
    public record Batch(long[][] inputIds, long[][] attentionMask) {

        public int size() {
            return inputIds.length;
        }

        public int width() {
            return inputIds.length == 0 ? 0 : inputIds[0].length;
        }
    }

    /**
     * One encoded text pair.
     *
     * @param firstSegmentLength {@code [CLS]}, the first text and its {@code [SEP]}: the positions whose
     *                           token type is 0
     */
    public record Pair(int[] inputIds, int firstSegmentLength) {

        public long[] tokenTypeIds() {
            long[] types = new long[inputIds.length];
            for (int i = firstSegmentLength; i < types.length; i++) {
                types[i] = 1L;
            }
            return types;
        }
    }

    /** Padded pair encodings: what a cross-encoder graph takes as input. */
    public record PairBatch(long[][] inputIds, long[][] attentionMask, long[][] tokenTypeIds) {

        public int size() {
            return inputIds.length;
        }
    }

    /** WordPiece ids of a text, without special tokens or truncation. */
    private List<Integer> pieces(String text) {
        return wordPiece(basicTokenize(text));
    }

    /** WordPiece ids of a text, without special tokens or truncation. */
    public int[] tokenize(String text) {
        return pieces(text).stream().mapToInt(Integer::intValue).toArray();
    }

    /**
     * Cleans control characters, optionally lowercases and strips accents, then splits on whitespace and
     * punctuation, isolating CJK characters so each becomes its own token.
     */
    private List<String> basicTokenize(String text) {
        StringBuilder cleaned = new StringBuilder(text.length());
        text.codePoints().forEach(cp -> {
            // Same order as the reference: drop control characters first (which in Java's view include
            // \t, \n and \r, so those must be exempt or words either side of a line break would merge),
            // then map every kind of whitespace to a plain space.
            if (cp == 0 || cp == 0xFFFD || isControl(cp)) {
                return;
            }
            if (isWhitespace(cp)) {
                cleaned.append(' ');
            } else if (isCjk(cp)) {
                cleaned.append(' ').appendCodePoint(cp).append(' ');
            } else {
                cleaned.appendCodePoint(cp);
            }
        });

        String normalized = cleaned.toString();
        if (lowercase) {
            normalized = COMBINING_MARKS
                    .matcher(Normalizer.normalize(normalized.toLowerCase(Locale.ROOT), Normalizer.Form.NFD))
                    .replaceAll("");
        }

        List<String> tokens = new ArrayList<>();
        for (String word : WHITESPACE.split(normalized.strip())) {
            if (!word.isEmpty()) {
                splitOnPunctuation(word, tokens);
            }
        }
        return tokens;
    }

    private static void splitOnPunctuation(String word, List<String> out) {
        StringBuilder current = new StringBuilder();
        for (int i = 0; i < word.length(); ) {
            int cp = word.codePointAt(i);
            if (isPunctuation(cp)) {
                if (current.length() > 0) {
                    out.add(current.toString());
                    current.setLength(0);
                }
                out.add(new String(Character.toChars(cp)));
            } else {
                current.appendCodePoint(cp);
            }
            i += Character.charCount(cp);
        }
        if (current.length() > 0) {
            out.add(current.toString());
        }
    }

    /** Greedy longest-match-first WordPiece; continuation pieces carry the {@code ##} prefix. */
    private List<Integer> wordPiece(List<String> words) {
        List<Integer> ids = new ArrayList<>(words.size() + 8);
        for (String word : words) {
            if (word.length() > MAX_CHARS_PER_WORD) {
                ids.add(unkId);
                continue;
            }
            int start = 0;
            List<Integer> pieces = new ArrayList<>(4);
            boolean matched = true;
            while (start < word.length()) {
                int end = word.length();
                Integer id = null;
                while (start < end) {
                    String piece = start == 0 ? word.substring(start, end) : "##" + word.substring(start, end);
                    id = vocab.get(piece);
                    if (id != null) {
                        break;
                    }
                    end--;
                }
                if (id == null) {
                    matched = false; // no prefix of the remainder is in the vocabulary
                    break;
                }
                pieces.add(id);
                start = end;
            }
            // The reference falls back to [UNK] for the whole word, not for the unmatched tail only.
            if (matched) {
                ids.addAll(pieces);
            } else {
                ids.add(unkId);
            }
        }
        return ids;
    }

    /** Any "other" category ({@code Cc Cf Cn Co Cs}) except tab, newline and carriage return. */
    private static boolean isControl(int cp) {
        if (cp == '\t' || cp == '\n' || cp == '\r') {
            return false;
        }
        return switch (Character.getType(cp)) {
            case Character.CONTROL, Character.FORMAT, Character.UNASSIGNED, Character.PRIVATE_USE,
                    Character.SURROGATE -> true;
            default -> false;
        };
    }

    /**
     * Unicode whitespace. {@code Character.isWhitespace} alone excludes the no-break spaces, which are
     * common in text extracted from HTML; {@code isSpaceChar} covers every {@code Zs Zl Zp} character.
     */
    private static boolean isWhitespace(int cp) {
        return Character.isWhitespace(cp) || Character.isSpaceChar(cp);
    }

    /** ASCII punctuation plus every Unicode punctuation category, matching the reference's definition. */
    private static boolean isPunctuation(int cp) {
        if ((cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) || (cp >= 91 && cp <= 96)
                || (cp >= 123 && cp <= 126)) {
            return true;
        }
        return switch (Character.getType(cp)) {
            case Character.CONNECTOR_PUNCTUATION, Character.DASH_PUNCTUATION, Character.START_PUNCTUATION,
                    Character.END_PUNCTUATION, Character.INITIAL_QUOTE_PUNCTUATION,
                    Character.FINAL_QUOTE_PUNCTUATION, Character.OTHER_PUNCTUATION -> true;
            default -> false;
        };
    }

    private static boolean isCjk(int cp) {
        return (cp >= 0x4E00 && cp <= 0x9FFF)
                || (cp >= 0x3400 && cp <= 0x4DBF)
                || (cp >= 0x20000 && cp <= 0x2A6DF)
                || (cp >= 0x2A700 && cp <= 0x2B73F)
                || (cp >= 0x2B740 && cp <= 0x2B81F)
                || (cp >= 0x2B820 && cp <= 0x2CEAF)
                || (cp >= 0xF900 && cp <= 0xFAFF)
                || (cp >= 0x2F800 && cp <= 0x2FA1F);
    }
}
