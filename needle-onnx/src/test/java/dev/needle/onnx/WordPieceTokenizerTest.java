package dev.needle.onnx;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

class WordPieceTokenizerTest {

    /**
     * A hand-written vocabulary, so the expectations below can be checked by eye instead of trusting the
     * real 30k one. Line numbers are token ids.
     */
    private static final List<String> TOY_VOCAB = List.of(
            "[PAD]",    // 0
            "[UNK]",    // 1
            "[CLS]",    // 2
            "[SEP]",    // 3
            "play",     // 4
            "##ing",    // 5
            "##ed",     // 6
            "pl",       // 7
            "##ay",     // 8
            "the",      // 9
            "!",        // 10
            "cafe",     // 11
            "検");  // 12

    private static Path toyVocab(Path dir) throws IOException {
        Path file = dir.resolve("vocab.txt");
        Files.write(file, TOY_VOCAB, StandardCharsets.UTF_8);
        return file;
    }

    private static WordPieceTokenizer toy(Path dir) throws IOException {
        return WordPieceTokenizer.fromVocab(toyVocab(dir), true);
    }

    // ---- algorithm, against the toy vocabulary ----

    @Test
    void wrapsTokensInClsAndSep(@TempDir Path dir) throws IOException {
        assertArrayEquals(new int[] {2, 4, 3}, toy(dir).encode("play", 512));
    }

    @Test
    void prefersTheLongestMatchingPiece(@TempDir Path dir) throws IOException {
        // "playing" could be pl+##ay+##ing, but greedy longest-match-first takes "play" first.
        assertArrayEquals(new int[] {2, 4, 5, 3}, toy(dir).encode("playing", 512));
    }

    @Test
    void fallsBackToContinuationPieces(@TempDir Path dir) throws IOException {
        assertArrayEquals(new int[] {2, 4, 6, 3}, toy(dir).encode("played", 512));
    }

    @Test
    void replacesTheWholeWordWhenAnyPieceIsMissing(@TempDir Path dir) throws IOException {
        // "player" starts with the known "play" but "##r" is absent, so the reference emits one [UNK]
        // for the entire word rather than keeping the matched prefix.
        assertArrayEquals(new int[] {2, 1, 3}, toy(dir).encode("player", 512));
    }

    @Test
    void lowercasesAndStripsAccents(@TempDir Path dir) throws IOException {
        assertArrayEquals(new int[] {2, 11, 3}, toy(dir).encode("CAFÉ", 512));
    }

    @Test
    void splitsPunctuationIntoItsOwnToken(@TempDir Path dir) throws IOException {
        assertArrayEquals(new int[] {2, 4, 10, 3}, toy(dir).encode("play!", 512));
    }

    @Test
    void isolatesCjkCharacters(@TempDir Path dir) throws IOException {
        // No whitespace around the CJK character, yet it must become its own token.
        assertArrayEquals(new int[] {2, 12, 4, 3}, toy(dir).encode("検play", 512));
    }

    @Test
    void emitsUnkForAbsurdlyLongWords(@TempDir Path dir) throws IOException {
        assertArrayEquals(new int[] {2, 1, 3}, toy(dir).encode("play".repeat(40), 512));
    }

    @Test
    void truncatesToMaxTokensKeepingSep(@TempDir Path dir) throws IOException {
        int[] ids = toy(dir).encode("play play play play", 4);
        assertEquals(4, ids.length);
        assertArrayEquals(new int[] {2, 4, 4, 3}, ids);
    }

    @Test
    void rejectsMaxTokensWithNoRoomForSpecialTokens(@TempDir Path dir) throws IOException {
        WordPieceTokenizer tokenizer = toy(dir);
        assertThrows(IllegalArgumentException.class, () -> tokenizer.encode("play", 1));
    }

    @Test
    void encodesEmptyTextAsClsSep(@TempDir Path dir) throws IOException {
        assertArrayEquals(new int[] {2, 3}, toy(dir).encode("   ", 512));
    }

    // ---- batching ----

    @Test
    void padsBatchToItsLongestRowAndMasksThePadding(@TempDir Path dir) throws IOException {
        WordPieceTokenizer.Batch batch = toy(dir).encodeBatch(List.of("play", "playing"), 512);

        assertEquals(2, batch.size());
        assertEquals(4, batch.width()); // widest row: [CLS] play ##ing [SEP]
        assertArrayEquals(new long[] {2, 4, 3, 0}, batch.inputIds()[0]);
        assertArrayEquals(new long[] {2, 4, 5, 3}, batch.inputIds()[1]);
        assertArrayEquals(new long[] {1, 1, 1, 0}, batch.attentionMask()[0]);
        assertArrayEquals(new long[] {1, 1, 1, 1}, batch.attentionMask()[1]);
    }

    @Test
    void rejectsAnEmptyBatch(@TempDir Path dir) throws IOException {
        WordPieceTokenizer tokenizer = toy(dir);
        assertThrows(IllegalArgumentException.class, () -> tokenizer.encodeBatch(List.of(), 512));
    }

    // ---- sentence pairs ----

    @Test
    void encodesAPairWithTwoSeparatorsAndSegmentIds(@TempDir Path dir) throws IOException {
        WordPieceTokenizer.Pair pair = toy(dir).encodePair("the", "playing", 512);

        assertArrayEquals(new int[] {2, 9, 3, 4, 5, 3}, pair.inputIds());
        assertArrayEquals(new long[] {0, 0, 0, 1, 1, 1}, pair.tokenTypeIds());
    }

    @Test
    void padsAPairBatchWithTypeZeroUnderThePadding(@TempDir Path dir) throws IOException {
        WordPieceTokenizer.PairBatch batch = toy(dir).encodePairBatch("the", List.of("play", "playing"), 512);

        assertArrayEquals(new long[] {2, 9, 3, 4, 3, 0}, batch.inputIds()[0]);
        assertArrayEquals(new long[] {1, 1, 1, 1, 1, 0}, batch.attentionMask()[0]);
        assertArrayEquals(new long[] {0, 0, 0, 1, 1, 0}, batch.tokenTypeIds()[0]);
        assertArrayEquals(new long[] {0, 0, 0, 1, 1, 1}, batch.tokenTypeIds()[1]);
    }

    @Test
    void aPreTokenizedQueryEncodesLikeTheText(@TempDir Path dir) throws IOException {
        WordPieceTokenizer tokenizer = toy(dir);
        WordPieceTokenizer.PairBatch fromText = tokenizer.encodePairBatch("the playing", List.of("play"), 512);
        WordPieceTokenizer.PairBatch fromIds =
                tokenizer.encodePairBatch(tokenizer.tokenize("the playing"), List.of("play"), 512);

        assertArrayEquals(fromText.inputIds()[0], fromIds.inputIds()[0]);
        assertArrayEquals(fromText.tokenTypeIds()[0], fromIds.tokenTypeIds()[0]);
        assertArrayEquals(new int[] {9, 4, 5}, tokenizer.tokenize("the playing"));
    }

    @Test
    void rejectsMaxTokensWithNoRoomForPairSpecialTokens(@TempDir Path dir) throws IOException {
        WordPieceTokenizer tokenizer = toy(dir);
        assertThrows(IllegalArgumentException.class, () -> tokenizer.encodePair("play", "play", 2));
    }

    /**
     * Produced by Hugging Face {@code tokenizers} 0.22.2 from the {@code tokenizer.json} of
     * cross-encoder/ms-marco-MiniLM-L6-v2 at the revision {@link OnnxRerankerModel#MS_MARCO_MINILM_L6_V2}
     * pins (its vocabulary is identical to bge-small's), with {@code longest_first} truncation at the
     * given length. Small lengths exercise every branch of that strategy.
     */
    static Stream<PairParity> pairParityCases() {
        return Stream.of(
            // Both long: the budget of 9 is split 4/5, so even the short query is cut.
            new PairParity(12, "how do I rotate API keys",
                    "Rotate keys every ninety days using the admin console and revoke old ones",
                    new int[] {101, 2129, 2079, 1045, 24357, 102, 24357, 6309, 2296, 13568, 2420, 102}, 6),
            // Second text short: kept whole, the first absorbs the cut.
            new PairParity(12, "a b c d e f g h i j", "x y",
                    new int[] {101, 1037, 1038, 1039, 1040, 1041, 1042, 1043, 102, 1060, 1061, 102}, 9),
            // Both over the budget, equal length: even split.
            new PairParity(11, "a b c d e f g h i j", "q r s t u v w x y z",
                    new int[] {101, 1037, 1038, 1039, 1040, 102, 1053, 1054, 1055, 1056, 102}, 6),
            // Odd budget: the extra token goes to the second text.
            new PairParity(10, "one two three four five six seven eight nine",
                    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda",
                    new int[] {101, 2028, 2048, 2093, 102, 6541, 8247, 13091, 7160, 102}, 5),
            // No truncation needed.
            new PairParity(512, "how do I rotate API keys",
                    "To rotate an API key, create a new key in the admin console, deploy it, then revoke the old key.",
                    new int[] {101, 2129, 2079, 1045, 24357, 17928, 6309, 102, 2000, 24357, 2019, 17928, 3145, 1010,
                            3443, 1037, 2047, 3145, 1999, 1996, 4748, 10020, 10122, 1010, 21296, 2009, 1010, 2059,
                            7065, 11045, 1996, 2214, 3145, 1012, 102}, 8));
    }

    record PairParity(int maxTokens, String first, String second, int[] expectedIds, int firstSegmentLength) {
        @Override
        public String toString() {
            return maxTokens + ": " + first;
        }
    }

    @ParameterizedTest
    @MethodSource("pairParityCases")
    void encodesPairsLikeTheReferenceTokenizer(PairParity testCase) {
        WordPieceTokenizer.Pair pair =
                realTokenizer().encodePair(testCase.first(), testCase.second(), testCase.maxTokens());

        assertArrayEquals(testCase.expectedIds(), pair.inputIds());
        assertEquals(testCase.firstSegmentLength(), pair.firstSegmentLength());
    }

    // ---- vocabulary loading ----

    @Test
    void rejectsAVocabularyWithoutSpecialTokens(@TempDir Path dir) throws IOException {
        Path file = dir.resolve("vocab.txt");
        Files.write(file, List.of("play", "##ing"), StandardCharsets.UTF_8);
        ModelException e = assertThrows(ModelException.class, () -> WordPieceTokenizer.fromVocab(file, true));
        assertTrue(e.getMessage().contains("[CLS]"), e.getMessage());
    }

    @Test
    void rejectsAnEmptyVocabulary(@TempDir Path dir) throws IOException {
        Path file = dir.resolve("vocab.txt");
        Files.write(file, List.of(), StandardCharsets.UTF_8);
        assertThrows(ModelException.class, () -> WordPieceTokenizer.fromVocab(file, true));
    }

    @Test
    void reportsAMissingVocabularyFile(@TempDir Path dir) {
        Path missing = dir.resolve("absent.txt");
        assertThrows(UncheckedIOException.class, () -> WordPieceTokenizer.fromVocab(missing, true));
    }

    // ---- parity with the reference implementation ----

    /**
     * Expected ids were produced by Hugging Face {@code tokenizers} 0.22.2 from the {@code tokenizer.json}
     * of BAAI/bge-small-en-v1.5 at the revision {@link OnnxModel#BGE_SMALL_EN_V15} pins, against the
     * vocabulary vendored in {@code src/test/resources/vocab}. They are not this implementation's own
     * output recorded after the fact: these cases are what proves the pure-Java tokenizer can stand in for
     * the Rust one, so they must keep matching exactly.
     */
    static Stream<Parity> parityCases() {
        return Stream.of(
            parity("unaffordable embeddings",
                    101, 14477, 4246, 8551, 3085, 7861, 8270, 4667, 2015, 102),
            parity("Represent this sentence for searching relevant passages: how do I rotate API keys",
                    101, 5050, 2023, 6251, 2005, 6575, 7882, 13768, 1024, 2129, 2079, 1045, 24357, 17928, 6309, 102),
            parity("ERR_4521: disk full",
                    101, 9413, 2099, 1035, 3429, 17465, 1024, 9785, 2440, 102),
            parity("naive na\u00efve CAF\u00c9 caf\u00e9",
                    101, 15743, 15743, 7668, 7668, 102),
            parity("Lucene's BM25 (k1=1.2, b=0.75)!",
                    101, 19913, 2638, 1005, 1055, 1038, 2213, 17788, 1006, 1047, 2487, 1027, 1015, 1012, 1016, 1010, 1038, 1027, 1014, 1012, 4293, 1007, 999, 102),
            parity("\u691c\u7d22 engine \u691c\u7d22",
                    101, 100, 100, 3194, 100, 100, 102),
            parity("https://example.com/a/b?c=d&e=f",
                    101, 16770, 1024, 1013, 1013, 2742, 1012, 4012, 1013, 1037, 1013, 1038, 1029, 1039, 1027, 1040, 1004, 1041, 1027, 1042, 102),
            parity("a".repeat(150),
                    101, 100, 102),
            parity("zzzqqqxwv unpronounceable",
                    101, 1062, 13213, 4160, 4160, 4160, 2595, 2860, 2615, 4895, 21572, 3630, 17457, 3085, 102),
            parity("  leading and trailing   whitespace  ",
                    101, 2877, 1998, 12542, 12461, 15327, 102),
            parity("e-mail co-operate state-of-the-art",
                    101, 1041, 1011, 5653, 2522, 1011, 5452, 2110, 1011, 1997, 1011, 1996, 1011, 2396, 102),
            parity("100,000.50 USD",
                    101, 2531, 1010, 2199, 1012, 2753, 13751, 102),
            parity("\u00e9\u0301 combining accents",
                    101, 1041, 11566, 24947, 102),
            parity("emoji \ud83d\ude00 test",
                    101, 7861, 29147, 2072, 100, 3231, 102),
            // Line breaks and tabs separate words; Java calls them control characters, the reference doesn't.
            parity("rotation\npolicy",
                    101, 9963, 3343, 102),
            parity("rotation\tpolicy\r\nnext",
                    101, 9963, 3343, 2279, 102),
            // No-break and other Zs/Zl/Zp spaces are whitespace too.
            parity("api\u00a0keys",
                    101, 17928, 6309, 102),
            parity("a\u2007b\u202fc",
                    101, 1037, 1038, 1039, 102),
            parity("\u3000wide\u3000space",
                    101, 2898, 2686, 102),
            parity("a\u2028b\u2029c",
                    101, 1037, 1038, 1039, 102),
            // Every Cc/Cf/Co character is deleted outright, joining its neighbours: soft hyphen,
            // zero-width space and joiner, word joiner, NEL, private use.
            parity("co\u00adoperate",
                    101, 17654, 102),
            parity("foo\u200bbar",
                    101, 29379, 8237, 102),
            parity("x\u200dy\u2060z",
                    101, 1060, 2100, 2480, 102),
            parity("a\u0085b",
                    101, 11113, 102),
            parity("\ue000x",
                    101, 1060, 102));
    }

    record Parity(String text, int[] expectedIds) {
        @Override
        public String toString() { // readable test names in reports
            String flat = text.length() > 40 ? text.substring(0, 40) + "..." : text;
            return flat.replaceAll("\\s", " ");
        }
    }

    private static Parity parity(String text, int... expectedIds) {
        return new Parity(text, expectedIds);
    }

    @ParameterizedTest
    @MethodSource("parityCases")
    void matchesTheReferenceTokenizer(Parity testCase) {
        assertArrayEquals(testCase.expectedIds(), realTokenizer().encode(testCase.text(), 512));
    }

    @Test
    void loadsTheRealVocabulary() {
        assertEquals(30522, realTokenizer().vocabSize());
    }

    private static WordPieceTokenizer realTokenizer() {
        URL resource = WordPieceTokenizerTest.class.getResource("/vocab/bge-small-en-v1.5-vocab.txt");
        if (resource == null) {
            throw new IllegalStateException("Vendored vocabulary is missing from the test classpath");
        }
        try {
            return WordPieceTokenizer.fromVocab(Path.of(resource.toURI()), true);
        } catch (java.net.URISyntaxException e) {
            throw new IllegalStateException(e);
        }
    }
}
