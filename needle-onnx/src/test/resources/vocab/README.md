`bge-small-en-v1.5-vocab.txt` is the `vocab.txt` of
[BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT licensed) at revision
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, sha256
`07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3` - the same revision
`OnnxModel.BGE_SMALL_EN_V15` pins.

It is vendored so `WordPieceTokenizerTest` can assert tokenizer parity hermetically: no download, no
network, and the same ids in CI as on a laptop. Token ids are line numbers, so the whole file is needed -
a subset would renumber everything.
