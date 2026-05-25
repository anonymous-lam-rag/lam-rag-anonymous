# Data

This artifact includes small smoke-test JSONL files under `data/examples/` and
processed evaluation splits under `data/eval/`.

The smoke files are intended to validate parsing, execution, and output format.
The processed evaluation files correspond to the matched-evidence setup used in
the paper:

- `data/eval/RAMDocs_test.jsonl`
- `data/eval/Ambigdocs_test_1000.jsonl`
- `data/eval/FaithEval_inconsistent_madamrag_sample1000_both.jsonl`

SHA256 checksums for these files are recorded in `../checksums.sha256`.

Expected input fields:

- `question`: question string.
- `documents`: list of evidence documents. Each document may be a string or a
  dictionary with a `text` field.
- `gold_answers`: list of gold answers.

Full raw benchmark data should be prepared according to the licenses and access
rules of the corresponding datasets. Do not commit raw downloaded datasets or
large processed splits unless redistribution is permitted.
