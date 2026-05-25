# Data

This artifact includes small smoke-test JSONL files under `data/examples/`.
They are intended to validate parsing, execution, and output format, not to
replace the full evaluation sets used in the paper.

Expected input fields:

- `question`: question string.
- `documents`: list of evidence documents. Each document may be a string or a
  dictionary with a `text` field.
- `gold_answers`: list of gold answers.

Full benchmark data should be prepared according to the licenses and access
rules of the corresponding datasets. Do not commit raw downloaded datasets or
large processed splits unless redistribution is permitted.
