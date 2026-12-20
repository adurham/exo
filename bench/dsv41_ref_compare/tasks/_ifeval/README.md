# Vendored IFEval instruction checkers

These three files are vendored verbatim (apart from the import changes below) from
[google-research/instruction_following_eval](https://github.com/google-research/google-research/tree/master/instruction_following_eval):

- `instructions.py`
- `instructions_registry.py`
- `instructions_util.py`

They are Copyright The Google Research Authors and licensed under the Apache License,
Version 2.0 (the full license header is retained at the top of each file). They are also
the same files vendored by EleutherAI's `lm-evaluation-harness` under
`lm_eval/tasks/ifeval/`.

Local modifications (minimal, to make the files importable as a subpackage without an
`instruction_following_eval` package on `sys.path`):

- `instructions.py`: `from instruction_following_eval import instructions_util`
  -> `from . import instructions_util`.
- `instructions_registry.py`: `from instruction_following_eval import instructions`
  -> `from . import instructions`.

Runtime dependencies: `langdetect`, `nltk` (with the `punkt` and `punkt_tab` data
packages; `tasks/ifeval.py` sets `NLTK_DATA` before importing this package),
`immutabledict`, and `absl-py` (for `from absl import logging`, used only in error
paths).
