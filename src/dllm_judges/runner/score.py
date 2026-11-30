# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Score the paradigm panel with one judge, under the same decoding as its CALM run.

The judge rates the 900 stored answers (150 prompts x 6 models) with CALM's 1 to 10 prompt.
The answers are never generated again, because the human annotators read these exact texts.

    python -m dllm_judges.runner.score judge=<key> decoding=<name>
"""

from .cli import main

if __name__ == "__main__":
    main("score", __doc__)
