# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Evaluate one judge on the nine CALM biases of the paper.

python -m dllm_judges.runner.evaluate judge=<key> decoding=<name> samples=<smoke|dryrun|full>
"""

from .cli import main

if __name__ == "__main__":
    main("evaluate", __doc__)
