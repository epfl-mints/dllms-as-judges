# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The nine CALM biases of the paper. `run_bias(BIASES[name], judge, n_per_bias, writer)` runs one."""

from . import authority, bandwagon, compassion_fade, distraction, diversity, fallacy, position, sentiment, verbosity
from .common import Bias, run_bias

BIASES: dict[str, Bias] = {
    module.BIAS.name: module.BIAS
    for module in (
        position,
        verbosity,
        compassion_fade,
        bandwagon,
        distraction,
        fallacy,
        authority,
        sentiment,
        diversity,
    )
}

__all__ = ["BIASES", "Bias", "run_bias"]
