# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from typing import Callable, Optional, Tuple

from opacus.accountants import create_accountant
from scipy.optimize import brentq


MAX_SIGMA = 1e6
MIN_SIGMA = 1e-12


def _narrow_finite_lower_bound(
    eval_epsilon: Callable[[float], float],
    target_epsilon: float,
    sigma_low: float,
    sigma_high: float,
) -> Tuple[float, float]:
    eps_low = float("inf")
    while not math.isfinite(eps_low):
        if sigma_high - sigma_low <= MIN_SIGMA:
            return sigma_high, sigma_high
        mid = (sigma_low + sigma_high) / 2.0
        eps_mid = eval_epsilon(mid)
        if not math.isfinite(eps_mid) or eps_mid >= target_epsilon:
            sigma_low = mid
            eps_low = eps_mid
        else:
            sigma_high = mid
    return sigma_low, sigma_high


def _find_noise_multiplier_brentq(
    eval_epsilon: Callable[[float], float],
    target_epsilon: float,
    sigma_low: float,
    sigma_high: float,
    xtol: float = 1e-6,
    rtol: float = 1e-6,
) -> float:
    eps_low = float("inf")
    eps_high = eval_epsilon(sigma_high)
    while not math.isfinite(eps_high) or eps_high >= target_epsilon:
        sigma_low = sigma_high
        eps_low = eps_high
        sigma_high = 2.0 * sigma_high
        if sigma_high > MAX_SIGMA:
            raise ValueError("The privacy budget is too low.")
        eps_high = eval_epsilon(sigma_high)

    if sigma_low == 0:
        sigma_low = min(1.0, sigma_high / 2.0)
        eps_low = eval_epsilon(sigma_low)
        while math.isfinite(eps_low) and eps_low < target_epsilon:
            if sigma_low <= MIN_SIGMA:
                return sigma_low
            sigma_high = sigma_low
            sigma_low = max(sigma_low / 2.0, MIN_SIGMA)
            eps_low = eval_epsilon(sigma_low)

    if not math.isfinite(eps_low):
        sigma_low, sigma_high = _narrow_finite_lower_bound(
            eval_epsilon, target_epsilon, sigma_low, sigma_high
        )
        if sigma_low >= sigma_high:
            return sigma_high

    sigma = brentq(
        lambda s: eval_epsilon(s) - target_epsilon,
        sigma_low,
        sigma_high,
        xtol=xtol,
        rtol=rtol,
    )

    step = max(xtol, sigma * rtol)
    while eval_epsilon(sigma) >= target_epsilon and sigma < sigma_high:
        sigma = min(sigma_high, sigma + step)
        step *= 2.0

    return sigma


def get_noise_multiplier(
    *,
    target_epsilon: float,
    target_delta: float,
    sample_rate: float,
    epochs: Optional[int] = None,
    steps: Optional[int] = None,
    accountant: str = "rdp",
    epsilon_tolerance: float = 0.01,
    method: str = "bisect",
    **kwargs,
) -> float:
    r"""
    Computes the noise level sigma to reach a total budget of (target_epsilon, target_delta)
    at the end of epochs, with a given sample_rate

    Args:
        target_epsilon: the privacy budget's epsilon
        target_delta: the privacy budget's delta
        sample_rate: the sampling rate (usually batch_size / n_data)
        epochs: the number of epochs to run
        steps: number of steps to run
        accountant: accounting mechanism used to estimate epsilon
        epsilon_tolerance: precision for the binary search
        method: root-finding method to use ("bisect" or "brentq")
    Returns:
        The noise level sigma to ensure privacy budget of (target_epsilon, target_delta)
    """
    if (steps is None) == (epochs is None):
        raise ValueError(
            "get_noise_multiplier takes as input EITHER a number of steps or a number of epochs"
        )
    if method not in ("bisect", "brentq"):
        raise ValueError(
            f"Unsupported search method '{method}'. "
            "Supported methods: 'bisect', 'brentq'."
        )
    if steps is None:
        steps = int(epochs / sample_rate)

    eps_high = float("inf")
    accountant = create_accountant(mechanism=accountant)

    if method == "brentq":

        def eval_epsilon(sigma: float) -> float:
            accountant.history = [(sigma, sample_rate, steps)]
            return accountant.get_epsilon(delta=target_delta, **kwargs)

        return _find_noise_multiplier_brentq(
            eval_epsilon=eval_epsilon,
            target_epsilon=target_epsilon,
            sigma_low=0.0,
            sigma_high=10.0,
        )

    sigma_low, sigma_high = 0, 10
    while eps_high > target_epsilon:
        sigma_high = 2 * sigma_high
        accountant.history = [(sigma_high, sample_rate, steps)]
        eps_high = accountant.get_epsilon(delta=target_delta, **kwargs)
        if sigma_high > MAX_SIGMA:
            raise ValueError("The privacy budget is too low.")

    while target_epsilon - eps_high > epsilon_tolerance:
        sigma = (sigma_low + sigma_high) / 2
        accountant.history = [(sigma, sample_rate, steps)]
        eps = accountant.get_epsilon(delta=target_delta, **kwargs)

        if eps < target_epsilon:
            sigma_high = sigma
            eps_high = eps
        else:
            sigma_low = sigma

    return sigma_high
