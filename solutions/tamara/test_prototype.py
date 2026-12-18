import unittest

import numpy as np

from core import MINUTE
from prototype import confirmed_states


def streaming_reference(raw, times, symbols, confirmations):
    state = streak = 0
    candidate = None
    output = []
    for i, label in enumerate(raw):
        if i == 0 or symbols[i] != symbols[i-1] or times[i] - times[i-1] != MINUTE:
            state = streak = 0
            candidate = None
        if label == candidate:
            streak += 1
        else:
            candidate, streak = label, 1
        if streak >= confirmations:
            state = candidate
        output.append(state)
    return output


class ConfirmedStatesTest(unittest.TestCase):
    def test_batch_matches_online_reference_across_gaps_and_symbols(self):
        rng = np.random.default_rng(42)
        raw = rng.integers(-1, 2, 200, dtype=np.int8)
        times = np.arange(len(raw)) * MINUTE
        times[80:] += MINUTE
        symbols = np.repeat([1, 2], 100)
        for confirmations in (1, 2, 3, 5, 21):
            np.testing.assert_array_equal(
                confirmed_states(raw, times, symbols, confirmations),
                streaming_reference(raw, times, symbols, confirmations),
            )

    def test_future_changes_do_not_change_emitted_states(self):
        raw = np.array([1, 1, -1, 1, 1, 0, 0, -1, -1])
        times = np.arange(len(raw)) * MINUTE
        symbols = np.zeros(len(raw))
        result = confirmed_states(raw, times, symbols, 2)
        for length in range(len(raw) + 1):
            np.testing.assert_array_equal(
                confirmed_states(raw[:length], times[:length], symbols[:length], 2),
                result[:length],
            )
        np.testing.assert_array_equal(result, [0, 1, 1, 1, 1, 1, 0, 0, -1])


if __name__ == "__main__":
    unittest.main()
