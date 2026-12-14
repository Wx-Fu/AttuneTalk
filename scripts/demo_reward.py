"""A CPU-only illustration of the binding terms, without models or API calls."""

import json
import numpy as np
from run_evolve.reward import binding_margin_reward, matching_identifiability_reward


def main():
    pairs = [dict(person_idx=0, audio_idx=0), dict(person_idx=1, audio_idx=1)]
    for name, matrix in {
        "intended_binding": [[0.9, 0.1], [0.1, 0.8]],
        "swapped_binding": [[0.1, 0.9], [0.8, 0.1]],
    }.items():
        scores = np.array(matrix, dtype=np.float32)
        local = binding_margin_reward(scores, pairs)
        global_gap = matching_identifiability_reward(scores, pairs)
        print(
            json.dumps(
                dict(case=name, mean_margin=local["binding_margin"], **global_gap),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
