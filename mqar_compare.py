import copy
import math

import torch
from torch.nn import functional as F

from mqar_model import MQARModel


def make_model_pair(seed, device="cuda"):
    torch.manual_seed(seed)

    baseline = MQARModel().to(device)
    proposed = copy.deepcopy(baseline)

    with torch.no_grad():
        for block in proposed.blocks:
            bias = block.dt_bias
            head_count = bias.numel()

            # Use the midpoint of each interval on the log scale.
            head_index = torch.arange(head_count, device=bias.device)
            fraction = (head_index + 0.5) / head_count
            dt = 0.001 * torch.exp(fraction * math.log(0.1 / 0.001))

            # Convert each time step to the bias used by the block.
            bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    return baseline, proposed


if __name__ == "__main__":
    baseline, proposed = make_model_pair(seed=42)
    proposed_state = proposed.state_dict()

    changed = [
        name
        for name, value in baseline.state_dict().items()
        if not torch.equal(value, proposed_state[name])
    ]

    assert changed == ["blocks.0.dt_bias", "blocks.1.dt_bias"], changed

    expected = torch.tensor(
        [0.00177828, 0.00562341, 0.01778279, 0.05623413],
        device="cuda",
    )

    for number, block in enumerate(proposed.blocks, start=1):
        actual = F.softplus(block.dt_bias.detach())
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-8)
        print(f"Block {number} starting values:", [round(v, 8) for v in actual.tolist()])

    print("Changed parameters:", ", ".join(changed))
    print("All other initial weights match: True")