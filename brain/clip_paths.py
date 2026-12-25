"""Clip the chronology path apart from the rest of Baby's brain.

The AR chronology path runs three large linear layers in series
(ar_expand, ar_throat, char_projector), so a modest gradient entering it
leaves 30-50x larger at the byte table. Under one global clip that path
set the scale for every parameter: the rest of the brain received
1/20 to 1/7000 of its own gradient, and steps with a spike taught it
almost nothing. Each path now gets its own clip budget. The forward
pass is unchanged.
"""
import torch

CHRONOLOGY = (
    "char_embed.",
    "char_projector.",
    "ar_throat.",
    "ar_expand.",
    "ar_neuron_gate.",
    "ar_noise_sensitivity",
    "embed.posEmbedding.",
    # Shared with the neuron refinement, but almost all of their gradient
    # comes from mixing chronology into the neurons (0.14 without it, up to 350 with it).
    "tangling.neuron_proj_down.",
    "tangling.neuron_proj_up.",
)


def is_chronology(name):
    return name.startswith(CHRONOLOGY)


def clip_by_path(named_parameters, limit):
    """Clip each path to `limit`. Return pre-clip norms (total, chronology, rest).

    The total is the norm over all gradients, exactly as one global
    clip_grad_norm_ would report it, so non-finite gradients still show
    as a non-finite total.
    """
    paths = {"chronology": [], "rest": []}
    for name, p in named_parameters:
        if p.grad is not None:
            paths["chronology" if is_chronology(name) else "rest"].append(p)
    device = next((p.grad.device for group in paths.values() for p in group), None)
    norms = [
        torch.nn.utils.clip_grad_norm_(params, max_norm=limit)
        if params else torch.zeros((), device=device)
        for params in paths.values()
    ]
    chronology, rest = norms
    return torch.hypot(chronology, rest), chronology, rest
