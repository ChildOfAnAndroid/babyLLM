import ast
from pathlib import Path
import math
import torch

from brain.clip_paths import clip_by_path, is_chronology

SOURCE = Path(__file__).resolve().parents[1] / "babyLLM.py"


def params(**grads):
    out = []
    for name, grad in grads.items():
        p = torch.nn.Parameter(torch.zeros(len(grad)))
        p.grad = torch.tensor(grad, dtype=torch.float32)
        out.append((name.replace("__", "."), p))
    return out


def test_a_chronology_spike_no_longer_shrinks_the_rest_of_the_brain():
    named = params(char_embed__weight=[3000., 4000.], logits__l_weights=[0.3, 0.4])
    total, chronology, rest = clip_by_path(named, 1.5)
    assert math.isclose(total.item(), math.hypot(5000., 0.5), rel_tol=1e-6)
    assert math.isclose(chronology.item(), 5000., rel_tol=1e-6)
    assert math.isclose(rest.item(), 0.5, rel_tol=1e-6)
    # Under one global clip this gradient would have been scaled by 1.5/5000.
    torch.testing.assert_close(named[1][1].grad, torch.tensor([0.3, 0.4]))
    assert math.isclose(named[0][1].grad.norm().item(), 1.5, rel_tol=1e-4)


def test_each_path_is_clipped_to_the_limit_and_keeps_its_direction():
    named = params(ar_throat__weight=[30., 40.], attention2__norm__weight=[0., 80.])
    clip_by_path(named, 2.)
    torch.testing.assert_close(named[0][1].grad, torch.tensor([1.2, 1.6]))
    torch.testing.assert_close(named[1][1].grad, torch.tensor([0., 2.]))


def test_non_finite_gradients_still_give_a_non_finite_total():
    named = params(char_projector__weight=[float("nan"), 1.], memory__decay=[1., 1.])
    total, _, _ = clip_by_path(named, 1.5)
    assert not torch.isfinite(total)
    named = params(memory__decay=[float("inf")])
    assert not torch.isfinite(clip_by_path(named, 1.5)[0])


def test_missing_gradients_and_empty_paths_are_fine():
    named = params(logits__l_bias=[3., 4.])
    named.append(("ar_expand.weight", torch.nn.Parameter(torch.zeros(2))))
    total, chronology, rest = clip_by_path(named, 10.)
    assert total.item() == 5. and chronology.item() == 0. and rest.item() == 5.


def test_chronology_names_match_the_rolling_context_path_only():
    for name in ["char_embed.weight", "char_projector.bias", "ar_throat.weight", "ar_expand.weight",
                 "ar_neuron_gate.0", "ar_noise_sensitivity", "embed.posEmbedding.weight",
                 "tangling.neuron_proj_down.weight", "tangling.neuron_proj_up.bias"]:
        assert is_chronology(name)
    for name in ["embed.e_weights", "charBlendWeight", "logits.l_weights", "tangling.memory_proj_down.weight",
                 "scratchpad.read_key.weight", "inputBlend"]:
        assert not is_chronology(name)


def test_babyllm_clips_by_path_not_globally():
    tree = ast.parse(SOURCE.read_text())
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_backward_locked")
    calls = {ast.unparse(n.func) for n in ast.walk(method) if isinstance(n, ast.Call)}
    assert "clip_by_path" in calls
    assert "torch.nn.utils.clip_grad_norm_" not in calls
