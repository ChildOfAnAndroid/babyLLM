"""The chronology braid is tangled with the scratchpad reading and the sense head."""
import ast
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn

SOURCE = Path(__file__).resolve().parents[1] / "babyLLM.py"


def tangle_function():
    tree = ast.parse(SOURCE.read_text())
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                  and n.name == "_tangle_chronology")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace[method.name]


class Reader(nn.Module):
    """The scratchpad's real recall, on a small saved buffer."""
    def __init__(self, width=12, slots=5, gate=-8.):
        super().__init__()
        from brain.LAYERS.scratchpad import SCRATCHPAD
        self.read_query = nn.Linear(width, width)
        self.read_gate = nn.Linear(width, 1)
        nn.init.constant_(self.read_gate.bias, gate)
        self.read_temperature = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("buffer", torch.randn(slots, width) * .1)
        self.recall = SCRATCHPAD.recall.__get__(self)


def baby(width=12, senses=10, embed=16, gate=-8.):
    torch.manual_seed(0)
    model = SimpleNamespace(scratchpad=Reader(width, gate=gate),
                            ar_throat=nn.Linear(embed, width, bias=False),
                            sensoryPupil=nn.Linear(embed, senses))
    return model


def test_a_fresh_sense_head_and_shut_read_gate_leave_the_braid_almost_unchanged():
    model = baby()
    nn.init.zeros_(model.sensoryPupil.weight); nn.init.zeros_(model.sensoryPupil.bias)
    braid = torch.randn(1, 12)
    out = tangle_function()(model, braid)
    torch.testing.assert_close(out, braid, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(model._ar_expected_senses_last, torch.full((1, 10), .5))


def test_language_gradient_reaches_the_sense_head_and_the_scratchpad_reading():
    model = baby(gate=0.)
    braid = torch.randn(1, 12, requires_grad=True)
    tangle_function()(model, braid).square().sum().backward()
    for p in (model.sensoryPupil.weight, model.scratchpad.read_query.weight,
              model.scratchpad.read_gate.weight, model.scratchpad.read_temperature):
        assert p.grad is not None and p.grad.abs().sum() > 0
    assert braid.grad.abs().sum() > 0
    assert model.scratchpad.buffer.grad is None  # saved slots are only read


def test_every_sense_shapes_some_lanes_of_the_braid():
    model = baby()
    with torch.no_grad():
        model.sensoryPupil.weight.zero_()
        model.sensoryPupil.bias.copy_(torch.linspace(-3, 3, 10))
    out = tangle_function()(model, torch.ones(1, 12))
    thought = torch.ones(1, 12) + model.scratchpad.recall(torch.ones(1, 12))
    factor = (out / thought)[0]
    expected = 2 * torch.sigmoid(torch.linspace(-3, 3, 10))
    torch.testing.assert_close(factor, expected[torch.arange(12) % 10])


def test_ar_modulation_uses_the_tangle():
    tree = ast.parse(SOURCE.read_text())
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                  and n.name == "_ar_neuron_modulation")
    assert "self._tangle_chronology" in {ast.unparse(n.func) for n in ast.walk(method)
                                         if isinstance(n, ast.Call)}
