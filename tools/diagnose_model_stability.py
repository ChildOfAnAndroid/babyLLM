#!/usr/bin/env python3
"""Inspect the current BabyLLM checkpoint for numerical instability.

This uses the canonical ``wakeup`` construction and checkpoint-loading path,
but does not train, save, or connect any chat service. Use
``--checkpoint-only`` for a cheap CPU-only attention-weight inspection.
"""

import argparse
import math
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import (
    learningRateGOAL,
    modelFilePath,
    modelDevice,
    numTokensPerStepSTART,
    perfectionistPassRateSTART,
    trainingDataPairNumber,
    trainingDataStride,
    trainingLogFreq_A,
)


def diagnose_checkpoint_attention() -> bool:
    """Inspect attention tensors directly from the checkpoint on CPU."""
    checkpoint = torch.load(modelFilePath, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    attention = {
        name: tensor
        for name, tensor in state_dict.items()
        if isinstance(tensor, torch.Tensor)
        and ("attention." in name or "attention2." in name)
        and tensor.dtype != torch.bool
    }

    print(f"Loaded checkpoint: {modelFilePath}")
    print(f"Attention tensors: {len(attention)}")
    unstable = False
    for name, tensor in attention.items():
        has_nan = bool(torch.isnan(tensor).any().item())
        has_inf = bool(torch.isinf(tensor).any().item())
        norm = tensor.norm().item()
        maximum = tensor.abs().max().item() if tensor.numel() else 0.0
        rms = norm / math.sqrt(tensor.numel()) if tensor.numel() else 0.0
        unstable = unstable or has_nan or has_inf or norm > 1e6
        print(
            f"{name}: shape={tuple(tensor.shape)} norm={norm:.3e} "
            f"rms={rms:.3e} max={maximum:.3e} nan={has_nan} inf={has_inf}"
        )

    if not attention:
        print("No attention tensors found in the checkpoint.")
        return True
    print("EXPLOSION SIGNAL DETECTED" if unstable else "Attention weights look finite.")
    return unstable


def diagnose_senses_and_slots():
    """Inspect saved tensors on CPU without starting a model or chat session."""
    import torch.nn.functional as F

    state = torch.load(modelFilePath, weights_only=True, map_location="cpu", mmap=True)
    d = state.get("model_state_dict", state)

    def spectrum(label, matrix):
        singular = torch.linalg.svdvals(matrix.double())
        energy = singular.square()
        share = (energy[0] / energy.sum()).item() if energy.sum() else 0.
        print(f"{label}  largest={singular[0]:.5g}  smallest={singular[-1]:.5g}  "
              f"first energy share={share:.9f}")

    # A signed cue contributes a difference of columns. Probe the full
    # nonlinear route at several synthetic backgrounds, including the gate.
    w = d["sensoryEmbed.2.weight"]
    spectrum("whole projection", w)
    gate = d["sensory_gate"].sigmoid()
    pairs = (("sound", 0, 9), ("sight/context", 18, 13), ("history", 44, 22))
    for label, start, size in pairs:
        diff = w[:, start:start+size] - w[:, start+size:start+2*size]
        spectrum(label, diff)
    for level in (0., .5, 1.):
        adjusted = 10 * (level*d["sensory_scale"].sigmoid() + d["sensory_bias"].sigmoid() - .5)
        hidden = F.linear(adjusted, d["sensoryEmbed.0.weight"], d["sensoryEmbed.0.bias"]).tanh()
        cues = hidden.new_zeros(89, hidden.numel())
        for label, start, size in pairs:
            eye = torch.eye(size) * .1
            for i, sign in enumerate((1, -1)):
                j = 1 + 44*i + start//2
                cues[j:j+size, start:start+2*size] = sign * torch.cat((eye, -eye), 1)
        # Double precision separates true attenuation from float32 roundoff.
        for dtype in (torch.float64, torch.float32):
            weights = w.to(dtype)
            bias = d["sensoryEmbed.2.bias"].to(dtype)
            base = F.linear(hidden.to(dtype), weights, bias)
            delta = F.linear(cues.to(dtype), weights)
            def norm(z):
                return F.layer_norm(z, (w.shape[0],), d["sensoryEmbed_norm.weight"].to(dtype),
                                    d["sensoryEmbed_norm.bias"].to(dtype))
            ordinary = norm(F.linear(hidden.to(dtype) + cues.to(dtype), weights, bias))
            # Counterfactual only. Same weights and no added gain. Carry the
            # signed component around the background normalisation.
            alternative = norm(base) + delta
            for route, pre in (("current", ordinary), ("separate", alternative)):
                out = gate * 10 * pre.tanh()
                changes = (out[1:45] - out[45:]) / 2
                ratios = []
                for label, start, size in pairs:
                    block = changes[start//2:start//2+size]
                    ratios.append(f"{label}={block.norm(dim=1).median()/out[0].norm():.4g}")
                print(f"background={level} {dtype} {route} median change / baseline", *ratios)
    # Identical coordinates reduce the addressing calculation to one scalar
    # per slot. Compare the current rule with a gated shift on the same stream.
    sp = {k.removeprefix("scratchpad."): v.double() for k, v in d.items()
          if k.startswith("scratchpad.")}
    width = sp["write_value.weight"].size(0)
    temp = sp["read_temperature"].abs()
    for name in ("project_down", "write_value", "write_key", "read_query", "erase_query"):
        for suffix in ("weight", "bias"):
            v = sp[name+"."+suffix]
            if not torch.equal(v, v[:1].expand_as(v)):
                print(f"{name} rows have differentiated. Skipping tied-coordinate probe.")
                return
    print(f"scratchpad temperature={temp.item():.5g}")
    from brain.LAYERS.scratchpad import temporal_mix, write_slots

    def slot_probe(stream, shift):
        slots = torch.zeros(256, dtype=torch.double)
        for x in stream:
            def project(name):
                return x * sp[name+".weight"][0].sum() + sp[name+".bias"][0]
            def address(query):
                return (width * query * slots / temp).softmax(0)
            amount = project("write_gate").sigmoid() * sp["write_strength"].sigmoid()
            value = project("write_value")
            weights = address(project("write_key"))
            query = x * sp["write_query.weight"][:2].sum(1) + sp["write_query.bias"][:2]
            mix = temporal_mix(query, None) if shift else 0.
            slots = write_slots(slots[:, None], value.reshape(1, 1), weights[None, :],
                                amount, mix).flatten()
            erase = project("erase_gate").sigmoid() * sp["erase_strength"].sigmoid()
            slots = slots * (1-erase*address(project("erase_query")))
        q = project("read_query")
        read = address(q)
        # Sensitivity of one retrieved coordinate to a shared query change.
        sensitivity = width / temp * (read @ (slots - read @ slots).square())
        return slots, read, sensitivity

    stream = (.25, -.5, .125, .75)
    for shift in (False, True):
        rule = "learned shift, neutral colour" if shift else "content only"
        slots, read, sensitivity = slot_probe(stream, shift)
        reverse, _, _ = slot_probe(stream[::-1], shift)
        silent, _, _ = slot_probe((0.,) * len(stream), shift)
        print(f"{rule}  slot spread={slots.max()-slots.min():.5g}  "
              f"read range={read.max()-read.min():.5g}  sensitivity={sensitivity:.5g}  "
              f"order effect on centred slots={((slots-slots.mean())-(reverse-reverse.mean())).norm():.5g}  "
              f"zero input spread={silent.max()-silent.min():.5g}")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--checkpoint-only",
    action="store_true",
    help="Inspect attention weights on CPU without constructing BabyLLM.",
)
parser.add_argument("--senses-and-slots", action="store_true",
                    help="Probe saved sensory weights and synthetic scratchpad writes on CPU.")
args = parser.parse_args()

if args.senses_and_slots:
    diagnose_senses_and_slots()
    raise SystemExit(0)

if args.checkpoint_only:
    raise SystemExit(1 if diagnose_checkpoint_attention() else 0)

from wakeup import wakeup

print("=" * 80)
print("CURRENT CHECKPOINT STABILITY DIAGNOSTIC")
print("=" * 80)

print("\nLoading the current checkpoint through wakeup...")
model, tutor, librarian, scribe, calligraphist = wakeup(
    windowMAX=numTokensPerStepSTART,
    dataStride=trainingDataStride,
    passRateSTART=perfectionistPassRateSTART,
    lrGoal=learningRateGOAL,
    trainingDataPairNum=trainingDataPairNumber,
    log_A=trainingLogFreq_A,
    mode="mps_stress",
)

print("\n" + "=" * 80)
print("RUNNING DIAGNOSTICS")
print("=" * 80)

# ============================================================================
# DIAGNOSTIC 1: Check weight norms
# ============================================================================
print("\n1. Checking ATTENTION2 weight norms...")
explosion_detected = False
for name, param in model.attention2.attn.named_parameters():
    norm = param.norm().item()
    mean = param.mean().item()
    has_nan = torch.isnan(param).any().item()
    has_inf = torch.isinf(param).any().item()

    status = ""
    if has_nan:
        status += " ⚠️ NaN!"
        explosion_detected = True
    if has_inf:
        status += " ⚠️ Inf!"
        explosion_detected = True
    if norm > 1e6:
        status += " 🔥 EXPLODED!"
        explosion_detected = True

    print(f"   {name}: norm={norm:.2e}, mean={mean:.2e}{status}")

# ============================================================================
# DIAGNOSTIC 2: Check expansion weights
# ============================================================================
print("\n2. Checking TANGLING and SCRATCHPAD weights...")
print(f"   Tangling.embed_proj_up norm: {model.tangling.embed_proj_up.weight.norm().item():.2e}")
print(f"   Tangling.embed_proj_down norm: {model.tangling.embed_proj_down.weight.norm().item():.2e}")
print(f"   Tangling.embed_gate: {torch.sigmoid(model.tangling.embed_gate).item():.6f}")
print(f"   Tangling.memory_gate: {torch.sigmoid(model.tangling.memory_gate).item():.6f}")
print(
    f"   Scratchpad.write_strength: {torch.sigmoid(model.scratchpad.write_strength).item():.6f}"
)
print(
    f"   Scratchpad.erase_strength: {torch.sigmoid(model.scratchpad.erase_strength).item():.6f}"
)

# ============================================================================
# DIAGNOSTIC 3: Test attention2 on clean input
# ============================================================================
print("\n3. Testing ATTENTION2 on clean random input...")
test_10k = torch.randn(64, 10000, device=model.device) * 0.1  # Small random values
print(f"   Test input norm: {test_10k.norm().item():.2e}")

with torch.no_grad():
    try:
        out = model.attention2(test_10k)
        out_norm = out.norm().item()
        print(f"   Attention2 output norm: {out_norm:.2e}")

        if out_norm > 1e9:
            print("   🔥 EXPLOSION CONFIRMED!")
            print(f"      Contains NaN: {torch.isnan(out).any().item()}")
            print(f"      Contains Inf: {torch.isinf(out).any().item()}")
            print(f"      Max value: {out.max().item():.2e}")
            print(f"      Min value: {out.min().item():.2e}")
            explosion_detected = True
        else:
            print("   ✓ Output is reasonable")
    except Exception as e:
        print(f"   ❌ ERROR: {e}")
        explosion_detected = True

# ============================================================================
# DIAGNOSTIC 4: Test with expansion disabled
# ============================================================================
print("\n4. Testing with EXPANSION DISABLED...")
with torch.no_grad():
    # Save original values
    embed_gate = model.tangling.embed_gate
    memory_gate = model.tangling.memory_gate
    orig_embed = embed_gate.clone()
    orig_memory = memory_gate.clone()
    orig_write = model.scratchpad.write_strength.clone()
    orig_erase = model.scratchpad.erase_strength.clone()

    # Disable expansion
    embed_gate.fill_(-100)  # sigmoid(-100) ≈ 0
    memory_gate.fill_(-100)
    model.scratchpad.write_strength.fill_(-100)
    model.scratchpad.erase_strength.fill_(-100)

    # Test forward pass
    test_input = torch.randint(0, len(librarian.vocabList), (64,), device=model.device)
    try:
        output = model(test_input)
        stats = model.getForwardStats()
        att2_norm = stats.get("4A_1_0_attnOut_norm", "N/A")
        mem_norm = stats.get("5M_memory_4M_x_FINAL_norm", "N/A")

        print(f"   Attention2 attnOut_norm: {att2_norm}")
        print(f"   Memory FINAL_norm: {mem_norm}")

        if isinstance(att2_norm, (int, float)) and att2_norm > 1e9:
            print("   🔥 ATTENTION2 EXPLODES EVEN WITHOUT EXPANSION!")
            print("   → This is a PRE-EXISTING issue, not caused by new modules")
            explosion_detected = True
        else:
            print("   ✓ Model is stable when expansion disabled")
            print("   → Explosion is CAUSED BY NEW MODULES")
    except Exception as e:
        print(f"   ❌ ERROR during forward pass: {e}")
        explosion_detected = True

    # Restore values
    embed_gate.copy_(orig_embed)
    memory_gate.copy_(orig_memory)
    model.scratchpad.write_strength.copy_(orig_write)
    model.scratchpad.erase_strength.copy_(orig_erase)

# ============================================================================
# DIAGNOSTIC 5: Test with only tangling enabled
# ============================================================================
print("\n5. Testing with ONLY TANGLING ENABLED...")
with torch.no_grad():
    # Disable scratchpad only
    model.scratchpad.write_strength.fill_(-100)
    model.scratchpad.erase_strength.fill_(-100)

    test_input = torch.randint(0, len(librarian.vocabList), (64,), device=model.device)
    try:
        output = model(test_input)
        stats = model.getForwardStats()
        att2_norm = stats.get("4A_1_0_attnOut_norm", "N/A")

        print(f"   Attention2 attnOut_norm: {att2_norm}")

        if isinstance(att2_norm, (int, float)) and att2_norm > 1e9:
            print("   🔥 TANGLING CAUSES EXPLOSION!")
        else:
            print("   ✓ Tangling alone is stable")
    except Exception as e:
        print(f"   ❌ ERROR: {e}")

    # Restore
    model.scratchpad.write_strength.copy_(orig_write)
    model.scratchpad.erase_strength.copy_(orig_erase)

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("DIAGNOSTIC SUMMARY")
print("=" * 80)

if explosion_detected:
    print("⚠️  EXPLOSION DETECTED")
    print("\nRecommended actions:")
    print("1. Check if attention2 weights were already exploded before expansion")
    print("2. Review the diagnostic output above to identify the source")
    print("3. Consider reverting to a checkpoint before the explosion")
    print("4. Add gradient clipping if not already present")
else:
    print("✓ No explosion detected in diagnostics")
    print("\nIf you're seeing explosions in training:")
    print("1. The issue may be intermittent or input-dependent")
    print("2. Try running diagnostics during an actual training step")
    print("3. Check for NaN/Inf in gradients during training")

print("\n" + "=" * 80)
