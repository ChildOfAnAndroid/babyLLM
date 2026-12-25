"""Read-only last-token diagnostics. Never persist inputs, weights or graphs."""
from datetime import datetime, timezone
from itertools import combinations
import json
import math
from pathlib import Path
import torch

LOG = Path(__file__).resolve().parents[1] / "SHKAIRA/statistics/gradient_weather.jsonl"
REGIONS = {
    "Characters": "char_embed.weight",
    "Input blend": "inputBlend",
    "Sensory projection": "sensoryEmbed.2.bias",
    "Attention 1": "attention.norm.weight",
    "Attention 2": "attention2.norm.weight",
    "Windows": "interneuronNetwork.logWindowSizes_short",
    "Tangling": "tangling.logWindowSizes",
    "Scratchpad": "scratchpad.read_query.weight",
    "Weather key": "scratchpad.read_key.weight",
    "Memory": "memory.longTermDecay",
    "Output": "logits.l_bias",
    "Pixel predictor": "pixelPupil.linear2.weight",
    "Sensory predictor": "sensoryPupil.weight",
    "Temperature": "logTemp",
    "Repetition": "repetitionPenalty",
}


def cosine(a, b):
    denom = a.norm().item() * b.norm().item()
    if not denom:
        return None
    return round(max(-1., min(1., a.flatten().dot(b.flatten()).item() / denom)), 6)


def shadow(p, state, group, factor):
    # CPU copies only. Match both first-moment updates in brain.optimizer.
    grad = p.grad.detach().cpu() * factor
    m = state.get('exp_avg', torch.zeros_like(grad)).detach().cpu().clone()
    h = state.get('hessian', torch.zeros_like(grad)).detach().cpu().clone()
    a,b = group['betas']
    h.mul_(b).addcmul_(grad,grad,value=1-b)
    for _ in range(2):
        m.mul_(a).add_(grad,alpha=1-a)
    ratio = (m.abs() / (group['rho'] * 5120 * h + 1e-15)).clamp_max_(1)
    return p.detach().cpu().mul(1-group['lr']*group['weight_decay']).addcmul_(
        m.sign(),ratio,value=-group['lr'])


class Observation:
    def __init__(self, model, terms, pixel):
        params = dict(model.named_parameters())
        self.params = {k:params[n] for k,n in REGIONS.items() if n in params and params[n].requires_grad}
        self.rgb = [round(float(c)*255) for c in pixel.detach().cpu().tolist()] if pixel is not None else None
        self.grads = {k:{} for k in self.params}
        self.before = {}
        self.trial = {}
        for name,loss in terms.items():
            if not torch.is_tensor(loss) or not loss.requires_grad:
                continue
            grads = torch.autograd.grad(loss, tuple(self.params.values()), allow_unused=True, retain_graph=True)
            for key,grad in zip(self.params,grads):
                if grad is not None:
                    g = grad.detach().cpu().double()
                    if g.isfinite().all() and g.norm() > 0:
                        self.grads[key][name] = g

    @torch.no_grad()
    def capture(self, model):
        self.pre = model.last_grad_norm_before_clip
        self.post = model.last_grad_norm_after_clip
        self.limit = model.gradientClipMaxNorm
        self.top = [[name, round(norm, 6) if math.isfinite(norm) else str(norm)]
                    for name, norm in getattr(model, "last_grad_top", ())]
        self.paths = {k: round(v, 6) if math.isfinite(v) else str(v)
                      for k, v in getattr(model, "last_grad_norm_paths", {}).items()}
        opt = model.optimizer
        self.step = opt.completed_steps
        self.lr = opt.param_groups[0]['lr']
        groups = {id(p):group for group in opt.param_groups for p in group['params']}
        # Reconstruct two local updates from the already clipped gradients.
        factor = min(2.,max(1.,(self.pre+1e-6)/self.limit))
        for k,p in self.params.items():
            if p.grad is None: continue
            self.before[k] = p.detach().cpu().clone()
            group = groups[id(p)]
            if type(opt).__name__ == 'SophiaG' and not group.get('maximize'):
                self.trial[k] = tuple(shadow(p,opt.state.get(p,{}),group,f) for f in (1.,factor))

    @torch.no_grad()
    def finish(self, model, path=None):
        if not self.before or model.optimizer.completed_steps != self.step+1: return
        regions = {}
        for k,old in self.before.items():
            change = self.params[k].detach().cpu() - old
            grad = self.grads[k]
            row = dict(norm={n:g.norm().item() for n,g in grad.items()},
                       pairs={a+' / '+b:cosine(grad[a],grad[b]) for a,b in combinations(grad,2)},
                       alignment={n:cosine(g,-change.double()) for n,g in grad.items()},
                       movement=change.double().norm().item())
            if k == "Weather key":
                left, right = self.params[k].detach().cpu().chunk(2, dim=1)
                row["paired_gap"] = (left - right).abs().max().item()
                stats = model.scratchpad.stats
                row["gain_peak"] = stats.get("SCRATCH_gain_peak")
                row["channel_spread"] = stats.get("SCRATCH_channel_spread")
            if k in self.trial:
                base,wide=self.trial[k]
                length=(base-old).double().norm().item()
                if length:
                    row['double_change']=(wide-base).double().norm().item()/length
                    row['replay_error']=(base-old-change).double().norm().item()/length
            regions[k]=row
        record=dict(time=datetime.now(timezone.utc).isoformat(),step=self.step+1,rgb=self.rgb,
                    pre=self.pre,post=self.post,limit=self.limit,lr=self.lr,top=self.top, paths=self.paths,regions=regions)
        line=json.dumps(record,allow_nan=False,separators=(',',':'))
        with (path or LOG).open('a') as f:
            f.write(line+'\n')


def recent(path=None):
    # Limit the loopback response even after months of training.
    rows = []
    try:
        with (path or LOG).open("rb") as f:
            size = f.seek(0, 2)
            f.seek(max(0, size-4_000_000))
            if f.tell():
                f.readline()
            for line in f:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except FileNotFoundError:
        pass
    return rows[-300:]
