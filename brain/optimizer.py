"""Bounded RMS updates using the existing Sophia checkpoint in place."""
import torch


def update_ratio(momentum, second):
    # Sophia's local implementation stores an EMA of squared lesson gradients
    # in "hessian". Use its square root for matching units. A shared scale
    # preserves relative strength within small banks (including windows).
    scale = second.sqrt()
    if 1 < momentum.numel() <= 32:
        # MPS can flush the squares of tiny gradients to zero. The first
        # moment still carries signal. Keep a floor even for an all-zero bank.
        scale = torch.maximum(scale.amax(), momentum.abs().amax()).clamp_min(1e-20)
        return momentum / (scale + momentum.abs())
    return momentum / scale.add_(momentum.abs()).add_(1e-15)


class BoundedRMS(torch.optim.Optimizer):
    """Keep Sophia's parameter order, counters and both accumulated moments."""

    def __init__(self, params, lr, betas, weight_decay):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))
        self.completed_steps = 0

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = p.new_zeros(())
                    state["exp_avg"] = torch.zeros_like(p)
                    state["hessian"] = torch.zeros_like(p)
                state["step"].add_(1)
                m, v = state["exp_avg"], state["hessian"]
                m.mul_(beta1).add_(p.grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(p.grad, p.grad, value=1 - beta2)
                # Bound temporary memory on the large attention matrices.
                rows = max(1, 4194304 // p[0].numel()) if p.ndim else 1
                for start in range(0, p.size(0) if p.ndim else 1, rows):
                    part = slice(start, start + rows) if p.ndim else Ellipsis
                    ratio = update_ratio(m[part], v[part])
                    # Leave gates, biases and window preferences free of decay.
                    # Matrix decay follows update activity, sparing idle weights.
                    if p.ndim >= 2 and group["weight_decay"]:
                        p[part].addcmul_(p[part], ratio.abs(),
                                       value=-group["lr"] * group["weight_decay"])
                    p[part].add_(ratio, alpha=-group["lr"])
        self.completed_steps += 1
        return loss
