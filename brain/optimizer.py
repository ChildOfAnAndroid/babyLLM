"""Project-local SophiaG matching bby's original sophia.sophia update."""
import torch


class SophiaG(torch.optim.Optimizer):
    """Keep checkpoint order, both moments and the historical double momentum update."""

    def __init__(self, params, lr, betas, weight_decay, rho=.04):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay,
                                     rho=rho, maximize=False, capturable=False))
        self.completed_steps = 0

    def __setstate__(self, state):
        super().__setstate__(state)
        for group in self.param_groups:
            # Older sensory checkpoints have no Sophia-specific group keys.
            group.setdefault("rho", self.defaults["rho"])
            group.setdefault("maximize", False)
            group.setdefault("capturable", False)

    @torch.no_grad()
    def step(self, closure=None, bs=5120):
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
                # The original step calls update_exp_avg(), then updates it again
                # inside _single_tensor_sophiag. Preserve both operations exactly.
                p.mul_(1 - group["lr"] * group["weight_decay"])
                grad = -p.grad if group["maximize"] else p.grad
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                # Bound temporary memory on the large attention matrices.
                rows = max(1, 4194304 // p[0].numel()) if p.ndim else 1
                for start in range(0, p.size(0) if p.ndim else 1, rows):
                    part = slice(start, start + rows) if p.ndim else Ellipsis
                    ratio = (m[part].abs() / (group["rho"] * bs * v[part] + 1e-15)).clamp_max_(1)
                    p[part].addcmul_(m[part].sign(), ratio, value=-group["lr"])
        self.completed_steps += 1
        return loss
