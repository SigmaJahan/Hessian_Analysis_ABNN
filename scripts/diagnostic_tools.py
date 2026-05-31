""" diagnostic computations for the Hessian study. 

- ``HessianAnalyzer.layer_metrics`` computes the Hessian trace (Hutchinson
  estimator) and top eigenvalues (Lanczos) for a single attention layer, scoped
  to that layer's parameters only. The scoping is what makes per-layer numbers
  different from one another; a whole-model Hessian would report the same trace
  for every layer.
- ``HessianAnalyzer.off_diagonal_block`` computes the mixed second partial
  derivatives between two parameter groups through nested autograd and reduces
  them to a mean interaction value. The word-vs-sentence block in HAN is the
  RQ2 headline measurement.
- ``GradientAnalyzer.layer_grad_norms`` computes per-layer first-order gradient
  norms, the baseline the paper compares curvature against.
- ``Perturbator`` injects Gaussian noise into named parameters, the controlled
  perturbation used by the intervention and loss-sensitivity studies.
"""

import torch
import torch.autograd as autograd

from pyhessian import hessian

class LayerIsolator:
    """Selects the parameters of one attention layer by name keyword.

    Attention layers are identified by their unique module-path keywords in the
    computational graph (for example ``word_attention`` in HAN). The same
    keywords drive gradient, Hessian, and perturbation analyses, so they live in
    one place: ``ATTENTION_KEYWORDS``.
    """

    @staticmethod
    def named_params(model, keywords):
        return [
            (n, p)
            for n, p in model.named_parameters()
            if p.requires_grad and any(k in n for k in keywords)
        ]

    @staticmethod
    def params(model, keywords):
        return [p for _, p in LayerIsolator.named_params(model, keywords)]


def _first_batch(loader, device):
    """One batch moved to the device. Hessian-vector products run on a single
    representative batch, the standard PyHessian setup."""
    inputs, targets = next(iter(loader))
    return inputs.to(device), targets.to(device)

class HessianAnalyzer:
    """Curvature and interaction measurements through second-order autograd."""

    def __init__(self, model, criterion, device="cpu"):
        self.model = model.to(device)
        self.criterion = criterion
        self.device = device

    def layer_metrics(self, loader, keywords, top_n=3):
        """Hessian trace and top eigenvalues restricted to one layer.

        PyHessian's ``hessian`` object differentiates with respect to every
        parameter that has ``requires_grad=True``. To scope the curvature to a
        single attention layer, we freeze every other parameter for the duration
        of the computation, run PyHessian, then restore the original flags. The
        trace and eigenvalues then describe only the requested layer's block of
        the Hessian.
        """
        self.model.eval()
        target_params = set(id(p) for p in LayerIsolator.params(self.model, keywords))
        if not target_params:
            raise ValueError(f"No parameters found for keywords: {keywords}")

        # Freeze everything outside the target layer, remembering prior flags.
        saved = []
        for p in self.model.parameters():
            saved.append((p, p.requires_grad))
            p.requires_grad_(id(p) in target_params)

        try:
            inputs, targets = _first_batch(loader, self.device)
            h = hessian(
                self.model,
                self.criterion,
                data=(inputs, targets),
                cuda=(self.device == "cuda"),
            )
            trace_list = h.trace()  # Hutchinson estimator, per-iteration values
            trace = float(sum(trace_list) / len(trace_list))
            eigvals, _ = h.eigenvalues(top_n=top_n)  # Lanczos
            eigvals = [float(v) for v in eigvals]
        finally:
            for p, flag in saved:
                p.requires_grad_(flag)

        return {"trace": trace, "top_eigenvalues": eigvals}

    def off_diagonal_block(self, loader, keywords_a, keywords_b, max_dim=64):
        """Mean of the mixed second partials between two parameter groups.

        For loss ``L`` with parameter group ``A`` and group ``B``, the
        off-diagonal Hessian block is ``d2L / (dA dB)``. We compute it with
        nested autograd: a first backward pass gives ``dL/dA`` with the graph
        retained, then for each scalar component of ``dL/dA`` a second backward
        pass against the group-``B`` parameters gives one row of the mixed
        block. The reported value is the mean of the block, the average coupling
        strength between the two groups.

        ``max_dim`` caps how many components of group ``A`` are differentiated a
        second time (each costs one extra backward pass). The components are
        sampled evenly across the flattened group so the mean is representative
        without materializing the full block for large layers.
        """
        self.model.eval()
        params_a = LayerIsolator.params(self.model, keywords_a)
        params_b = LayerIsolator.params(self.model, keywords_b)
        if not params_a:
            raise ValueError(f"No parameters found for keywords: {keywords_a}")
        if not params_b:
            raise ValueError(f"No parameters found for keywords: {keywords_b}")

        inputs, targets = _first_batch(loader, self.device)
        loss = self.criterion(self.model(inputs), targets)

        grad_a = autograd.grad(loss, params_a, create_graph=True)
        flat_a = torch.cat([g.reshape(-1) for g in grad_a])
        n_a = flat_a.numel()

        # Evenly sample component indices of group A to bound the cost.
        if n_a <= max_dim:
            idx = range(n_a)
        else:
            step = n_a / max_dim
            idx = [int(i * step) for i in range(max_dim)]

        block_means = []
        for i in idx:
            # Second derivative of one scalar dL/dA_i w.r.t. all of group B.
            grad_b = autograd.grad(
                flat_a[i], params_b, retain_graph=True, allow_unused=True
            )
            row = torch.cat(
                [
                    g.reshape(-1)
                    if g is not None
                    else torch.zeros(p.numel(), device=self.device)
                    for g, p in zip(grad_b, params_b)
                ]
            )
            block_means.append(row.mean())

        return float(torch.stack(block_means).mean())

class GradientAnalyzer:
    """First-order gradient norms, scoped per attention layer."""

    def __init__(self, model, criterion, device="cpu"):
        self.model = model.to(device)
        self.criterion = criterion
        self.device = device

    def layer_grad_norms(self, loader, layer_keywords):
        """Return ``{layer_label: gradient_norm}`` from one backward pass."""
        self.model.train()
        inputs, targets = _first_batch(loader, self.device)
        self.model.zero_grad()
        loss = self.criterion(self.model(inputs), targets)
        loss.backward()

        norms = {}
        for label, keywords in layer_keywords.items():
            params = [
                p
                for p in LayerIsolator.params(self.model, keywords)
                if p.grad is not None
            ]
            if not params:
                continue
            stacked = torch.stack([torch.norm(p.grad.detach()) for p in params])
            norms[label] = float(torch.norm(stacked))
        return norms

class Perturbator:
    """Adds ``alpha * N(0, I)`` noise to parameters whose name contains
    ``keyword``. Equation (controlled-parameter-perturbation) in the paper."""

    @staticmethod
    def apply_perturbation(model, keyword, alpha, generator=None):
        with torch.no_grad():
            for name, p in model.named_parameters():
                if keyword in name:
                    # A torch.Generator is tied to one device. Generate on the
                    # generator's device (CPU by default), then move to the
                    # parameter so seeded runs stay reproducible across devices.
                    gen_device = generator.device if generator is not None else p.device
                    noise = torch.randn(
                        p.shape, generator=generator, device=gen_device, dtype=p.dtype
                    ).to(p.device)
                    p.add_(noise * alpha)


ATTENTION_KEYWORDS = {
    "HAN": {
        "Word Attention": ["word_attention"],
        "Sentence Attention": ["sentence_attention"],
    },
    "3D-CNN": {
        "Spatial Attention": ["spatial_attention"],
        "Temporal Attention": ["temporal_attention"],
        "Cross Attention": ["cross_attention"],
    },
    "DistilBERT": {
        "Query Projection": ["q_lin"],
        "Key Projection": ["k_lin"],
        "Output Projection": ["out_lin"],
    },
}
