"""Training wrapper for the Protenix fine-tune (PREREG-finetune-2026-10-30). Runs only inside the Modal container.

It imports Protenix's own trainer (runner/train.py at v2.0.0) unchanged. After the pretrained checkpoint loads, it applies
the recipe, then rebuilds the optimizer (trainable parameters only), the LR scheduler and the EMA. No Protenix file is
modified. Recipe, from env FT_RECIPE:
- F: every parameter that is trainable in the base model;
- L: LoRA (r 8, alpha 16) as a weight parametrization on every nn.Linear in the main `pairformer_stack` except
  `linear_nobias_z` (pair-to-bias projection, left unadapted as in Novartis), plus the confidence head except its own
  `pairformer_stack`; everything else frozen. A parametrization, not a forward wrapper, because the cuequivariance
  triangle kernels read `.weight` directly (C122f). B starts at zero, so step 0 equals the base model;
- T (fallback for L): the main `pairformer_stack` and the confidence head (minus its own pairformer) trainable.

  python ft_train.py <Protenix runner/train.py arguments>        (FT_RECIPE, FT_LORA_R, FT_LORA_ALPHA from env)

Checkpoints: only the EMA weights are saved (they are the evaluated ones), merged and under the base model's key names,
so inference loads them exactly like the base checkpoint; no optimizer state is kept.
"""
import json
import math
import os
import sys

import torch
from torch import nn
from torch.nn.utils import parametrize

sys.path.insert(0, "/opt/protenix-src")


class LoRA(nn.Module):
    def __init__(self, out_f: int, in_f: int, r: int, alpha: float) -> None:
        super().__init__()
        self.A = nn.Parameter(torch.empty(r, in_f))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(out_f, r))
        self.scale = alpha / r

    def forward(self, W: torch.Tensor) -> torch.Tensor:
        return W + (self.B @ self.A).to(W.dtype) * self.scale


def lora_targets(model: nn.Module) -> list[tuple[str, nn.Linear]]:
    return [(n, m) for n, m in model.pairformer_stack.named_modules()
            if isinstance(m, nn.Linear) and not n.endswith("linear_nobias_z")]


def apply_recipe(model: nn.Module, recipe: str) -> dict:
    base_trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    info = {"recipe": recipe}
    if recipe == "F":
        return {**info, "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    for p in model.parameters():
        p.requires_grad_(False)
    conf = [(n, p) for n, p in model.confidence_head.named_parameters()
            if not n.startswith("pairformer_stack.") and f"confidence_head.{n}" in base_trainable]
    for _, p in conf:
        p.requires_grad_(True)
    if recipe == "T":
        for n, p in model.pairformer_stack.named_parameters():
            p.requires_grad_(f"pairformer_stack.{n}" in base_trainable)
    elif recipe == "L":
        r, alpha = int(os.environ.get("FT_LORA_R", "8")), float(os.environ.get("FT_LORA_ALPHA", "16"))
        targets = lora_targets(model)
        for _, m in targets:
            parametrize.register_parametrization(m, "weight", LoRA(m.out_features, m.in_features, r, alpha).to(m.weight.device))
            m.parametrizations.weight.original.requires_grad_(False)
        info.update(lora_layers=len(targets), lora_r=r, lora_alpha=alpha,
                    lora_params=sum(p.numel() for n, p in model.named_parameters() if n.endswith((".A", ".B"))))
    else:
        raise ValueError(recipe)
    info["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info["confidence_params"] = sum(p.numel() for _, p in conf)
    return info


def merged_state_dict(model: nn.Module) -> dict:
    """The model's current weights under the base model's key names (LoRA folded in: W + scale * B @ A)."""
    sd = {}
    for k, v in model.state_dict().items():
        if k.endswith(".parametrizations.weight.original"):
            path = k[: -len(".parametrizations.weight.original")]
            sd[path + ".weight"] = model.get_submodule(path).weight.detach().clone()
        elif ".parametrizations.weight." not in k:
            sd[k] = v.detach().clone()
    return sd


def main() -> None:
    import runner.train as rt
    from runner.ema import EMAWrapper

    recipe = os.environ["FT_RECIPE"]

    class TrainableEMA(EMAWrapper):
        """Protenix's EMA, updating only trainable parameters. The stock update rewrites frozen ones as
        (1 - d) * x + d * x, which drifts by float rounding (up to 5.7e-6 after 20 steps in Phase A)."""

        def update(self) -> None:
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    self.shadow[name] = ((1.0 - self.decay) * param.data + self.decay * self.shadow[name]).clone()

    class FTTrainer(rt.AF3Trainer):
        def try_load_checkpoint(self) -> None:
            super().try_load_checkpoint()
            model = self.raw_model
            self.base_keys = set(model.state_dict())
            assert self.configs.get("ema_decay", -1) > 0, "the PREREG evaluates EMA weights"
            probe = None
            if recipe == "L":
                probe = {n: m.weight.detach().clone() for n, m in lora_targets(model)[:3]}
            info = apply_recipe(model, recipe)
            if probe:  # step 0 equals the base model (B = 0)
                for n, m in lora_targets(model)[:3]:
                    assert torch.equal(m.weight.detach(), probe[n]), f"LoRA not identity at step 0: {n}"
            params = [p for p in self.model.parameters() if p.requires_grad]
            a = self.configs.adam
            self.optimizer = torch.optim.Adam([{"params": params, "lr": self.configs.lr}], lr=self.configs.lr,
                                              weight_decay=a.weight_decay, betas=(a.beta1, a.beta2))
            self.init_scheduler()
            if self.configs.get("ema_decay", -1) > 0:
                self.ema_wrapper = TrainableEMA(self.model, self.configs.ema_decay)
                self.ema_wrapper.register()
            info["optimizer_params"] = sum(p.numel() for p in params)
            self.print("FT_RECIPE " + json.dumps(info))
            if self.configs.base_dir:
                os.makedirs(self.configs.base_dir, exist_ok=True)
                with open(os.path.join(self.configs.base_dir, "ft_recipe.json"), "w") as f:
                    json.dump(info, f)

        def save_checkpoint(self, ema_suffix: str = "") -> None:
            if not ema_suffix:  # raw weights are not evaluated (PREREG) and not kept
                return
            sd = merged_state_dict(self.raw_model)
            assert set(sd) == self.base_keys, "merged keys differ from the base model's"
            path = f"{self.checkpoint_dir}/{self.step}{ema_suffix}.pt"
            torch.save({"model": sd, "step": self.step, "recipe": recipe}, path)
            self.print(f"Saved merged EMA checkpoint to {path}")

    rt.AF3Trainer = FTTrainer
    rt.main()


if __name__ == "__main__":
    main()
