
# python -m src.run_simple_optimizer dataset=linear model=linear num_epochs=70 identifier=hello optimizer=sgd lr=0.1 momentum=0.75 method=oplora_1
# python -m src.run_simple_optimizer dataset=linear model=linear num_epochs=70 identifier=hello optimizer=sgd lr=0.5 method=oplora_1 oplora_config.scaled=True oplora_config.beta1=0.6 oplora_config.beta2=0.9995
# python -m src.run_simple_optimizer dataset=linear model=linear num_epochs=70 identifier=hello optimizer=sgd lr=0.5 method=oplora_1 oplora_config.scaled=True oplora_config.beta1=0.75 oplora_config.beta2=0.999
# python -m src.run_simple_optimizer dataset=mnist model=lenet5 num_epochs=20 identifier=hello optimizer=sgd lr=0.01 momentum=0.9 method=oplora_1
# python -m src.run_simple_optimizer dataset=mnist model=lenet5 num_epochs=20 identifier=hello optimizer=sgd lr=0.05 method=oplora_1 oplora_config.scaled=True oplora_config.beta1=0.0 oplora_config.beta2=0.999 oplora_config.damping=0.1 oplora_config.metric_type=dense
# python -m src.run_simple_optimizer dataset=mnist model=patchmlp num_epochs=11 identifier=hello optimizer=sgd lr=0.02 momentum=0.9 method=oplora_0 oplora_config.lmbd=1e-1

import logging
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim

from .utils import _solve, safe_inv, low_rank_sum, scaled_low_rank_sum, naive_orthogonalize, sqrtm_newton_schulz, precond_lora_grad_

logger = logging.getLogger(__name__)
logger.level = logging.DEBUG

COMBINED_SUBSPACE_ITERATION = True
RANK_MULTIPLIER = 1.0
USE_MOMENTUM_RESIDUAL = False
INV_FREE = True


class OPLoraOptimizerBase(optim.Optimizer):
    def __init__(self, model, defaults):

        self.model = model
        super().__init__(self.model.parameters(), defaults)

        self.lora_modules: dict[str, nn.Module] = {}
        self.other_parameters: dict[str, nn.Parameter] = {}
        self.inputs: dict[nn.Module, torch.Tensor] = {}
        self.grad_outputs: dict[nn.Module, torch.Tensor] = {}
        self.is_stale_grad_outputs: defaultdict[nn.Module, bool] = defaultdict(lambda: True)

        # Initialize the model and its parameters
        other_parameters_set = set(self.model.parameters())
        for name, module in self.model.named_modules():
            name = "self" + (f".{name}" if name != "" else "")
            if OPLoraOptimizer._is_lora_module(module):
                logger.debug(f"Found LoRA module: {name}")
                # Register hooks to save inputs and gradients
                self.lora_modules[name] = module
                module.register_forward_pre_hook(self._save_input)
                module.register_full_backward_hook(self._save_grad_output)
                # Remove from other parameters
                weight_in, weight_out = OPLoraOptimizer.get_lora_weights(module)
                other_parameters_set -= set([weight_in, weight_out])
                self._init_buffers(weight_in, weight_out)  # XXX: remove, init at first step
            else:
                logger.debug(f"Skipping non-LoRA module: {name}")

        for name, param in self.model.named_parameters():
            if param in other_parameters_set and param.requires_grad:
                self.other_parameters[name] = param

    def _init_buffers(self, weight_in, weight_out):
        pass

    @staticmethod
    def _is_lora_module(module):
        # TODO: This is a hack to identify LoRA modules. Is there a better way?
        return hasattr(module, 'lora_A') and hasattr(module, 'lora_B')

    @staticmethod
    def get_lora_weights(module):
        assert OPLoraOptimizer._is_lora_module(module), "Module is not a LoRA module"
        weight_in = module.lora_A
        weight_out = module.lora_B
        weight_in = getattr(weight_in, "default", weight_in)
        weight_out = getattr(weight_out, "default", weight_out)
        weight_in = getattr(weight_in, "weight", weight_in)
        weight_out = getattr(weight_out, "weight", weight_out)
        return weight_in, weight_out

    def _save_input(self, module, input):
        """
        Save the input to the module for later use in the optimizer step.
        Whenever an input is passed in grad mode, we save it and mark the grad output as stale.
        """
        if torch.is_grad_enabled():
            if len(input) > 1:
                logger.warning(f"Module {module} received multiple inputs, using the first one.")
            input = input[0]
            self.inputs[module] = input.contiguous().view(-1, input.shape[-1]).clone().detach()
            self.is_stale_grad_outputs[module] = True

    def _save_grad_output(self, module, grad_input, grad_output):
        """
        Save the gradient output to the module for later use in the optimizer step.
        grad_output becomes stale when a new input is saved.
        """
        if self.is_stale_grad_outputs[module]:
            if len(grad_output) > 1:
                logger.warning(f"Module {module} received multiple grad outputs, using the first one.")
            grad_output = grad_output[0]
            self.grad_outputs[module] = grad_output.view(-1, grad_output.shape[-1]).clone().detach()
            self.is_stale_grad_outputs[module] = False

    @staticmethod
    @torch.no_grad()
    def infer_clip_scale(weight_in, weight_out, input, grad_output):
        if weight_in.grad is None:
            return None
        # Infer gradient clipping scale from (clipped) grad
        effective_norm = torch.norm(weight_in.grad).item()
        true_norm = torch.norm((weight_out.T @ grad_output.T) @ input).item()
        # effective_norm = torch.norm(weight_in.grad).div(weight_in.norm().add(1e-12)).item()
        # true_norm = torch.norm(grad_output.T @ input).item()
        return effective_norm / true_norm if true_norm > 1e-12 else 1.0

    @torch.no_grad()
    def sgd_step_(self, param, lr, momentum=0.0, dampening=0.0, weight_decay=0.0):
        if param.grad is None:
            return
        g = param.grad
        if momentum > 0.0:
            pstate = self.state[param]
            if "momentum_buffer" not in pstate:
                pstate["momentum_buffer"] = param.grad.clone().detach()
            else:
                pstate["momentum_buffer"].mul_(momentum).add_(param.grad, alpha=1.0 - dampening)
            g = pstate["momentum_buffer"]
        if weight_decay > 0.0:
            param.sub_(param, alpha=lr * weight_decay)
        param.sub_(g, alpha=lr)

    @torch.no_grad()
    def adam_step_(self, param, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        if param.grad is None:
            return
        pstate = self.state[param]
        if "exp_avg" not in pstate:
            pstate["exp_avg"] = torch.zeros_like(param)
        if "exp_avg_sq" not in pstate:
            pstate["exp_avg_sq"] = torch.zeros_like(param)
        exp_avg, exp_avg_sq = pstate["exp_avg"], pstate["exp_avg_sq"]
        exp_avg.mul_(betas[0]).add_(param.grad, alpha=1 - betas[0])
        exp_avg_sq.mul_(betas[1]).addcmul_(param.grad, param.grad, value=1 - betas[1])
        denom = exp_avg_sq.sqrt().add_(eps)
        pstate["step"] = pstate.get("step", 0) + 1
        bias_correction1 = 1 - betas[0] ** pstate["step"]
        bias_correction2 = 1 - betas[1] ** pstate["step"]
        step_size = lr * (bias_correction2 ** 0.5) / bias_correction1
        if weight_decay > 0.0:
            param.sub_(param, alpha=lr * weight_decay)
        param.addcdiv_(exp_avg, denom, value=-step_size)


# ================================================================
# ====================== OPLoRA Optimizers ======================
# ================================================================

class OPLoraOptimizer(OPLoraOptimizerBase):
    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 0.001,
        lookahead_iters: int = 1,
        lmbd: float = 1e-2,
        lmbd_momentum: float | None = None,  # XXX: remove this?
        momentum: float = 0.0,
        dampening: float = 0.0,  # XXX: might not be necessary
        use_momentum_residual: bool = USE_MOMENTUM_RESIDUAL,
        rank_multiplier: float = RANK_MULTIPLIER,
        start_turn: str = "in",  # XXX: might not be necessary
    ) -> None:
        # sanity checks
        assert lr > 0.0
        assert lookahead_iters >= 1
        assert lmbd >= 0.0

        defaults = dict(
            lr=lr,
            lookahead_iters=lookahead_iters,
            lmbd=lmbd,
            lmbd_momentum=lmbd if lmbd_momentum is None else lmbd_momentum,
            momentum=momentum,
            dampening=dampening,
            use_momentum_residual=use_momentum_residual,
            rank_multiplier=rank_multiplier,
            start_turn=start_turn,
        )
        super().__init__(model, defaults)

    def _init_buffers(self, weight_in, weight_out):
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]

        if "momentum_factor" in pstate_in and "momentum_factor" in pstate_out:
            return

        # Initialize low-rank buffer of full momentum (i.e., momentum of grad_weight)
        momentum_rank = round(weight_in.shape[0] * self.defaults["rank_multiplier"])
        pstate_in["momentum_factor"] = torch.randn(momentum_rank, weight_in.shape[1]).to(weight_in)
        pstate_out["momentum_factor"] = torch.zeros(weight_out.shape[0], momentum_rank).to(weight_out)

        if self.defaults["use_momentum_residual"]:
            res_rank = weight_out.shape[0]
            pstate_in["momentum_residual_factor"] = torch.randn(res_rank, weight_in.shape[1]).to(weight_in)
            pstate_out["momentum_residual_factor"] = torch.zeros(weight_out.shape[0], res_rank).to(weight_out)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]
        lr = group["lr"]
        momentum = group["momentum"]
        dampening = group["dampening"]
        # group["step"] = group.get("step", 0) + 1
        # self.defaults["lmbd"] = max(1e-6 / lr, self.defaults["lmbd"] * (1 / group["step"]))

        # OPLoRA + momentum step
        for name, module in self.lora_modules.items():
            input = self.inputs.pop(module, None)
            grad_output = self.grad_outputs.pop(module, None)
            self.is_stale_grad_outputs[module] = True

            weight_in, weight_out = OPLoraOptimizer.get_lora_weights(module)

            if input is None or grad_output is None:
                if weight_in.grad is None or weight_out.grad is None:
                    continue
                logger.warning(f"Fallback SGD step on {name} since one of inputs or gradients are missing!")
                self.sgd_step_(weight_in, lr)
                self.sgd_step_(weight_out, lr)
                continue

            input, grad_output = input.to(weight_in.dtype), grad_output.to(weight_in.dtype)
            if (s := self.infer_clip_scale(weight_in, weight_out, input, grad_output)) is not None:
                # TODO: proper gradient clipping
                grad_output *= s

            # Step
            if COMBINED_SUBSPACE_ITERATION and momentum > 0.0:
                self.subspace_iteration_step_combined(
                    weight_in, weight_out, input, grad_output, lr, momentum=momentum, dampening=dampening
                )
            else:
                self.subspace_iteration_step(
                    weight_in, weight_out, input, grad_output, lr, momentum=momentum, dampening=dampening
                )

            # Update momentum
            self.update_lowrank_momentum(
                weight_in, weight_out, input, grad_output, momentum, dampening=dampening
            )

        # SGD + momentum step for other parameters
        for name, param in self.other_parameters.items():
            self.sgd_step_(param, lr, momentum=momentum, dampening=dampening)

        return loss

    def subspace_iteration_step(self, weight_in, weight_out, input, grad_output, lr, momentum=0.0, dampening=0.0):
        # Preconditioned low-rank gradient descent
        weight_in_t, weight_out_t = low_rank_sum(
            factors=(
                (weight_in, weight_out),  # weight = weight_out @ weight_in
                (input, grad_output.T),  # grad_weight = grad_output^T @ input
            ),
            coefficients=(1.0, -lr * (1 - dampening)),
            num_iters=self.defaults["lookahead_iters"],
            lmbd=lr * self.defaults["lmbd"],
            inv_free=INV_FREE,
        )
        weight_in.copy_(weight_in_t)
        weight_out.copy_(weight_out_t)

        # Preconditioned low-rank momentum
        if momentum > 0.0:
            buf_factor_in = self.state[weight_in]["momentum_factor"]
            buf_factor_out = self.state[weight_out]["momentum_factor"]
            rank = weight_in.shape[0]
            eye = torch.eye(rank).mul(lr * self.defaults["lmbd"]).to(weight_in_t)
            precond_in = safe_inv(weight_out_t.T @ weight_out_t + eye) @ weight_out_t.T
            precond_out = weight_in_t.T @ safe_inv(weight_in_t @ weight_in_t.T + eye)
            weight_in.sub_(
                (precond_in @ buf_factor_out) @ buf_factor_in,
                alpha=lr * momentum
            )
            weight_out.sub_(
                buf_factor_out @ (buf_factor_in @ precond_out),
                alpha=lr * momentum
            )

    def subspace_iteration_step_combined(self, weight_in, weight_out, input, grad_output, lr, momentum=0.0, dampening=0.0):
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]
        buf_factor_in = pstate_in["momentum_factor"]
        buf_factor_out = pstate_out["momentum_factor"]

        # Preconditioned low-rank momentum
        weight_in_t, weight_out_t = low_rank_sum(
            factors=(
                (weight_in, weight_out),  # weight = weight_out @ weight_in
                (input, grad_output.T),  # grad_weight = grad_output^T @ input
                (buf_factor_in, buf_factor_out),  # buf = buf_factor_in @ buf_factor_out
                # (Vt, U),
            ),
            coefficients=(1.0, -lr * (1 - dampening), -lr * momentum),
            # coefficients=(1.0, -lr),
            num_iters=self.defaults["lookahead_iters"],
            lmbd=lr * self.defaults["lmbd"],
            inv_free=INV_FREE,
        )
        weight_in.copy_(weight_in_t)
        weight_out.copy_(weight_out_t)

    def update_lowrank_momentum(self, weight_in, weight_out, input, grad_output, momentum, dampening=0.0):
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]
        buf_factor_in = pstate_in["momentum_factor"]
        buf_factor_out = pstate_out["momentum_factor"]

        if not self.defaults["use_momentum_residual"]:
            # low_rank_momentum <- alpha * low_rank_momentum + grad_weight
            buf_factor_in_next, buf_factor_out_next = low_rank_sum(
                factors=[
                    (buf_factor_in, buf_factor_out),
                    (input, grad_output.T),
                ],
                coefficients=[momentum, 1.0 - dampening],
                num_iters=self.defaults["lookahead_iters"],
                lmbd=self.defaults["lr"] * self.defaults["lmbd_momentum"],
                inv_free=INV_FREE,
            )
            buf_factor_in.copy_(buf_factor_in_next)
            buf_factor_out.copy_(buf_factor_out_next)

        else:
            res_factor_in = pstate_in["momentum_residual_factor"]
            res_factor_out = pstate_out["momentum_residual_factor"]
            # low_rank_momentum <- alpha * low_rank_momentum + grad_weight + residual
            buf_factor_in_next, buf_factor_out_next = low_rank_sum(
                factors=[
                    (buf_factor_in, buf_factor_out),
                    (input, grad_output.T),
                    (res_factor_in, res_factor_out)
                ],
                coefficients=[momentum, 1.0 - dampening, 1.0],
                num_iters=self.defaults["lookahead_iters"],
                lmbd=self.defaults["lr"] * self.defaults["lmbd_momentum"],
                inv_free=INV_FREE,
            )
            # residual <- residual + alpha * low_rank_momentum + grad_weight - low_rank_momentum_next
            res_factor_in_next, res_factor_out_next = low_rank_sum(
                factors=[
                    (res_factor_in, res_factor_out),
                    (buf_factor_in, buf_factor_out),
                    (input, grad_output.T),
                    (buf_factor_in_next, buf_factor_out_next),
                ],
                coefficients=(1.0, momentum, 1.0, -1.0),
                num_iters=self.defaults["lookahead_iters"],
                lmbd=self.defaults["lr"] * self.defaults["lmbd_momentum"],
                inv_free=INV_FREE,
            )
            buf_factor_in.copy_(buf_factor_in_next)
            buf_factor_out.copy_(buf_factor_out_next)
            res_factor_in.copy_(res_factor_in_next)
            res_factor_out.copy_(res_factor_out_next)


class OPLoraOptimizerProj(OPLoraOptimizerBase):
    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 0.001,
        lookahead_iters: int = 1,
        lmbd: float = 1e-2,
        lmbd_momentum: float | None = None,
        momentum: float = 0.0,
        dampening: float = 0.0,
        start_turn: str = "in",
    ) -> None:
        # sanity checks
        assert lr > 0.0
        assert lookahead_iters >= 1
        assert lmbd >= 0.0
        defaults = dict(
            lr=lr,
            lookahead_iters=lookahead_iters,
            lmbd=lmbd,
            lmbd_momentum=lmbd_momentum or lmbd,
            momentum=momentum,
            dampening=dampening,
            start_turn=start_turn,
        )
        super().__init__(model, defaults)

    def _init_buffers(self, weight_in, weight_out):
        return

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]
        lr = group["lr"]
        momentum = group.get("momentum", 0.0)
        dampening = group.get("dampening", 0.0)

        # OPLoRA + momentum step
        for name, module in self.lora_modules.items():
            input = self.inputs.pop(module, None)
            grad_output = self.grad_outputs.pop(module, None)
            self.is_stale_grad_outputs[module] = True

            weight_in, weight_out = OPLoraOptimizer.get_lora_weights(module)

            if input is None or grad_output is None:
                if weight_in.grad is None or weight_out.grad is None:
                    continue
                logger.warning(f"Fallback SGD step on {name} since one of inputs or gradients are missing!")
                self.sgd_step_(weight_in, lr)
                self.sgd_step_(weight_out, lr)
                continue

            input, grad_output = input.to(weight_in.dtype), grad_output.to(weight_in.dtype)
            if (s := self.infer_clip_scale(weight_in, weight_out, input, grad_output)) is not None:
                grad_output *= s

            # Preconditioned low-rank gradient descent
            weight_in_t, weight_out_t = low_rank_sum(
                factors=(
                    (weight_in, weight_out),  # weight = weight_out @ weight_in
                    (input, grad_output.T),  # grad_weight = grad_output^T @ input
                ),
                coefficients=(1.0, -lr * (1 - dampening)),
                num_iters=self.defaults["lookahead_iters"],
                lmbd=lr * self.defaults["lmbd"],
                inv_free=INV_FREE,
            )
            weight_in.copy_(weight_in_t)
            weight_out.copy_(weight_out_t)

            self.proj_momentum_and_apply(
                weight_in, weight_out, input, grad_output, lr, momentum, dampening=dampening
            )

        # SGD + momentum step for other parameters
        for name, param in self.other_parameters.items():
            self.sgd_step_(param, lr, momentum=momentum, dampening=dampening)

        return loss

    def proj_momentum_and_apply(self, weight_in, weight_out, input, grad_output, lr, momentum, dampening=0.0):
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]

        # Compute preconditioned gradients
        eye = torch.eye(weight_in.shape[0]).mul(lr * self.defaults["lmbd"]).to(weight_in)
        precond_in = _solve(weight_out.T @ weight_out + eye, weight_out.T, inv_free=INV_FREE)
        precond_out = _solve(weight_in @ weight_in.T + eye, weight_in, inv_free=INV_FREE).T
        grad_weight_in = (precond_in @ grad_output.T) @ input
        grad_weight_out = grad_output.T @ (input @ precond_out)

        if "prev" not in pstate_in and "prev" not in pstate_out:
            pstate_in["momentum_buffer"] = grad_weight_in.clone().detach()
            pstate_out["momentum_buffer"] = grad_weight_out.clone().detach()
            pstate_in["prev"] = weight_in.clone().detach()
            pstate_out["prev"] = weight_out.clone().detach()
            return

        # Project momentum
        buf_in, buf_out = pstate_in["momentum_buffer"], pstate_out["momentum_buffer"]
        prev_in, prev_out = pstate_in["prev"], pstate_out["prev"]
        proj_buf_in = (precond_in @ prev_out) @ buf_in
        proj_buf_out = buf_out @ (prev_in @ precond_out)
        buf_in.copy_(
            proj_buf_in.mul(momentum).add_(grad_weight_in, alpha=1.0 - dampening)
        )
        buf_out.copy_(
            proj_buf_out.mul(momentum).add_(grad_weight_out, alpha=1.0 - dampening)
        )
        pstate_in["prev"] = weight_in.clone().detach()
        pstate_out["prev"] = weight_out.clone().detach()

        # Apply
        weight_in.sub_(proj_buf_in, alpha=lr * momentum)
        weight_out.sub_(proj_buf_out, alpha=lr * momentum)


# ================================================================
# =================== Scaled OPLoRA Optimizers ===================
# ================================================================

class ScaledOPLoraOptimizer(OPLoraOptimizerBase):
    METRIC_TYPES = ("dense", "diagonal", "lowrank")

    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 0.001,
        lookahead_iters: int = 1,
        lmbd: float = 0.01,
        betas: float = (0.9, 0.999),
        damping: float = 0.1,
        metric_type: str = "lowrank",
        kfac_metric: bool = True,
        sqrt_metric: bool = False,
        loss_reduction: str = "mean",
        rank_multiplier: float = RANK_MULTIPLIER,
        start_precondition_step: int = 0,
    ) -> None:
        # sanity checks
        assert lr > 0.0
        assert lookahead_iters >= 1
        assert lmbd >= 0.0
        assert metric_type in self.METRIC_TYPES
        defaults = dict(
            lr=lr,
            lookahead_iters=lookahead_iters,
            lmbd=lmbd,
            betas=betas,
            damping=damping,
            kfac_metric=kfac_metric,
            sqrt_metric=sqrt_metric,
            metric_type=metric_type,
            loss_reduction=loss_reduction,
            rank_multiplier=rank_multiplier,
            start_precondition_step=start_precondition_step,
        )
        super().__init__(model, defaults)

    def _init_buffers(self, weight_in, weight_out):
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]
        group = self.param_groups[0]

        if "metric" in pstate_in and "metric" in pstate_out:
            return

        if group["metric_type"] == "dense":
            pstate_in["metric"] = torch.eye(weight_in.shape[1]).to(weight_in)
            pstate_out["metric"] = torch.eye(weight_out.shape[0]).to(weight_out)
        elif group["metric_type"] == "diagonal":
            pstate_in["metric"] = torch.ones(weight_in.shape[1]).to(weight_in)
            pstate_out["metric"] = torch.ones(weight_out.shape[0]).to(weight_out)
        elif group["metric_type"] == "lowrank":
            metric_rank = round(weight_in.shape[0] * self.defaults["rank_multiplier"])
            pstate_in["metric_A"] = torch.randn(metric_rank, weight_in.shape[1]).to(weight_in)
            pstate_in["metric_B"] = pstate_in["metric_A"].T.clone().detach().div(metric_rank)
            pstate_out["metric_A"] = torch.randn(metric_rank, weight_out.shape[0]).to(weight_out)
            pstate_out["metric_B"] = pstate_out["metric_A"].T.clone().detach().div(metric_rank)
        else:
            raise ValueError(f"Unknown metric type: {group['metric_type']}")

        momentum_rank = round(weight_in.shape[0] * self.defaults["rank_multiplier"])
        pstate_in["momentum_factor"] = torch.randn(momentum_rank, weight_in.shape[1]).to(weight_in)
        pstate_out["momentum_factor"] = torch.zeros(weight_out.shape[0], momentum_rank).to(weight_out)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]
        lr = group["lr"]
        beta1, beta2 = group["betas"]
        group["step"] = group.get("step", 0) + 1

        # OPLoRA
        for name, module in self.lora_modules.items():
            input = self.inputs.pop(module, None)
            grad_output = self.grad_outputs.pop(module, None)
            self.is_stale_grad_outputs[module] = True

            weight_in, weight_out = OPLoraOptimizer.get_lora_weights(module)

            if input is None or grad_output is None:
                if weight_in.grad is None or weight_out.grad is None:
                    continue
                logger.warning(f"Fallback SGD step on {name} since one of inputs or gradients are missing!")
                self.sgd_step_(weight_in, lr)
                self.sgd_step_(weight_out, lr)
                continue

            input, grad_output = input.to(weight_in.dtype), grad_output.to(weight_in.dtype)
            if (s := self.infer_clip_scale(weight_in, weight_out, input, grad_output)) is not None:
                grad_output *= s

            metric_in, metric_out = self.compute_metrics_and_update(
                weight_in, weight_out, input, grad_output
            )

            if group["step"] < group["start_precondition_step"]:
                self.adam_step_(weight_in, lr, betas=(beta1, beta2))
                self.adam_step_(weight_out, lr, betas=(beta1, beta2))
                if group["step"] == group["start_precondition_step"] - 1:
                    pass  # TODO: delete stats?
                continue

            # Scaled OPLoRA step
            buf_factor_in = self.state[weight_in]["momentum_factor"]
            buf_factor_out = self.state[weight_out]["momentum_factor"]
            weight_in_t, weight_out_t = scaled_low_rank_sum(
                factors=[
                    (weight_in, weight_out),  # weight = weight_out @ weight_in
                    (input, grad_output.T),  # grad_weight = grad_output^T @ input
                    (buf_factor_in, buf_factor_out),
                ],
                coefficients=[1.0, -lr * (1.0 - beta1), -lr * beta1],
                metrics=(metric_in, metric_out),
                num_iters=group["lookahead_iters"],
                lmbd=lr * group["lmbd"],
                inv_free=INV_FREE,
            )
            weight_in.copy_(weight_in_t)
            weight_out.copy_(weight_out_t)

            # Update low-rank momentum, if any
            if beta1 > 0.0:
                self.update_lowrank_exp_avg(weight_in, weight_out, input, grad_output)


        for name, param in self.other_parameters.items():
            # TODO: make other parameters' optimizer step configurable
            self.adam_step_(param, 1e-3, betas=(0.9, 0.999))
            # self.sgd_step_(param, lr, momentum=beta1)

        return loss

    def compute_metrics_and_update(
            self,
            weight_in: torch.Tensor,
            weight_out: torch.Tensor,
            input: torch.Tensor,
            grad_output: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:

        group = self.param_groups[0]
        _, beta2 = group["betas"]
        batch_size = input.shape[0]
        avg_factor = 1.0 / batch_size if group["loss_reduction"] == "sum" else batch_size

        if group["metric_type"] == "dense":
            metric_in = self.state[weight_in]["metric"]
            metric_out = self.state[weight_out]["metric"]

            # Compute EMA of K-FAC or Shampoo-like preconditioners
            if group["kfac_metric"]:
                GtG = input.T @ input / batch_size
                GGt = grad_output.T @ grad_output * avg_factor
            else:
                GtG = input.T @ (grad_output @ grad_output.T) @ input * avg_factor
                GGt = grad_output.T @ (input @ input.T) @ grad_output * avg_factor
            metric_in.mul_(beta2).add_(GtG, alpha=1.0 - beta2)
            metric_out.mul_(beta2).add_(GGt, alpha=1.0 - beta2)

            # Adding a damping term to the metrics is important
            eye_in = torch.eye(metric_in.shape[0]).mul(group["damping"]).to(metric_in)
            eye_out = torch.eye(metric_out.shape[0]).mul(group["damping"]).to(metric_out)
            if group["sqrt_metric"]:
                metric_in = sqrtm_newton_schulz(metric_in.add(eye_in ** 2))
                metric_out = sqrtm_newton_schulz(metric_out.add(eye_out ** 2))
            else:
                metric_in = metric_in.add(eye_in)
                metric_out = metric_out.add(eye_out)

            return metric_in, metric_out

        elif group["metric_type"] == "diagonal":
            metric_in = self.state[weight_in]["metric"]
            metric_out = self.state[weight_out]["metric"]

            # Diagonal metric: just use the diagonal of the outer product
            assert group["kfac_metric"], "Diagonal metric only supports K-FAC metric"
            metric_in.mul_(beta2).add_(input.square().sum(0), alpha=(1.0 - beta2) / batch_size)
            metric_out.mul_(beta2).add_(grad_output.square().sum(0), alpha=(1.0 - beta2) * avg_factor)
            if group["sqrt_metric"]:
                metric_in = metric_in.add(group["damping"] ** 2).sqrt()
                metric_out = metric_out.add(group["damping"] ** 2).sqrt()
            else:
                metric_in = metric_in.add(group["damping"])
                metric_out = metric_out.add(group["damping"])

            # Unnecessary but consistent with dense metric
            # TODO: adjust scaled_low_rank_sum to handle diag metric in vector format
            return torch.diag(metric_in), torch.diag(metric_out)

        elif group["metric_type"] == "lowrank":
            # Low-rank metric: use a low-rank approximation of the K-FAC metric
            assert group["kfac_metric"], "Low-rank metric only supports K-FAC metric"

            metric_in_A, metric_in_B = self.state[weight_in]["metric_A"], self.state[weight_in]["metric_B"]
            metric_out_A, metric_out_B = self.state[weight_out]["metric_A"], self.state[weight_out]["metric_B"]

            metric_in_A_next, metric_in_B_next = low_rank_sum(
                factors=[
                    (metric_in_A, metric_in_B),
                    (input, input.T),
                ],
                coefficients=[beta2, (1 - beta2) / batch_size],
                num_iters=group["lookahead_iters"],
                lmbd=group["lr"] * group["lmbd"],
                inv_free=INV_FREE,
            )
            metric_out_A_next, metric_out_B_next = low_rank_sum(
                factors=[
                    (metric_out_A, metric_out_B),
                    (grad_output, grad_output.T),
                ],
                coefficients=[beta2, (1 - beta2) * avg_factor],
                num_iters=group["lookahead_iters"],
                lmbd=group["lr"] * group["lmbd"],
                inv_free=INV_FREE,
            )

            metric_in_A.copy_(metric_in_A_next)
            metric_in_B.copy_(metric_in_B_next)
            metric_out_A.copy_(metric_out_A_next)
            metric_out_B.copy_(metric_out_B_next)

            metric_in = metric_in_B @ metric_in_A
            metric_out = metric_out_B @ metric_out_A

            # Adding a damping term to the metrics is important
            eye_in = torch.eye(metric_in.shape[0]).mul(group["damping"]).to(metric_in)
            eye_out = torch.eye(metric_out.shape[0]).mul(group["damping"]).to(metric_out)
            if group["sqrt_metric"]:
                metric_in = sqrtm_newton_schulz(metric_in.add(eye_in ** 2))
                metric_out = sqrtm_newton_schulz(metric_out.add(eye_out ** 2))
            else:
                metric_in = metric_in.add(eye_in)
                metric_out = metric_out.add(eye_out)

            return metric_in, metric_out

        else:
            raise ValueError(f"Unknown metric type: {group['metric_type']}")

    def update_lowrank_exp_avg(
            self,
            weight_in,
            weight_out,
            input,
            grad_output
        ):

        buf_factor_in = self.state[weight_in]["momentum_factor"]
        buf_factor_out = self.state[weight_out]["momentum_factor"]
        group = self.param_groups[0]
        beta1, _ = group["betas"]

        buf_factor_in_next, buf_factor_out_next = low_rank_sum(
            factors=[
                (buf_factor_in, buf_factor_out),
                (input, grad_output.T),
            ],
            coefficients=[beta1, 1 - beta1],
            num_iters=group["lookahead_iters"],
            lmbd=group["lr"] * group["lmbd"],
            inv_free=INV_FREE,
        )
        buf_factor_in.copy_(buf_factor_in_next)
        buf_factor_out.copy_(buf_factor_out_next)


# ================================================================
# ================ Preconditioned LoRA Optimizers ================
# ================================================================
class SGDWithPreconditionedLora(OPLoraOptimizerBase):
    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 0.001,
        lmbd: float = 1e-2,
        momentum: float = 0.0,
        dampening: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:

        defaults = dict(
            lr=lr,
            lmbd=lmbd,
            momentum=momentum,
            dampening=dampening,
            weight_decay=weight_decay,
        )
        super().__init__(model, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]
        lr = group["lr"]
        momentum = group["momentum"]
        dampening = group["dampening"]
        weight_decay = group["weight_decay"]

        # OPLoRA + momentum step
        for name, module in self.lora_modules.items():
            weight_in, weight_out = OPLoraOptimizer.get_lora_weights(module)
            precond_lora_grad_(weight_in, weight_out, lmbd=group["lmbd"], inv_free=INV_FREE)
            self.sgd_step_(weight_in, lr, momentum=momentum, dampening=dampening, weight_decay=weight_decay)
            self.sgd_step_(weight_out, lr, momentum=momentum, dampening=dampening, weight_decay=weight_decay)

        # SGD + momentum step for other parameters
        for name, param in self.other_parameters.items():
            self.sgd_step_(param, lr, momentum=momentum, dampening=dampening, weight_decay=weight_decay)

        return loss


class AdamWWithPreconditionedLora(OPLoraOptimizerBase):
    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 0.001,
        lmbd: float = 1e-2,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 1e-4,
    ) -> None:

        defaults = dict(
            lr=lr,
            lmbd=lmbd,
            betas=betas,
            weight_decay=weight_decay,
        )
        super().__init__(model, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]
        lr = group["lr"]
        betas = group["betas"]
        weight_decay = group["weight_decay"]

        # OPLoRA + momentum step
        for name, module in self.lora_modules.items():
            weight_in, weight_out = OPLoraOptimizer.get_lora_weights(module)
            precond_lora_grad_(weight_in, weight_out, lmbd=group["lmbd"], inv_free=INV_FREE)
            self.adam_step_(weight_in, lr, betas=betas, weight_decay=weight_decay)
            self.adam_step_(weight_out, lr, betas=betas, weight_decay=weight_decay)

        # SGD + momentum step for other parameters
        for name, param in self.other_parameters.items():
            self.adam_step_(param, lr, betas=betas, weight_decay=weight_decay)

        return loss