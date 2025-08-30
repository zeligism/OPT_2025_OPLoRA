import torch

DEBUG = False
printed_once = set()


def safe_inv(matrix, eps=1e-8):
    try:
        matrix_inv = torch.linalg.inv(matrix)
    except torch._C._LinAlgError:
        global printed_once
        from logging import warning
        warning_msg = "Error inverting matrix!!!"
        if warning_msg not in printed_once:
            warning(warning_msg)
            printed_once.add(warning_msg)
        # resort to identity when inverse fails
        matrix_inv = torch.eye(matrix.shape[0]).to(matrix)

    return matrix_inv


def _solve(A: torch.Tensor, B: torch.Tensor, inv_free: bool, eps: float = 1e-6) -> torch.Tensor:
    if inv_free:
        n = A.shape[-1]
        I = torch.eye(n).to(A)
        L, info = torch.linalg.cholesky_ex(A + I.mul(eps))
        if int(info) == 0:
            return torch.cholesky_solve(B, L)
        # Fallback
        return torch.linalg.solve(A, B)

    return torch.linalg.inv(A) @ B


def _solve_sqrt(A: torch.Tensor, B: torch.Tensor, inv_free: bool) -> torch.Tensor:
    return _solve(sqrtm_newton_schulz(A), B, inv_free=inv_free)


# @torch.jit.script
def sqrtm_newton_schulz(A: torch.Tensor, num_iters: int = 6, eps: float = 1e-6) -> torch.Tensor:
    """
    Fast matrix square-root via Newton-Schulz iteration.
    (By GPT-5)
    Args
    ----
    A : (..., n, n)  Symmetric positive-definite (SPD) or at least
                     with eigenvalues in the open right-half plane.
    num_iters : int  Number of NS iterations (5-8 is usually enough).
    eps : float      Jitter added to the diagonal when A is close to
                     singular to keep things stable.

    Returns
    -------
    (..., n, n)  Matrix square-root of A.
    """

    # Add a tiny ridge if the input might be poorly conditioned
    if eps > 0:
        eye = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)
        A = A + eps * eye

    # Frobenius-norm scaling (Higham 1986) – improves convergence
    normA = A.flatten(-2).norm(p=2, dim=-1)  # (...,)
    Y = A / normA[..., None, None].add(eps)      # (..., n, n)
    I = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)
    I = I.expand_as(Y)
    Z = I.clone()

    for _ in range(num_iters):
        # Newton–Schulz transform
        T = 0.5 * (3.0 * I - Z @ Y)   # (..., n, n)
        Y = Y @ T                     # (..., n, n)
        Z = T @ Z                     # (..., n, n)

    return Y * torch.sqrt(normA)[..., None, None]   # rescale


@torch.no_grad()
def precond_lora_grad_(
    weight_in: torch.Tensor,
    weight_out: torch.Tensor,
    lmbd: float = 0.0,
    lmbd_in: float = 0.0,  # TODO: remove
    lmbd_out: float = 0.0,  # TODO: remove
    inv_free: bool = True,
) -> None:

    # Handle choice of weight decay param
    lmbd_in = max(lmbd_in, lmbd)
    lmbd_out = max(lmbd_out, lmbd)

    eye_r = torch.eye(weight_in.shape[0]).to(weight_in)

    if weight_in.grad is not None:
        weight_in.grad = _solve(
            weight_out.T @ weight_out + eye_r.mul(lmbd_in),
            weight_in.grad,
            inv_free=inv_free
        )
    if weight_out.grad is not None:
        weight_out.grad = _solve(
            weight_in @ weight_in.T + eye_r.mul(lmbd_out),
            weight_out.grad.T,
            inv_free=inv_free
        ).T


@torch.jit.script
def low_rank_sum(
    factors: list[tuple[torch.Tensor, torch.Tensor]],
    coefficients: list[float],
    start_turn: str = "in",
    num_iters: int = 1,
    lmbd: float = 0.0,
    lmbd_in: float = 0.0,  # TODO: remove
    lmbd_out: float = 0.0,  # TODO: remove
    tol: float = 0.0,  # TODO: test
    mix: float = 0.0,  # TODO: remove
    inv_free: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:

    # Handle choice of weight decay param
    lmbd_in = max(lmbd_in, lmbd)
    lmbd_out = max(lmbd_out, lmbd)

    assert len(factors) >= 2, "factors must be a list of at least two tuples"
    assert len(factors) == len(coefficients), "coefficients must match the number of factors"

    # Pay extra attention to the _t suffix, these are the lookahead weights
    weight_in, weight_out = factors[0]
    weight_in_t, weight_out_t = weight_in.clone(), weight_out.clone()
    eye_r = torch.eye(weight_in_t.shape[0]).to(weight_in_t)

    for i in range(int(2 * num_iters)):
        prev_in  = weight_in_t.clone()
        prev_out = weight_out_t.clone()

        if start_turn == "in" and i % 2 == 0 or start_turn == "out" and i % 2 == 1:
            # ---------- Weight in ---------- #
            sum_in = weight_in.mul(lmbd_in)
            for coeff, (factor_in, factor_out) in zip(coefficients, factors):
                sum_in.add_((weight_out_t.T @ factor_out) @ factor_in, alpha=coeff)
            weight_in_sol = _solve(weight_out_t.T @ weight_out_t + eye_r.mul(lmbd_in), sum_in, inv_free=inv_free)
            weight_in_t = mix * weight_in_t + (1.0 - mix) * weight_in_sol

        else:
            # ---------- Weight out ---------- #
            sum_out = weight_out.mul(lmbd_out)
            for coeff, (factor_in, factor_out) in zip(coefficients, factors):
                sum_out.add_(factor_out @ (factor_in @ weight_in_t.T), alpha=coeff)
            weight_out_sol = _solve(weight_in_t @ weight_in_t.T + eye_r.mul(lmbd_out), sum_out.T, inv_free=inv_free).T
            weight_out_t = mix * weight_out_t + (1.0 - mix) * weight_out_sol

        # ---- Early stop ----
        if tol > 0:
            rel_change = max(
                (weight_in_t - prev_in).norm()  / (prev_in.norm() + 1e-12),
                (weight_out_t - prev_out).norm() / (prev_out.norm() + 1e-12),
            )
            if rel_change < tol:
                break

    return weight_in_t, weight_out_t


@torch.jit.script
def scaled_low_rank_sum(
    factors: list[tuple[torch.Tensor, torch.Tensor]],
    coefficients: list[float],
    metrics: tuple[torch.Tensor, torch.Tensor],
    start_turn: str = "in",
    num_iters: int = 1,
    lmbd: float = 0.0,
    inv_free: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:

    lmbd_in = lmbd_out = lmbd
    assert len(factors) >= 2, "factors must be a list of at least two tuples"
    assert len(factors) == len(coefficients), "coefficients must match the number of factors"

    # Pay extra attention to the _t suffix, these are the lookahead weights
    weight_in, weight_out = factors[0]
    # input, grad_output_T = factors[1]
    # _, lr = coefficients
    weight_in_t, weight_out_t = weight_in.clone(), weight_out.clone()
    eye_r = torch.eye(weight_in_t.shape[0]).to(weight_in_t)
    metric_in, metric_out = metrics

    # # grad = grad_output_T @ input
    # pinput = _solve(metric_in, input.T, inv_free=inv_free).T
    # pgrad_output_T = _solve(metric_out, grad_output_T, inv_free=inv_free)
    pfactors = [
        (
            _solve(metric_in, factor_in.T, inv_free=inv_free).T,
            _solve(metric_out, factor_out, inv_free=inv_free),
        )
        for factor_in, factor_out in factors[1:]
    ]

    for i in range(int(2 * num_iters)):
        if start_turn == "in" and i % 2 == 0 or start_turn == "out" and i % 2 == 1:
            # ---------- Weight in ---------- #
            pivot = weight_in.mul(lmbd_in) + (weight_out_t.T @ metric_out @ weight_out) @ weight_in
            for coeff, (factor_in, factor_out), (pfactor_in, pfactor_out) in zip(coefficients[1:], factors[1:], pfactors):
                pivot.add_(
                    (weight_out_t.T @ factor_out) @ pfactor_in,
                    alpha=coeff
                )
            weight_in_t = _solve(
                weight_out_t.T @ metric_out @ weight_out_t + eye_r.mul(lmbd_in),
                # pivot.add((weight_out_t.T @ grad_output_T) @ pinput, alpha=lr),
                pivot,
                inv_free=inv_free
            )

        else:
            # ---------- Weight out ---------- #
            pivot = weight_out.mul(lmbd_out) + weight_out @ (weight_in @ metric_in @ weight_in_t.T)
            for coeff, (factor_in, factor_out), (pfactor_in, pfactor_out) in zip(coefficients[1:], factors[1:], pfactors):
                pivot.add_(
                    pfactor_out @ (factor_in @ weight_in_t.T),
                    alpha=coeff
                )
            weight_out_t = _solve(
                weight_in_t @ metric_in @ weight_in_t.T + eye_r.mul(lmbd_out),
                # pivot.add(pgrad_output_T @ (input @ weight_in_t.T), alpha=lr).T,
                pivot.T,
                inv_free=inv_free
            ).T

    return weight_in_t, weight_out_t


def naive_orthogonalize(G) -> torch.Tensor:
    U, S, Vt = torch.linalg.svd(G, full_matrices=False)
    return U, Vt