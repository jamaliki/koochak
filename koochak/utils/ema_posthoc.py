from __future__ import annotations

import math
import sys
import warnings
from typing import Dict, Mapping, Optional, Sequence, Tuple, List

import torch


_SREL_MAX = 1.0 / math.sqrt(12.0)


def _check_gamma(gamma: float) -> float:
    g = float(gamma)
    if not math.isfinite(g) or g < 0.0:
        raise ValueError(f"EMA gamma must be finite and nonnegative; got {g}")
    return g


def _snapshot_kernel_inner(g1: float, t1: float, g2: float, t2: float) -> float:
    # Cancel powers of the overlap before evaluating either kernel.
    overlap = min(t1, t2)
    log_ratio = (g1 + 1.0) * (math.log(overlap) - math.log(t1))
    log_ratio += (g2 + 1.0) * (math.log(overlap) - math.log(t2))
    lo, hi = sorted((g1, g2))
    return ((lo + 1.0) / overlap) * math.exp(log_ratio) / (1.0 + lo / (hi + 1.0))


def _profile_step(state: Mapping[str, object]) -> float:
    # With thinned updates, the power profile is parameterized by model step
    # count, not by number of EMA updates. If a checkpoint is saved on a skipped
    # step, the EMA shadow is current through the last actual EMA update.
    update_every = state.get("update_every", 1)
    try:
        every = max(1, int(update_every))
    except (TypeError, ValueError):
        every = 1
    if every > 1 or bool(state.get("compensate_update_every", False)):
        value = state.get(
            "last_update_step_counter",
            state.get("step_counter", state.get("num_updates", 0)),
        )
    else:
        value = state.get("num_updates", state.get("step_counter", 0))
    try:
        return float(max(1.0, float(value)))
    except (TypeError, ValueError):
        return 1.0


def ls_coeffs_for_power_profile(
    t: int | float,
    gamma1: float,
    gamma2: float,
    gamma_target: float,
    *,
    allow_extrapolation: bool = False,
) -> Tuple[float, float]:
    """Fit two kernels at step t with weights that sum to one."""
    g1, g2, gt = map(_check_gamma, (gamma1, gamma2, gamma_target))
    lo, hi = sorted((g1, g2))
    if not allow_extrapolation and not lo - 1e-9 <= gt <= hi + 1e-9:
        raise ValueError(
            f"Single-checkpoint EMA cannot extrapolate gamma {gt:.6g} outside "
            f"[{lo:.6g}, {hi:.6g}]. Use a snapshot bank or pass allow_extrapolation=True."
        )
    if gt == g1 or g1 == g2:
        return 1.0, 0.0
    if gt == g2:
        return 0.0, 1.0
    # Rescaling all three kernels to [0, 1] leaves the fit unchanged.
    g11 = _snapshot_kernel_inner(g1, 1.0, g1, 1.0)
    g22 = _snapshot_kernel_inner(g2, 1.0, g2, 1.0)
    g12 = _snapshot_kernel_inner(g1, 1.0, g2, 1.0)
    j1 = _snapshot_kernel_inner(g1, 1.0, gt, 1.0)
    j2 = _snapshot_kernel_inner(g2, 1.0, gt, 1.0)
    denom = (g11 - g12) + (g22 - g12)
    if denom <= math.ulp(max(g11, g22)):
        raise ValueError("The two EMA profiles are too close to fit reliably")
    w1 = ((g22 - g12) + (j1 - j2)) / denom
    return w1, 1.0 - w1


def ls_coeffs_for_power_snapshots(
    ema_states: Sequence[Mapping[str, object]],
    *,
    gamma_target: float,
    step: Optional[int | float] = None,
    allow_extrapolation: bool = False,
) -> List[float]:
    """Fit a target from saved power EMA kernels with weights that sum to one."""

    states = list(ema_states)
    if not states:
        raise ValueError("ema_states must contain at least one EMA snapshot")
    for idx, state in enumerate(states):
        if str(state.get("profile", "power")).lower() != "power":
            raise ValueError(f"EMA snapshot #{idx} must have profile='power'")
        if state.get("gamma") is None:
            raise ValueError(f"EMA snapshot #{idx} is missing gamma")

    gammas = [_check_gamma(state["gamma"]) for state in states]
    steps = [_profile_step(state) for state in states]
    target_step = float(step) if step is not None else max(steps)
    if not math.isfinite(target_step) or target_step < 1.0 or not all(map(math.isfinite, steps)):
        raise ValueError("EMA steps must be finite and at least one")
    gt = _check_gamma(gamma_target)
    if target_step > max(steps):
        raise ValueError("EMA target step is later than the latest snapshot")
    if not allow_extrapolation and gt > max(gammas) + 1e-9:
        raise ValueError(
            "The target EMA is tighter than every snapshot. Pass allow_extrapolation=True to fit it."
        )
    for i, (gamma, snapshot_step) in enumerate(zip(gammas, steps)):
        if (gt, target_step) == (gamma, snapshot_step):
            return [float(j == i) for j in range(len(states))]

    n = len(states)
    kkt = torch.ones((n + 1, n + 1), dtype=torch.float64)
    kkt[n, n] = 0.0
    rhs = torch.ones(n + 1, dtype=torch.float64)
    for i in range(n):
        rhs[i] = target_step * _snapshot_kernel_inner(gammas[i], steps[i], gt, target_step)
        for j in range(i + 1):
            inner = target_step * _snapshot_kernel_inner(gammas[i], steps[i], gammas[j], steps[j])
            kkt[i, j] = kkt[j, i] = inner

    if not kkt.isfinite().all() or not rhs.isfinite().all():
        raise ValueError("EMA snapshot fit exceeds floating-point range")

    try:
        coeffs = torch.linalg.solve(kkt, rhs)[:n]
    except torch.linalg.LinAlgError:
        coeffs = (torch.linalg.pinv(kkt) @ rhs)[:n]
    weights = coeffs.tolist()
    if not all(map(math.isfinite, weights)) or abs(math.fsum(weights) - 1.0) > 1e-9:
        raise ValueError("Could not fit finite EMA coefficients that sum to one")
    _warn_poor_fit(kkt[:n, :n], rhs[:n], coeffs, target_step * _snapshot_kernel_inner(
        gt, target_step, gt, target_step,
    ))
    return weights


def _warn_poor_fit(gram: torch.Tensor, target: torch.Tensor, weights: torch.Tensor, norm_sq: float) -> None:
    l1 = float(weights.abs().sum())
    error_sq = float(weights @ gram @ weights - 2 * (weights @ target)) + norm_sq
    rel_l2 = math.sqrt(max(0.0, error_sq) / norm_sq)
    if l1 > 3.0 or rel_l2 > 0.10:
        warnings.warn(
            f"Poor EMA snapshot fit: coefficient L1 norm is {l1:.3g} "
            f"and relative L2 kernel error is {rel_l2:.1%}.",
            RuntimeWarning,
            stacklevel=3,
        )


def reconstruct_power_ema_state_dict(
    ema_states: Sequence[Mapping[str, object]],
    *,
    step: Optional[int | float] = None,
    gamma_target: Optional[float] = None,
    srel_target: Optional[float] = None,
    allow_extrapolation: bool = False,
) -> Dict[str, torch.Tensor]:
    """Reconstruct target EMA weights from saved power-EMA snapshots.

    Unlike :func:`reconstruct_dual_power_ema_state_dict`, this accepts any
    number of saved power-EMA states, including the two dual EMA states from
    multiple checkpoints. That is the high-accuracy EDM2 post-hoc path.
    """

    states = list(ema_states)
    if not states:
        raise ValueError("ema_states must contain at least one EMA snapshot")
    if gamma_target is None:
        if srel_target is None:
            raise ValueError("Provide gamma_target or srel_target")
        gamma_target = gamma_from_srel(float(srel_target))

    coeffs = ls_coeffs_for_power_snapshots(
        states,
        gamma_target=float(gamma_target),
        step=step,
        allow_extrapolation=allow_extrapolation,
    )

    shadows = []
    for idx, state in enumerate(states):
        shadow = state.get("shadow", {})
        if not isinstance(shadow, Mapping):
            raise ValueError(f"EMA snapshot #{idx} is missing a shadow mapping")
        shadows.append(shadow)

    keys = set(shadows[0].keys())
    for shadow in shadows[1:]:
        keys &= set(shadow.keys())
    out: Dict[str, torch.Tensor] = {}
    for key in sorted(keys):
        ref = shadows[0][key]
        if not isinstance(ref, torch.Tensor):
            continue
        acc = torch.zeros_like(ref, dtype=torch.float32)
        for coeff, shadow in zip(coeffs, shadows):
            value = shadow[key]
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"EMA shadow value for {key!r} is not a tensor")
            acc.add_(value.to(dtype=torch.float32), alpha=float(coeff))
        out[key] = acc.to(dtype=ref.dtype, device=ref.device)
    return out


def reconstruct_dual_power_ema_state_dict(
    ema_dual_list: List[Dict[str, object]],
    *,
    step: int,
    gamma_target: Optional[float] = None,
    srel_target: Optional[float] = None,
    allow_extrapolation: bool = False,
) -> Dict[str, torch.Tensor]:
    """Reconstruct target EMA weights from two power-EMA snapshots in a checkpoint.

    Args:
        ema_dual_list: list of two EMA dicts saved in checkpoint["ema_dual"]. Each must have keys
            {"profile": "power", "gamma": float, "shadow": {name->tensor}, ...}.
        step: training step t to evaluate profiles on (use ckpt["step"]).
        gamma_target: desired target gamma (if provided takes precedence over srel_target).
        srel_target: desired target relative std; converted to gamma_target.
        allow_extrapolation: allow targets outside the two tracked profiles.

    Returns:
        state_dict mapping parameter name -> reconstructed EMA tensor.
    """
    if len(ema_dual_list) < 2:
        raise ValueError("ema_dual_list must contain two EMA snapshots")
    a, b = ema_dual_list[0], ema_dual_list[1]
    if str(a.get("profile", "power")).lower() != "power" or str(b.get("profile", "power")).lower() != "power":
        raise ValueError("Both EMA snapshots must have profile='power'")
    g1 = float(a.get("gamma"))
    g2 = float(b.get("gamma"))
    if gamma_target is None:
        if srel_target is None:
            raise ValueError("Provide gamma_target or srel_target")
        gamma_target = gamma_from_srel(float(srel_target))
    gt = float(gamma_target)
    w1, w2 = ls_coeffs_for_power_profile(step, g1, g2, gt, allow_extrapolation=allow_extrapolation)
    sh1: Dict[str, torch.Tensor] = a.get("shadow", {})  # type: ignore[assignment]
    sh2: Dict[str, torch.Tensor] = b.get("shadow", {})  # type: ignore[assignment]
    keys = set(sh1.keys()) & set(sh2.keys())
    out: Dict[str, torch.Tensor] = {}
    for k in keys:
        t1 = sh1[k]
        t2 = sh2[k]
        out[k] = (t1.to(dtype=torch.float32) * w1 + t2.to(dtype=torch.float32) * w2).to(dtype=t1.dtype, device=t1.device)
    return out


def gamma_from_srel(srel: float) -> float:
    """Convert a relative standard deviation to its power-law exponent."""
    s = float(srel)
    if not 0.0 < s < _SREL_MAX:
        raise ValueError(f"EMA srel must be in (0, 1/sqrt(12)); got {s}")
    if s < 1.0 / sys.float_info.max:
        raise ValueError(f"EMA srel is too small for a finite gamma; got {s}")
    lo, hi = 0.0, min(1.0 / s, sys.float_info.max)
    for _ in range(80):
        mid = lo + (hi - lo) * 0.5
        val = math.sqrt((mid + 1.0) / (mid + 3.0)) / (mid + 2.0)
        if val > s:
            lo = mid
        else:
            hi = mid
    return lo + (hi - lo) * 0.5
