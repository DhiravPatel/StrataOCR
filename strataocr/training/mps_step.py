"""Recognizer training steps on Apple GPUs that never make the CPU wait for the GPU inside a step.

``nn.CTCLoss`` copies its lengths to the GPU with blocking copies, and every ``.item()`` or finite check drains the
queue, so the GPU stood still while the CPU prepared the next piece of work. Here a step only queues work:

- ``MetalCTCLoss``: CTC with mean reduction and zeroed infinite losses, the same recursion as ``nn.CTCLoss``.
- ``QueuedAdamW``: gradient clipping and AdamW in one pass. The GPU itself decides whether loss and gradient norm are
  finite; when they are not, weights, moments and step count stay as they were. ``state_dict`` has AdamW's layout.
- ``Verdict``: loss and gradient norm of a queued step, read once that step has finished.
"""

from __future__ import annotations

import functools
import math

import torch

_CTC_SOURCE = """
#include <metal_stdlib>
using namespace metal;

// info: time steps, classes, states (2 * longest target + 1), blank, then per sample: time steps, labels, first label;
// then the labels of all samples.
constant int kHead = 4;
constant float kNone = -INFINITY;

inline float add_logs(float a, float b, float c) {
  float m = max(max(a, b), c);
  if (m == kNone) return kNone;
  return precise::log(precise::exp(a - m) + precise::exp(b - m) + precise::exp(c - m)) + m;
}

inline float add_logs(float a, float b) {
  float m = max(a, b);
  if (m == kNone) return kNone;
  return precise::log(precise::exp(a - m) + precise::exp(b - m)) + m;
}

inline int label_of(constant int* labels, int s, int blank) { return (s & 1) ? labels[s >> 1] : blank; }

// One threadgroup per sample; its threads share the states of one time step. ``back`` walks from the last step.
template <bool back>
void walk(device float* table, device const float* lp, constant int* info, constant int* one, constant int* labels,
          int tid, int threads) {
  const int classes = info[1], states = info[2], blank = info[3], steps = one[0], last = 2 * one[1];
  const int start = back ? steps - 1 : 0;
  for (int s = tid; s < states; s += threads) {
    const int from_edge = back ? last - s : s;
    table[start * states + s] =
        (from_edge == 0 || from_edge == 1) && s <= last ? lp[start * classes + label_of(labels, s, blank)] : kNone;
  }
  for (int k = 1; k < steps; k++) {
    threadgroup_barrier(mem_flags::mem_device);
    const int t = back ? steps - 1 - k : k;
    device const float* before = table + (back ? t + 1 : t - 1) * states;
    for (int s = tid; s < states; s += threads) {
      if (s > last) { table[t * states + s] = kNone; continue; }
      const int s1 = back ? s + 1 : s - 1, s2 = back ? s + 2 : s - 2;
      const int label = label_of(labels, s, blank);
      const float a = before[s];
      const float b = (s1 >= 0 && s1 <= last) ? before[s1] : kNone;
      const float c = (s2 >= 0 && s2 <= last && label_of(labels, s2, blank) != label) ? before[s2] : kNone;
      table[t * states + s] = add_logs(a, b, c) + lp[t * classes + label];
    }
  }
}

kernel void ctc_forward(device float* loss [[buffer(0)]], device float* alpha [[buffer(1)]],
                        device const float* lp [[buffer(2)]], constant int* info [[buffer(3)]],
                        constant int& batch [[buffer(4)]], uint tid [[thread_position_in_threadgroup]],
                        uint group [[threadgroup_position_in_grid]], uint threads [[threads_per_threadgroup]]) {
  constant int* one = info + kHead + 3 * group;
  constant int* labels = info + kHead + 3 * batch + one[2];
  alpha += ulong(group) * info[0] * info[2];
  walk<false>(alpha, lp + ulong(group) * info[0] * info[1], info, one, labels, tid, threads);
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0) {
    device const float* end = alpha + (one[0] - 1) * info[2];
    loss[group] = -add_logs(end[2 * one[1]], one[1] > 0 ? end[2 * one[1] - 1] : kNone);
  }
}

kernel void ctc_backward(device float* beta [[buffer(0)]], device const float* lp [[buffer(1)]],
                         constant int* info [[buffer(2)]], constant int& batch [[buffer(3)]],
                         uint tid [[thread_position_in_threadgroup]], uint group [[threadgroup_position_in_grid]],
                         uint threads [[threads_per_threadgroup]]) {
  constant int* one = info + kHead + 3 * group;
  walk<true>(beta + ulong(group) * info[0] * info[2], lp + ulong(group) * info[0] * info[1], info, one,
             info + kHead + 3 * batch + one[2], tid, threads);
}

// Gradient of loss times ``scale`` at one time step of one sample, for all classes.
kernel void ctc_gradient(device float* grad [[buffer(0)]], device const float* scale [[buffer(1)]],
                         device const float* loss [[buffer(2)]], device const float* alpha [[buffer(3)]],
                         device const float* beta [[buffer(4)]], device const float* lp [[buffer(5)]],
                         constant int* info [[buffer(6)]], constant int& batch [[buffer(7)]],
                         uint2 at [[thread_position_in_grid]]) {
  const int t = at.x, b = at.y, classes = info[1], states = info[2];
  constant int* one = info + kHead + 3 * b;
  constant int* labels = info + kHead + 3 * batch + one[2];
  const ulong row = ulong(b) * info[0] + t;
  grad += row * classes;
  if (t >= one[0] || loss[b] == INFINITY) {
    for (int c = 0; c < classes; c++) grad[c] = 0;
    return;
  }
  lp += row * classes;
  alpha += row * states;
  beta += row * states;
  for (int c = 0; c < classes; c++) grad[c] = kNone;
  for (int s = 0; s <= 2 * one[1]; s++) {
    device float& sum = grad[label_of(labels, s, info[3])];
    sum = add_logs(sum, alpha[s] + beta[s]);
  }
  for (int c = 0; c < classes; c++)
    grad[c] = (precise::exp(lp[c]) - precise::exp(grad[c] + loss[b] - lp[c])) * scale[b];
}
"""

_ADAMW_SOURCE = """
// One AdamW update, operation by operation what torch.optim.AdamW does on MPS, so the rounding is the same.
// gate: 1 to step or 0 to leave everything alone, and the factor that clips the gradient.
// k: weight decay factor, 1 - beta1, beta2, 1 - beta2, root of the second bias correction, eps, minus the step size.
kernel void adamw(device float* p [[buffer(0)]], device float* m [[buffer(1)]], device float* v [[buffer(2)]],
                  device const float* grad [[buffer(3)]], constant float* gate [[buffer(4)]],
                  constant float* k [[buffer(5)]], uint i [[thread_position_in_grid]]) {
  if (gate[0] != 1) return;
  const float g = grad[i] * gate[1];
  const float m1 = m[i] + k[1] * (g - m[i]);
  const float v1 = v[i] * k[2] + k[3] * g * g;
  m[i] = m1;
  v[i] = v1;
  p[i] = p[i] * k[0] + precise::divide(k[6] * m1, precise::divide(precise::sqrt(v1), k[4]) + k[5]);
}
"""


@functools.cache
def _kernels():
    rules = "#pragma METAL fp math_mode(safe)\n#pragma METAL fp contract(off)\n"  # infinities, and no fused rounding
    return torch.mps.compile_shader(rules + _CTC_SOURCE + _ADAMW_SOURCE)


class _CTC(torch.autograd.Function):
    """Per-sample CTC losses of log-probabilities shaped (B, T, classes)."""

    @staticmethod
    def forward(ctx, lp: torch.Tensor, info: torch.Tensor, states: int) -> torch.Tensor:
        b, t, _ = lp.shape
        loss, alpha = lp.new_empty(b), lp.new_empty(b, t, states)
        group = min(states, 1024)
        _kernels().ctc_forward(loss, alpha, lp, info, b, threads=(b * group,), group_size=(group,))
        ctx.save_for_backward(lp, info, loss, alpha)
        return loss

    @staticmethod
    def backward(ctx, scale: torch.Tensor):
        lp, info, loss, alpha = ctx.saved_tensors
        b, t, states = alpha.shape
        beta, grad = torch.empty_like(alpha), torch.empty_like(lp)
        group = min(states, 1024)
        _kernels().ctc_backward(beta, lp, info, b, threads=(b * group,), group_size=(group,))
        _kernels().ctc_gradient(grad, scale.contiguous(), loss, alpha, beta, lp, info, b, threads=(t, b))
        return grad, None, None


class MetalCTCLoss:
    """``nn.CTCLoss(blank, reduction="mean", zero_infinity=True)`` for MPS log-probabilities and CPU targets."""

    def __init__(self, blank: int):
        self.blank = blank

    def __call__(self, log_probs: torch.Tensor, targets: torch.Tensor, input_lengths: torch.Tensor,
                 target_lengths: torch.Tensor) -> torch.Tensor:
        lp = log_probs.transpose(0, 1).contiguous()
        b, t, classes = lp.shape
        labels = target_lengths.tolist()
        steps = input_lengths.tolist()
        if len(steps) != b or len(labels) != b or min(steps) < 1 or max(steps) > t or min(labels) < 0:
            raise ValueError("CTC lengths do not fit the log-probabilities")
        if sum(labels) != targets.numel() or (labels and targets.numel() and not 0 <= int(targets.min())
                                              <= int(targets.max()) < classes):
            raise ValueError("CTC targets do not fit their lengths or the vocabulary")
        states = 2 * max(labels) + 1
        first = torch.cumsum(target_lengths, 0) - target_lengths
        info = torch.cat([torch.tensor([t, classes, states, self.blank]),
                          torch.stack([input_lengths, target_lengths, first], 1).flatten(), targets])
        loss = _CTC.apply(lp, to_device(info.to(torch.int32), lp.device), states)
        loss = torch.where(loss == math.inf, 0.0, loss)
        return (loss / to_device(target_lengths.clamp(min=1).to(lp.dtype), lp.device)).mean()


def to_device(x: torch.Tensor, device) -> torch.Tensor:
    """Copy to the GPU without waiting for queued work. The clone is memory of its own that nothing else can change
    or free from Python while the copy is under way."""
    return x.clone().to(device, non_blocking=True)


class Verdict:
    """Loss and gradient norm of a queued step."""

    def __init__(self, loss: torch.Tensor, norm: torch.Tensor):
        self._host = torch.stack([loss.detach(), norm]).to("cpu", non_blocking=True)
        self._done = torch.mps.Event()
        self._done.record()

    def read(self) -> tuple[float, float]:
        """Wait for that step only and return (loss, gradient norm before clipping)."""
        self._done.synchronize()
        loss, norm = self._host.tolist()
        return loss, norm


class QueuedAdamW(torch.optim.AdamW):
    """AdamW for MPS that clips and checks inside the GPU queue. Checkpoints are interchangeable with ``AdamW``."""

    _taken: int | None = None  # steps taken by every parameter; written into the state when it is saved

    def _params(self) -> list[torch.Tensor]:
        return [p for g in self.param_groups for p in g["params"]]

    def _count(self) -> int:
        if self._taken is None:
            params = self._params()
            counts = {int(self.state[p]["step"]) if self.state[p] else 0 for p in params}
            if len(counts) != 1:
                raise RuntimeError(f"parameters with different step counts: {sorted(counts)}")
            self._taken = counts.pop()
            for p in params:
                if not self.state[p]:
                    self.state[p] = {"step": torch.tensor(0.0), "exp_avg": torch.zeros_like(p),
                                     "exp_avg_sq": torch.zeros_like(p)}
        return self._taken

    @torch.no_grad()
    def step(self, closure=None, *, loss: torch.Tensor, max_norm: float) -> Verdict:  # type: ignore[override]
        """Clip to ``max_norm`` and step. When the loss or the gradient norm is not finite the GPU changes nothing;
        the caller, who learns that from the verdict, then takes the step off the count with ``uncount``."""
        if closure is not None:
            raise ValueError("closures are not supported")
        if any(p.grad is None for p in self._params()):
            raise RuntimeError("every parameter needs a gradient")
        taken = self._count() + 1
        # As clip_grad_norm_ does it.
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad) for p in self._params()]))
        shrink = (max_norm / (norm + 1e-6)).clamp(max=1.0)
        good = (torch.isfinite(loss.detach()) & torch.isfinite(norm)).float()
        gate = torch.stack([good, shrink])
        for group in self.param_groups:
            lr, (beta1, beta2) = float(group["lr"]), group["betas"]
            numbers = [1 - lr * group["weight_decay"], 1 - beta1, beta2, 1 - beta2,
                       (1 - beta2**taken) ** 0.5, group["eps"], -lr / (1 - beta1**taken)]
            for p in group["params"]:
                state = self.state[p]
                _kernels().adamw(p, state["exp_avg"], state["exp_avg_sq"], p.grad.contiguous(), gate, numbers)
        self._taken = taken
        return Verdict(loss, norm)

    def uncount(self) -> None:
        """Take a step the GPU rejected off the count."""
        self._taken = self._count() - 1

    def state_dict(self) -> dict:
        taken = float(self._count()) if self.state else 0.0
        for state in self.state.values():
            state["step"] = torch.tensor(taken)
        return super().state_dict()

    def load_state_dict(self, state_dict: dict) -> None:
        super().load_state_dict(state_dict)
        self._taken = None
