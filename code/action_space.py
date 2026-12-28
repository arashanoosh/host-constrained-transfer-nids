"""Differentiable pilot approximation of the paper's host-action map Phi.

This is a *simplified* action model for the local pilot.  It implements the
three action types described in the paper (padding bytes, extra client packets
in five size bins, idle time) and recomputes the client-side flow features that
the paper lists as action-dependent.  It is not the final released mapping:
for example, retransmissions and TCP flags are held fixed, and the exact nProbe
formulas for per-second byte rates are approximated.  The aim is to get a
meaningful pilot signal, not to claim problem-space validity.
"""
from __future__ import annotations

import numpy as np
import torch

# Representative IP packet sizes for the five histogram bins.  These are
# mid-range sizes, not the bin boundaries: adding a packet of a given size can
# raise the max only if it is larger than the original max, and lower the min
# only if it is smaller than the original min.
BIN_SIZES = [64.0, 192.0, 384.0, 768.0, 1280.0]
BIN_UPPER = [64.0, 192.0, 384.0, 768.0, 1280.0]
BIN_LOWER = [64.0, 192.0, 384.0, 768.0, 1280.0]

BIN_COLS = [
    "NUM_PKTS_UP_TO_128_BYTES",
    "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES",
    "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES",
]

# Feature groups used by the pilot Phi.
CLIENT_MUTABLE = {
    "IN_BYTES", "IN_PKTS", "FLOW_DURATION_MILLISECONDS", "DURATION_IN",
    "SRC_TO_DST_AVG_THROUGHPUT", "SRC_TO_DST_SECOND_BYTES",
    "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN", "SHORTEST_FLOW_PKT", "LONGEST_FLOW_PKT",
    *BIN_COLS,
}


class ActionPhi:
    def __init__(self, features):
        self.features = list(features)
        self.idx = {f: i for i, f in enumerate(self.features)}
        self.bin_idx = [self.idx[f] for f in BIN_COLS]

    def _col(self, raw, name):
        return raw[:, self.idx[name]]

    def base_duration_sec(self, raw):
        """Best-effort original flow duration in seconds (torch tensor)."""
        in_bytes = self._col(raw, "IN_BYTES").clamp(min=0.0)
        tp = self._col(raw, "SRC_TO_DST_AVG_THROUGHPUT").clamp(min=0.0)
        dur_in = self._col(raw, "DURATION_IN").clamp(min=0.0) / 1000.0
        from_tp = torch.where(tp > 0.0, 8.0 * in_bytes / tp.clamp(min=1e-12),
                              torch.full_like(tp, 1e-4))
        # Prefer the throughput-derived duration when both exist; they agree on
        # the sampled data within a few percent.
        base = torch.where(dur_in > 0.0, torch.maximum(dur_in, from_tp), from_tp)
        return base.clamp(min=1e-4)

    def budgets(self, raw, eps=0.2, delta_b=64.0, delta_p=1.0, delta_t=10.0):
        in_bytes = self._col(raw, "IN_BYTES").clamp(min=0.0)
        in_pkts = self._col(raw, "IN_PKTS").clamp(min=0.0)
        base_sec = self.base_duration_sec(raw)
        b_budget = eps * in_bytes + delta_b
        p_budget = eps * in_pkts + delta_p
        t_budget = eps * base_sec * 1000.0 + delta_t
        # columns: [delta_b, delta_p0..4, delta_t]
        budget_vec = torch.stack(
            [b_budget] + [p_budget] * 5 + [t_budget], dim=1
        )
        return budget_vec

    def project(self, a, budget_vec):
        """Project actions onto the pilot feasible set A(x)."""
        p_budget = budget_vec[:, 1:2]
        a = torch.minimum(torch.clamp(a, min=0.0), budget_vec)
        p_sum = a[:, 1:6].sum(dim=1, keepdim=True)
        scale = torch.where(p_sum > p_budget,
                            p_budget / p_sum.clamp(min=1e-12),
                            torch.ones_like(p_sum))
        a = a.clone()
        a[:, 1:6] = a[:, 1:6] * scale
        return a

    def recompute_torch(self, raw, a):
        """Differentiable Phi: raw [B,F] float64, a [B,7] -> raw' [B,F]."""
        B = raw.shape[0]
        in_bytes = self._col(raw, "IN_BYTES").clamp(min=0.0)
        in_pkts = self._col(raw, "IN_PKTS").clamp(min=0.0)
        dur_in = self._col(raw, "DURATION_IN").clamp(min=0.0)
        flow_dur = self._col(raw, "FLOW_DURATION_MILLISECONDS").clamp(min=0.0)
        tp = self._col(raw, "SRC_TO_DST_AVG_THROUGHPUT").clamp(min=0.0)
        second = self._col(raw, "SRC_TO_DST_SECOND_BYTES").clamp(min=0.0)
        orig_min_ip = self._col(raw, "MIN_IP_PKT_LEN").clamp(min=0.0)
        orig_max_ip = self._col(raw, "MAX_IP_PKT_LEN").clamp(min=0.0)
        orig_short = self._col(raw, "SHORTEST_FLOW_PKT").clamp(min=0.0)
        orig_long = self._col(raw, "LONGEST_FLOW_PKT").clamp(min=0.0)

        a_b = a[:, 0]
        a_p = a[:, 1:6]
        a_t = a[:, 6]

        sizes = torch.tensor(BIN_SIZES, dtype=raw.dtype)
        extra_bytes = (a_p * sizes).sum(dim=1)
        extra_pkts = a_p.sum(dim=1)

        new_bytes = in_bytes + a_b + extra_bytes
        new_pkts = in_pkts + extra_pkts
        new_dur_in = dur_in + a_t
        new_flow_dur = flow_dur + a_t

        base_sec = self.base_duration_sec(raw)
        dt_sec = a_t / 1000.0
        bytes_ratio = new_bytes / in_bytes.clamp(min=1.0)
        new_tp = tp * bytes_ratio * (base_sec / (base_sec + dt_sec))
        # Per-second byte rate: anchored to original, reduced only once the
        # (estimated) flow lasts beyond one second.
        sec_factor = torch.clamp(base_sec, min=1.0) / torch.clamp(base_sec + dt_sec, min=1.0)
        new_second = second * bytes_ratio * sec_factor

        # Packet-size extrema: padding raises the max; extra packets can raise
        # the max to their bin upper bound and lower the min to their lower bound.
        pad_per_pkt = a_b / in_pkts.clamp(min=1.0)

        def update_extrema(orig_min, orig_max):
            new_max = orig_max + pad_per_pkt
            new_min = orig_min
            for k in range(5):
                frac = torch.tanh(a_p[:, k] / 1.0)
                cand_max = orig_max + (BIN_UPPER[k] - orig_max) * frac
                new_max = torch.maximum(new_max, cand_max)
                cand_min = orig_min - torch.clamp(orig_min - BIN_LOWER[k], min=0.0) * frac
                new_min = torch.minimum(new_min, cand_min)
            cap = torch.maximum(orig_max, torch.full_like(orig_max, 1500.0))
            return torch.clamp(new_min, min=0.0), torch.minimum(new_max, cap)

        new_min_ip, new_max_ip = update_extrema(orig_min_ip, orig_max_ip)
        new_short, new_long = update_extrema(orig_short, orig_long)

        cols = [raw[:, j] for j in range(raw.shape[1])]

        def put(name, val):
            cols[self.idx[name]] = val

        put("IN_BYTES", new_bytes)
        put("IN_PKTS", new_pkts)
        put("FLOW_DURATION_MILLISECONDS", new_flow_dur)
        put("DURATION_IN", new_dur_in)
        put("SRC_TO_DST_AVG_THROUGHPUT", new_tp)
        put("SRC_TO_DST_SECOND_BYTES", new_second)
        put("MIN_IP_PKT_LEN", new_min_ip)
        put("MAX_IP_PKT_LEN", new_max_ip)
        put("SHORTEST_FLOW_PKT", new_short)
        put("LONGEST_FLOW_PKT", new_long)
        for k, name in enumerate(BIN_COLS):
            put(name, raw[:, self.bin_idx[k]] + a_p[:, k])
        return torch.stack(cols, dim=1)

    def scale_torch(self, raw_new, scaler):
        """Differentiable version of NetFlowScaler.transform, output float32."""
        x = torch.clamp(raw_new, min=0.0)
        log_mask = torch.tensor(scaler.log_mask, dtype=torch.bool)
        min_ = torch.tensor(scaler.min_, dtype=torch.float64)
        range_ = torch.tensor(scaler.range_, dtype=torch.float64)
        logged = torch.log1p(x)
        y = torch.where(log_mask.unsqueeze(0), logged, x)
        y = (y - min_) / range_
        y = torch.clamp(y, 0.0, 1.0)
        return y.float()
