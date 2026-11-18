from dataclasses import dataclass
from typing import Optional
import time
import numpy as np


def encode_sensory_inputs(X):
    """Split sensory signals into linear, positive (ON), and negative (OFF) channels."""
    pos = np.maximum(0.0, X)
    neg = np.maximum(0.0, -X)
    return np.concatenate([X, pos, neg], axis=-1).astype(np.float32)


@dataclass
class ReservoirOutput:
    features: np.ndarray
    mean_spikes_per_window: float
    mean_firing_rate_hz: float
    mean_synops_per_window: float
    silent_neuron_fraction: float
    hyperactive_fraction: float
    runtime_sec: float
    spike_raster: Optional[np.ndarray] = None
    membrane_traces: Optional[np.ndarray] = None
    synaptic_traces: Optional[np.ndarray] = None


class SpikingLIFReservoir:
    """Recurrent Leaky Integrate-and-Fire (LIF) reservoir with heterogeneous or homogeneous time constants.

    Neurons follow discrete-time LIF dynamics with reset-by-subtraction and
    exponential low-pass filtered synaptic traces for readout feature extraction.
    """

    def __init__(
        self,
        n_inputs,
        n_neurons=128,
        tau_mode="homogeneous",
        tau_values_ms=80.0,
        dt_ms=20.0,
        p_rec=0.15,
        excitatory_fraction=0.80,
        spectral_radius=0.90,
        input_scale=0.65,
        v_th=1.0,
        bias_current=0.15,
        n_temporal_bins=4,
        seed=0,
    ):
        self.n_inputs = n_inputs
        self.n_encoded_inputs = n_inputs * 3
        self.n_neurons = int(n_neurons)
        self.tau_mode = tau_mode
        self.tau_values_ms = tau_values_ms
        self.dt_ms = float(dt_ms)
        self.p_rec = float(p_rec)
        self.excitatory_fraction = float(excitatory_fraction)
        self.spectral_radius = float(spectral_radius)
        self.input_scale = float(input_scale)
        self.v_th = float(v_th)
        self.bias_current = float(bias_current)
        self.n_temporal_bins = int(n_temporal_bins)
        self.seed = int(seed)

        # Separate RNG streams for structural connectivity vs timescale dispersion
        conn_rng = np.random.default_rng(self.seed * 10007 + 42)

        # Feedforward input projections
        self.W_in = conn_rng.normal(
            0.0,
            self.input_scale / np.sqrt(self.n_encoded_inputs),
            size=(self.n_encoded_inputs, self.n_neurons),
        ).astype(np.float32)

        # Dale's principle: partition neurons into excitatory and inhibitory populations
        n_exc = int(round(self.n_neurons * self.excitatory_fraction))
        signs = np.ones(self.n_neurons, dtype=np.float32)
        signs[n_exc:] = -1.0
        conn_rng.shuffle(signs)
        self.neuron_signs = signs

        # Sparse recurrent connectivity with zero autapses
        mask_rec = conn_rng.random((self.n_neurons, self.n_neurons)) < self.p_rec
        np.fill_diagonal(mask_rec, False)

        raw_weights = np.abs(
            conn_rng.normal(0.0, 1.0, size=(self.n_neurons, self.n_neurons))
        ).astype(np.float32)
        W_rec = (self.neuron_signs[:, None] * (raw_weights * mask_rec)).astype(np.float32)

        # Normalize recurrent weight matrix to desired spectral radius
        eigvals = np.linalg.eigvals(W_rec)
        max_eig = float(np.max(np.abs(eigvals))) + 1e-8
        self.W_rec = (W_rec * (self.spectral_radius / max_eig)).astype(np.float32)

        # Synaptic fan-out for estimating neuromorphic energy (SynOps)
        self.recurrent_fanout = mask_rec.sum(axis=1).astype(np.float32)
        self.total_fanout = self.recurrent_fanout + 6.0  # Recurrent post-synaptic targets + readout projections

        # Baseline tonic bias current to keep neurons near firing threshold
        self.bias = conn_rng.uniform(0.04, self.bias_current, size=(1, self.n_neurons)).astype(np.float32)

        # Membrane time constants and decay factor alpha = exp(-dt / tau)
        self.tau_m = self._build_tau_vector()
        self.alpha = np.exp(-self.dt_ms / self.tau_m).astype(np.float32)

    def _build_tau_vector(self):
        """Construct the membrane time constant vector tau_m across reservoir neurons."""
        if self.tau_mode == "homogeneous":
            if isinstance(self.tau_values_ms, (list, tuple, np.ndarray)):
                tau_val = float(self.tau_values_ms[0])
            else:
                tau_val = float(self.tau_values_ms)
            return np.full(self.n_neurons, tau_val, dtype=np.float32)

        if self.tau_mode == "heterogeneous":
            # Three sub-populations (fast, medium, slow) with log-normal dispersion
            tau_fast, tau_med, tau_slow = [float(x) for x in self.tau_values_ms[:3]]
            tau_rng = np.random.default_rng(self.seed * 99991 + 7)
            n_third = self.n_neurons // 3
            n_rem = self.n_neurons - 2 * n_third

            fast_pop = tau_fast * np.exp(tau_rng.normal(0.0, 0.10, size=n_third))
            med_pop = tau_med * np.exp(tau_rng.normal(0.0, 0.10, size=n_third))
            slow_pop = tau_slow * np.exp(tau_rng.normal(0.0, 0.10, size=n_rem))

            taus = np.concatenate([fast_pop, med_pop, slow_pop]).astype(np.float32)
            return np.clip(taus, 10.0, 1200.0)

        raise ValueError(f"Unknown tau_mode: {self.tau_mode}")

    def run(self, X, return_traces=False):
        """Simulate reservoir dynamics over batch X with shape (batch_size, time_steps, n_inputs)."""
        t0 = time.perf_counter()
        B, T, _ = X.shape
        N = self.n_neurons

        # Feedforward input currents: (B, T, N)
        X_enc = encode_sensory_inputs(X)
        I_ff = np.einsum("btc,cn->btn", X_enc, self.W_in, optimize=True) + self.bias

        # State buffers
        v = np.zeros((B, N), dtype=np.float32)
        r = np.zeros((B, N), dtype=np.float32)
        spikes = np.zeros((B, T, N), dtype=np.float32)
        traces = np.zeros((B, T, N), dtype=np.float32)
        v_hist = np.zeros((B, T, N), dtype=np.float32) if return_traces else None

        alpha = self.alpha[None, :]
        one_minus_alpha = 1.0 - alpha
        # Timescale-dependent gain compensation to prevent slow neurons from dominating
        v_gain = np.power(one_minus_alpha, 0.65).astype(np.float32) * 1.45

        for t in range(T):
            I_rec = r @ self.W_rec
            drive = I_ff[:, t, :] + I_rec
            v = alpha * v + v_gain * drive

            # Threshold spike check
            fired = (v >= self.v_th).astype(np.float32)
            spikes[:, t, :] = fired

            # Soft reset (reset by subtraction)
            v = np.maximum(0.0, v - fired * self.v_th)

            # Synaptic low-pass filter update
            r = alpha * r + one_minus_alpha * fired + 0.15 * one_minus_alpha * v
            traces[:, t, :] = r

            if return_traces:
                v_hist[:, t, :] = v

        # Multi-scale temporal feature pooling across sub-windows
        bin_edges = np.linspace(0, T, self.n_temporal_bins + 1, dtype=int)
        bin_traces = []
        for b_idx in range(self.n_temporal_bins):
            t_start, t_end = bin_edges[b_idx], bin_edges[b_idx + 1]
            bin_traces.append(traces[:, t_start:t_end, :].mean(axis=1))

        bin_stack = np.stack(bin_traces, axis=1)
        feat_parts = list(bin_traces) + [
            bin_stack.min(axis=1),
            np.median(bin_stack, axis=1),
            traces.mean(axis=1),
            traces.std(axis=1),
            spikes.mean(axis=1),
        ]
        features = np.concatenate(feat_parts, axis=1).astype(np.float32)

        # Energy and firing metrics
        spikes_per_window_neuron = spikes.sum(axis=1)
        mean_spikes_per_window = float(spikes_per_window_neuron.sum(axis=1).mean())
        duration_sec = (T * self.dt_ms) / 1000.0
        mean_firing_rate_hz = float(mean_spikes_per_window / (N * duration_sec))

        synops_per_window = spikes_per_window_neuron @ self.total_fanout
        mean_synops_per_window = float(synops_per_window.mean())

        total_spikes_per_neuron = spikes_per_window_neuron.sum(axis=0)
        silent_fraction = float(np.mean(total_spikes_per_neuron == 0))
        hyperactive_fraction = float(np.mean((spikes_per_window_neuron.mean(axis=0) / T) > 0.5))

        runtime_sec = time.perf_counter() - t0
        return ReservoirOutput(
            features=features,
            mean_spikes_per_window=mean_spikes_per_window,
            mean_firing_rate_hz=mean_firing_rate_hz,
            mean_synops_per_window=mean_synops_per_window,
            silent_neuron_fraction=silent_fraction,
            hyperactive_fraction=hyperactive_fraction,
            runtime_sec=runtime_sec,
            spike_raster=spikes if return_traces else None,
            membrane_traces=v_hist if return_traces else None,
            synaptic_traces=traces if return_traces else None,
        )

    # Aliases for backwards compatibility and standard deep learning idioms
    run_numpy = run
    forward = run
