"""Research attribution for SeizureTransformer flags (Integrated Gradients + occlusion).

For each model-flagged event (a run of adjacent flagged 4-second windows), this
explains the model's mean score over the event using the exact 60-second
input window(s) the model scored:

* Integrated Gradients (zero baseline, midpoint rule) gives a per-electrode,
  per-sample attribution. It is summarised as mean absolute attribution per
  electrode and per time bin over a context span around the event, using the
  same payload shape as the H5 SHAP explainer, so the results page can render
  it in the existing "Model contribution" panel.
* Channel occlusion silences one electrode at a time and records the drop in
  the event score. It is a model-agnostic cross-check of the IG ranking.

Attribution describes model sensitivity. It is not a clinical explanation and
does not localise seizure onset.
"""
from __future__ import annotations

import logging
from typing import Any, Sequence

import numpy as np

from backend.app.eeg.electrodes import SEIZURE_TRANSFORMER_ELECTRODES
from backend.app.ml.interface import WindowPrediction
from backend.app.ml.seizure_transformer import pipeline

LOGGER = logging.getLogger(__name__)

METHOD = "integrated-gradients"
FS = pipeline.FS
WIN = pipeline.WINDOW_SAMPLES
_DISPLAY = {"FP1": "Fp1", "FP2": "Fp2", "FZ": "Fz", "CZ": "Cz", "PZ": "Pz",
            "T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
ELECTRODE_LABELS = tuple(_DISPLAY.get(name, name) for name in SEIZURE_TRANSFORMER_ELECTRODES)


class SeizureTransformerExplanationError(RuntimeError):
    """Raised when attribution cannot be computed safely."""


def flagged_events(predictions: Sequence[WindowPrediction], stride_seconds: float = 2.0) -> list[list[WindowPrediction]]:
    """Group adjacent flagged windows into events, strongest event first."""
    flagged = sorted((p for p in predictions if p.seizure_detected), key=lambda p: p.start_seconds)
    events: list[list[WindowPrediction]] = []
    for prediction in flagged:
        if events and prediction.start_seconds - events[-1][-1].start_seconds <= stride_seconds + 1e-6:
            events[-1].append(prediction)
        else:
            events.append([prediction])
    events.sort(key=lambda event: max(p.probability for p in event), reverse=True)
    return events


def _integrated_gradients(network, x, mask, steps: int, batch: int, torch):
    """IG of mean(prob[mask]) w.r.t. x of shape (1, 19, WIN), zero baseline."""
    total = torch.zeros_like(x)
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    for first in range(0, steps, batch):
        a = alphas[first:first + batch].view(-1, 1, 1).to(x.device)
        path = (a * x).detach().requires_grad_(True)
        target = network(path)[:, mask].mean(dim=1).sum()
        grad, = torch.autograd.grad(target, path)
        total += grad.sum(dim=0, keepdim=True)
    return (x * total / steps)[0].detach().cpu().numpy()


def _occlusion_drops(network, x, mask, torch) -> tuple[float, np.ndarray]:
    with torch.no_grad():
        base = float(network(x)[:, mask].mean())
        drops = np.zeros(x.shape[1], dtype=np.float64)
        for channel in range(x.shape[1]):
            occluded = x.clone()
            occluded[:, channel, :] = 0
            drops[channel] = base - float(network(occluded)[:, mask].mean())
    return base, drops


def build_seizure_transformer_explanations(
    *,
    service: Any,
    segments: Sequence[tuple[float, np.ndarray]],
    sample_rate: float,
    predictions: Sequence[WindowPrediction],
    threshold: float,
    max_events: int = 3,
    time_bins: int = 16,
    context_seconds: float = 10.0,
    ig_steps: int = 32,
    ig_batch: int = 2,
) -> dict[int, dict[str, Any]]:
    """Return ``{window_index: research_attribution}`` for the strongest flagged events.

    One attribution is produced per event and keyed by the event's highest
    scoring window, so the results page lists each event once.
    """
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - torch is required by the runtime itself
        raise SeizureTransformerExplanationError("PyTorch is required for attribution.") from exc

    network = getattr(service, "_network", None)
    if network is None:
        raise SeizureTransformerExplanationError("SeizureTransformer network is unavailable.")
    events = flagged_events(predictions)[:max(0, int(max_events))]
    if not events:
        return {}

    device = next(network.parameters()).device
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    network.eval()

    normalised: dict[int, np.ndarray] = {}
    results: dict[int, dict[str, Any]] = {}
    for event in events:
        start = min(p.start_seconds for p in event)
        end = max(p.end_seconds for p in event)
        segment_index = next(
            (i for i, (seg_start, eeg) in enumerate(segments)
             if seg_start - 1e-6 <= start and end <= seg_start + eeg.shape[1] / sample_rate + 1e-6),
            None,
        )
        if segment_index is None:
            LOGGER.warning("Skipping attribution for an event outside the electrode segments.")
            continue
        seg_start, eeg = segments[segment_index]
        if segment_index not in normalised:
            normalised[segment_index] = pipeline.reference_and_normalise(eeg, sample_rate)
        eeg256 = normalised[segment_index]
        n_samples = eeg256.shape[1]

        rel0 = max(0, int(round((start - seg_start) * FS)))
        rel1 = min(n_samples, int(round((end - seg_start) * FS)))
        if rel1 <= rel0:
            continue
        first_window, last_window = rel0 // WIN, (rel1 - 1) // WIN
        span_total = rel1 - rel0

        offset = first_window * WIN  # attribution covers only the model windows involved
        attribution = np.zeros((19, min(n_samples, (last_window + 1) * WIN) - offset), dtype=np.float64)
        drops = np.zeros(19, dtype=np.float64)
        score_at_input = 0.0
        score_at_baseline = 0.0
        for window in range(first_window, last_window + 1):
            lo = max(rel0 - window * WIN, 0)
            hi = min(rel1 - window * WIN, WIN)
            if hi <= lo:
                continue
            weight = (hi - lo) / span_total
            x = torch.from_numpy(pipeline.filtered_window(eeg256, window)).unsqueeze(0).to(device)
            mask = torch.zeros(WIN, dtype=torch.bool, device=device)
            mask[lo:hi] = True
            ig = _integrated_gradients(network, x, mask, ig_steps, ig_batch, torch) * weight
            valid = min(WIN, n_samples - window * WIN)
            attribution[:, window * WIN - offset:window * WIN - offset + valid] += ig[:, :valid]
            base, window_drops = _occlusion_drops(network, x, mask, torch)
            drops += window_drops * weight
            score_at_input += base * weight
            with torch.no_grad():
                score_at_baseline += float(network(torch.zeros_like(x))[:, mask].mean()) * weight

        context0 = max(first_window * WIN, rel0 - int(context_seconds * FS))
        context1 = min(min(n_samples, (last_window + 1) * WIN), rel1 + int(context_seconds * FS))
        context = np.abs(attribution[:, context0 - offset:context1 - offset])
        channel_scores = context.mean(axis=1)
        edges = np.linspace(0, context.shape[1], int(time_bins) + 1).astype(int)
        anchor = max(event, key=lambda p: p.probability)
        window_start = start
        bins = []
        for i in range(int(time_bins)):
            a, b = edges[i], edges[i + 1]
            if b <= a:
                continue
            bins.append({
                "start_seconds": float(seg_start + (context0 + a) / FS - window_start),
                "end_seconds": float(seg_start + (context0 + b) / FS - window_start),
                "channel_scores": [float(v) for v in context[:, a:b].mean(axis=1)],
            })
        signed_total = attribution[:, context0 - offset:context1 - offset].sum(axis=1)
        delta = score_at_input - score_at_baseline
        ranked = np.argsort(channel_scores)[::-1]
        results[anchor.window_index] = {
            "method": METHOD,
            "is_clinical": False,
            "note": ("Research attribution (Integrated Gradients with electrode occlusion cross-check) "
                     "shows which electrodes and seconds the model's score was sensitive to. It is not a "
                     "clinical explanation and does not localise seizure onset."),
            "window_index": anchor.window_index,
            "window_start_seconds": float(start),
            "window_end_seconds": float(end),
            "flagged_window_count": len(event),
            "score": float(max(p.probability for p in event)),
            "event_mean_score": float(score_at_input),
            "baseline_score": float(score_at_baseline),
            "threshold": float(threshold),
            "crosses_model_window_boundary": first_window != last_window,
            "completeness": float(signed_total.sum() / delta) if abs(delta) > 1e-6 else None,
            "channel_scores": [
                {
                    "label": ELECTRODE_LABELS[i],
                    "mean_absolute_attribution": float(channel_scores[i]),
                    "signed_attribution": float(signed_total[i]),
                    "occlusion_score_drop": float(drops[i]),
                }
                for i in range(19)
            ],
            "top_channels": [ELECTRODE_LABELS[i] for i in ranked[:5]],
            "time_bins": bins,
        }
    return results
