"""Research attribution (Integrated Gradients + occlusion) for SeizureTransformer flags.

Uses a small stand-in network whose output depends on a single known
electrode, so the attribution can be checked against the right answer,
plus the real architecture with random weights for the payload contract.
"""

from __future__ import annotations

import unittest

import numpy as np

from backend.app.ml.interface import WindowPrediction
from backend.app.ml.seizure_transformer import pipeline
from backend.app.ml.seizure_transformer_explanation import (
    ELECTRODE_LABELS,
    METHOD,
    build_seizure_transformer_explanations,
    flagged_events,
)

try:
    import torch
except ImportError:  # pragma: no cover - the EEG image installs torch
    torch = None

FS = pipeline.FS


def _prediction(index: int, start: float, score: float, flagged: bool) -> WindowPrediction:
    return WindowPrediction(
        window_index=index,
        start_seconds=start,
        end_seconds=start + 4.0,
        probability=score,
        seizure_detected=flagged,
        score_type="uncalibrated_probability",
    )


def _grid(duration: float, flagged_starts: set[float]) -> list[WindowPrediction]:
    starts = np.arange(0.0, duration - 4.0 + 1e-9, 2.0)
    return [
        _prediction(i, float(s), 0.9 if float(s) in flagged_starts else 0.05, float(s) in flagged_starts)
        for i, s in enumerate(starts)
    ]


class _Service:
    def __init__(self, network):
        self._network = network


if torch is not None:

    class _OneElectrodeNetwork(torch.nn.Module):
        """Smooth per-sample probability from electrode k only; other electrodes ignored.

        probability = sigmoid(bias + gain * moving_average(electrode[k])), so
        scores stay above threshold long enough to survive event post-processing.
        """

        def __init__(self, electrode: int, gain: float = 3.0, bias: float = 1.0):
            super().__init__()
            self.electrode = electrode
            self.gain = torch.nn.Parameter(torch.tensor(gain))
            self.bias = torch.nn.Parameter(torch.tensor(bias))

        def forward(self, x):
            smooth = torch.nn.functional.avg_pool1d(
                x[:, self.electrode:self.electrode + 1, :], 255, stride=1, padding=127,
                count_include_pad=False,
            )[:, 0, :]
            return torch.sigmoid(self.bias + self.gain * smooth)


class FlaggedEventTests(unittest.TestCase):
    def test_adjacent_flagged_windows_form_one_event_strongest_first(self):
        predictions = [
            _prediction(0, 0.0, 0.3, True),
            _prediction(1, 2.0, 0.6, True),
            _prediction(5, 10.0, 0.1, False),
            _prediction(9, 18.0, 0.9, True),
        ]
        events = flagged_events(predictions)
        self.assertEqual([[p.window_index for p in e] for e in events], [[9], [0, 1]])

    def test_no_flags_no_events(self):
        self.assertEqual(flagged_events([_prediction(0, 0.0, 0.9, False)]), [])


@unittest.skipIf(torch is None, "PyTorch is not installed")
class AttributionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.rate = 256.0
        self.eeg = rng.normal(size=(19, int(150 * self.rate)))  # 2.5 minutes

    def test_attribution_points_to_the_electrode_the_network_uses(self):
        target = 4  # O1
        predictions = _grid(150, {20.0, 22.0})
        result = build_seizure_transformer_explanations(
            service=_Service(_OneElectrodeNetwork(target)),
            segments=[(0.0, self.eeg)],
            sample_rate=self.rate,
            predictions=predictions,
            threshold=0.25,
            ig_steps=16,
        )
        self.assertEqual(len(result), 1)
        payload = next(iter(result.values()))
        scores = [c["mean_absolute_attribution"] for c in payload["channel_scores"]]
        drops = [abs(c["occlusion_score_drop"]) for c in payload["channel_scores"]]
        self.assertEqual(int(np.argmax(scores)), target)
        self.assertEqual(int(np.argmax(drops)), target)
        others = [s for i, s in enumerate(scores) if i != target]
        self.assertEqual(max(others), 0.0)
        self.assertEqual(payload["top_channels"][0], ELECTRODE_LABELS[target])
        # Integrated Gradients completeness: attributions sum to f(x) - f(baseline).
        self.assertAlmostEqual(payload["completeness"], 1.0, delta=0.05)

    def test_event_crossing_a_model_window_edge_is_reported(self):
        predictions = _grid(150, {58.0})  # 58-62 s crosses the 60 s window edge
        result = build_seizure_transformer_explanations(
            service=_Service(_OneElectrodeNetwork(0)),
            segments=[(0.0, self.eeg)],
            sample_rate=self.rate,
            predictions=predictions,
            threshold=0.25,
            ig_steps=8,
        )
        payload = next(iter(result.values()))
        self.assertTrue(payload["crosses_model_window_boundary"])
        self.assertAlmostEqual(payload["window_start_seconds"], 58.0)
        self.assertAlmostEqual(payload["window_end_seconds"], 62.0)

    def test_max_events_limits_work_and_no_flags_returns_nothing(self):
        predictions = _grid(150, {10.0, 50.0, 90.0, 130.0})
        result = build_seizure_transformer_explanations(
            service=_Service(_OneElectrodeNetwork(0)),
            segments=[(0.0, self.eeg)],
            sample_rate=self.rate,
            predictions=predictions,
            threshold=0.25,
            max_events=2,
            ig_steps=4,
        )
        self.assertEqual(len(result), 2)
        none = build_seizure_transformer_explanations(
            service=_Service(_OneElectrodeNetwork(0)),
            segments=[(0.0, self.eeg)],
            sample_rate=self.rate,
            predictions=_grid(150, set()),
            threshold=0.25,
        )
        self.assertEqual(none, {})

    def test_real_architecture_payload_matches_the_results_page_contract(self):
        from backend.app.ml.seizure_transformer.model import SeizureTransformer

        torch.manual_seed(0)
        network = SeizureTransformer(
            in_channels=19, in_samples=pipeline.WINDOW_SAMPLES,
            dim_feedforward=2048, num_layers=8, num_heads=4,
        )
        result = build_seizure_transformer_explanations(
            service=_Service(network),
            segments=[(0.0, self.eeg)],
            sample_rate=self.rate,
            predictions=_grid(150, {30.0}),
            threshold=0.25,
            ig_steps=2,
            ig_batch=1,
            time_bins=16,
        )
        payload = next(iter(result.values()))
        self.assertEqual(payload["method"], METHOD)
        self.assertFalse(payload["is_clinical"])
        self.assertEqual([c["label"] for c in payload["channel_scores"]], list(ELECTRODE_LABELS))
        self.assertEqual(len(payload["time_bins"]), 16)
        for bin_ in payload["time_bins"]:
            self.assertEqual(len(bin_["channel_scores"]), 19)
            self.assertLess(bin_["start_seconds"], bin_["end_seconds"])
        self.assertTrue(all(np.isfinite(c["mean_absolute_attribution"]) for c in payload["channel_scores"]))


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ProcessingIntegrationTests(unittest.TestCase):
    """The processing pipeline stores the attribution where the results page reads it."""

    storage_key = b"s" * 32

    def _run(self, enabled: bool):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from sqlmodel import Session

        from backend.app.api.recordings import public_explanation_payload
        from backend.app.database.repository import (
            get_session_by_public_id,
            list_explanations,
            list_predictions,
            list_recordings_for_session,
        )
        from backend.app.ml.seizure_transformer_inference import SeizureTransformerService
        from backend.tests.test_seizure_transformer import SOURCE_LABELS, FullPipelineTests

        service = SeizureTransformerService(None, network=_OneElectrodeNetwork(2))
        with tempfile.TemporaryDirectory() as directory, patch(
            "backend.app.services.processing_service.ENABLE_SEIZURE_TRANSFORMER_EXPLANATIONS", enabled
        ), patch("backend.app.services.processing_service.ST_EXPLAIN_IG_STEPS", 4):
            database = FullPipelineTests._process(
                self, Path(directory), SOURCE_LABELS, "SES-XAI", 0.0, service=service
            )
            with Session(database) as db:
                session = get_session_by_public_id(db, "SES-XAI")
                record = list_recordings_for_session(db, session.id)[0]
                predictions = list_predictions(db, record.id)
                explanations = list_explanations(db, [p.id for p in predictions])
                payloads = [public_explanation_payload(json.loads(e.explanation_data)) for e in explanations]
                return session, predictions, payloads

    def test_enabled_stores_one_integrated_gradients_attribution_per_event(self):
        session, predictions, payloads = self._run(True)
        self.assertEqual(session.status.value, "completed")
        attributions = [p["research_attribution"] for p in payloads if "research_attribution" in p]
        self.assertEqual(len(attributions), len(flagged_events(predictions)[:3]))
        self.assertGreaterEqual(len(attributions), 1)
        first = attributions[0]
        self.assertEqual(first["method"], METHOD)
        self.assertEqual(len(first["channel_scores"]), 19)
        self.assertEqual(first["top_channels"][0], ELECTRODE_LABELS[2])

    def test_disabled_stores_no_attribution(self):
        session, _predictions, payloads = self._run(False)
        self.assertEqual(session.status.value, "completed")
        self.assertFalse(any("research_attribution" in p for p in payloads))


if __name__ == "__main__":
    unittest.main()
