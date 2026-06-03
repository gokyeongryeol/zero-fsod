"""Per-domain calibration workflow (VLM-free port of the ``adapt`` pipeline).

Given a served detector, this:
  1. runs detection over the API and calibrates per-class score thresholds
     (F1-optimal, on the *valid* split — no test leakage),
  2. augments class prompts with aliases read from ``phrases.json`` (replacing
     the original VLM prompt generator), and
  3. trains a small second-stage classifier on detector proposals.

It writes ``prompts.json`` / ``classifier.pt`` / ``classifier_config.json`` — the
exact artifacts the submission tools consume via ``--adapt-artifact-root``.
The detector is reached only over HTTP; no detector source is imported.
"""

from zero_fsod.calibrate.config import CalibrateConfig
from zero_fsod.calibrate.workflow import CalibrateWorkflow, run_calibrate_workflow

__all__ = ["CalibrateConfig", "CalibrateWorkflow", "run_calibrate_workflow"]
