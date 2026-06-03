"""zero-fsod: few-shot object detection submission pipeline.

The detector ("ZERO") is treated as a black-box HTTP service. Everything in
this package builds prompts, calls the detector over the network, and turns the
raw detections into COCO submissions / evaluation metrics. No detector weights
or model source live here.

See :mod:`zero_fsod.client` for the HTTP client and the README for the
end-to-end pipeline.
"""

from zero_fsod.client import ZeroAPIClient

__all__ = ["ZeroAPIClient"]
__version__ = "0.1.0"
