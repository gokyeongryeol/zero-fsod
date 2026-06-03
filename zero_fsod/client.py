"""HTTP client for a served ZERO-shot detector (litserve ``predict_image``).

The detector is deployed as an HTTP service exposing a single prediction
endpoint. This client mirrors the server's ``predict_image`` contract so the
rest of the pipeline never imports detector code.

Server contract::

    POST {base_url}{api_path}                 # default api_path="/invocations"
    GET  {base_url}{healthcheck_path}         # default "/ping"

Request JSON::

    {
        "search_image": "<URL | data URI | server-side path>",
        "queries": [
            {
                "prompt_image": "<image>",   # optional; required for visual prompts
                "prompts": [
                    {"text": str, "box": [x1,y1,x2,y2] | [],
                     "box_threshold": float, "multimodal_threshold": float},
                    ...
                ],
            },
            ...
        ],
        "apply_nms": "batched_nms" | null,
        "apply_topk": int | null,
        "apply_area_filter": float | null,
        "iou_threshold": float,
    }

When every prompt has an empty ``box`` the server runs **text** prompting; when
boxes are present it runs **visual** (semantic) prompting using ``prompt_image``.

Response JSON::

    {"output": [{"frame_index": int|None, "scores": [...], "labels": [...],
                 "boxes": [[x1,y1,x2,y2], ...], "text": [str, ...]}, ...]}

``predict_image`` returns ``response["output"]`` so a single-image request can be
indexed with ``[0]``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

import requests

from zero_fsod.imaging import ImageLike, encode_image_arg


class ZeroAPIClient:
    def __init__(
        self,
        base_url: str,
        api_path: str = "/invocations",
        healthcheck_path: str = "/ping",
        timeout: float = 120.0,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_path = api_path if api_path.startswith("/") else f"/{api_path}"
        self.healthcheck_path = (
            healthcheck_path if healthcheck_path.startswith("/") else f"/{healthcheck_path}"
        )
        self.timeout = timeout
        self.session = session or requests.Session()

    @property
    def predict_url(self) -> str:
        return f"{self.base_url}{self.api_path}"

    @property
    def health_url(self) -> str:
        return f"{self.base_url}{self.healthcheck_path}"

    def ping(self) -> bool:
        response = self.session.get(self.health_url, timeout=self.timeout)
        response.raise_for_status()
        return True

    @staticmethod
    def _encode_queries(queries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Encode any local ``prompt_image`` in the queries into a data URI.

        Text queries (no ``prompt_image`` / empty string) pass through untouched.
        """
        encoded: List[Dict[str, Any]] = []
        for query in queries:
            prompt_image = query.get("prompt_image")
            if prompt_image is None or prompt_image == "":
                encoded.append(query)
                continue
            encoded.append({**query, "prompt_image": encode_image_arg(prompt_image)})
        return encoded

    def predict_image(
        self,
        search_image: ImageLike,
        queries: List[Dict[str, Any]],
        apply_nms: Optional[str] = "batched_nms",
        apply_topk: Optional[int] = 300,
        apply_area_filter: Optional[float] = None,
        iou_threshold: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """Run detection on one image and return the list of per-image results.

        ``search_image`` may be a file path, URL, data URI, numpy array, or PIL
        image — arrays/paths are encoded client-side so the server needs no
        shared filesystem.
        """
        payload: Dict[str, Any] = {
            "search_image": encode_image_arg(search_image),
            "queries": self._encode_queries(queries),
            "apply_nms": apply_nms,
            "apply_topk": apply_topk,
            "apply_area_filter": apply_area_filter,
            "iou_threshold": iou_threshold,
        }
        response = self.session.post(self.predict_url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, Mapping) or "output" not in body:
            raise RuntimeError(
                f"Unexpected ZERO API response (missing 'output' key): {body!r}"
            )
        return list(body["output"])
