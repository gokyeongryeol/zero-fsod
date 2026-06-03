from dataclasses import dataclass


@dataclass
class CalibrateConfig:
    """Configuration for the calibration + classifier-training workflow."""

    # Detector service.
    zero_api_base_url: str
    dataset_dir: str
    output_dir: str
    device: str
    zero_api_timeout: float = 120.0
    zero_api_path: str = "/invocations"
    zero_api_healthcheck_path: str = "/ping"

    # Splits. Calibration / evaluation runs on `calibration_split_name` — keep it
    # off the held-out test split (default `valid`) so thresholds aren't tuned on test.
    train_split_name: str = "train"
    calibration_split_name: str = "valid"
    # Prefer a densified merged_annotation_fuse.json (if present) over the raw
    # _annotations.coco.json for BOTH splits. Cleaner classifier negatives +
    # consistency with the evaluator. Falls back automatically when absent.
    prefer_relabeled: bool = True

    # Detection / calibration.
    seed: int = 42
    box_threshold: float = 0.03
    multimodal_threshold: float = 0.03
    iou_threshold: float = 0.5
    apply_topk: int = 300
    nested_suppression_threshold: float = 0.85

    # Prompt aliases (replaces the VLM prompt generator).
    phrases_json: str = "phrases.json"
    phrases_domain: str = ""  # defaults to basename(dataset_dir)
    max_aliases_per_category: int = 0  # 0 = use all aliases from phrases.json

    # Second-stage classifier.
    classifier_model: str = "vit"
    classifier_epochs: int = 3
    classifier_batch_size: int = 8
    classifier_lr: float = 3e-4
    classifier_image_size: int = 224
    classifier_val_fraction: float = 0.2
    classifier_patience: int = 3
    classifier_lora_r: int = 0
    classifier_lora_alpha: int = 16
    classifier_lora_target: str = "qv"
    classifier_model_name: str = "google/siglip2-base-patch16-224"
    background_containment_threshold: float = 0.7

    dump_step_state: bool = True
