"""Pipeline step implementations (the heavy CLI tools).

Each module here owns one pipeline stage end-to-end (argparse + logic) and
exposes ``main()``. The thin wrappers in ``zero_fsod/cli/`` and the console
scripts call into these. Small reusable helpers stay in the package root
(client, imaging, boxes, tta, prompts, detection, classifier, annotations,
artifacts, parallel); domain workflows live in ``zero_fsod/calibrate/``.
"""
