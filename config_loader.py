"""
Load configuration from config.yaml, with CLI override support.
"""

import os, sys, yaml

DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")


def load_config(path=None):
    if path is None:
        # Check CLI args: streamlit passes args after '--'
        argv = sys.argv[1:]
        if "--config" in argv:
            idx = argv.index("--config")
            if idx + 1 < len(argv):
                path = argv[idx + 1]

    if path is None:
        path = os.environ.get("DASHBOARD_CONFIG", DEFAULT_CONFIG_PATH)

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Config file not found: {path}\n"
            f"Copy config.yaml.example to config.yaml and edit paths."
        )

    with open(path) as f:
        cfg = yaml.safe_load(f)

    defaults = {
        "results_dir": ".",
        "python_bin": "python",
        "ecg_repo": ".",
        "model_name": "lvef_multi_image_ssl_undersampling_fixed",
        "yolov9_path": ".",
        "yolo_weights": "best.pt",
        "yolo_img_size": 1024,
        "yolo_conf_thres": 0.45,
        "yolo_iou_thres": 0.45,
        "ecg_layout_label": 1,
        "threshold": 0.2417,
        "port": 8502,
    }
    for k, v in defaults.items():
        cfg.setdefault(k, v)

    return cfg
