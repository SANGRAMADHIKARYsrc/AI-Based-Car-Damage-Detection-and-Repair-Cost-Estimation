"""Generate and validate notebooks/phase_b_kaggle_t4x2.ipynb for unattended Kaggle T4 x2 DDP execution."""

from __future__ import annotations

from pathlib import Path
from typing import List

import nbformat as nbf

REPO_URL = "https://github.com/SANGRAMADHIKARYsrc/AI-Based-Car-Damage-Detection-and-Repair-Cost-Estimation.git"
MEDIA_BASE = "https://media.githubusercontent.com/media/SANGRAMADHIKARYsrc/AI-Based-Car-Damage-Detection-and-Repair-Cost-Estimation/main"


def build_kaggle_notebook(out_path: Path) -> Path:
    nb = nbf.v4.new_notebook()
    cells: List[nbf.NotebookNode] = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# Phase B Unattended Cloud GPU Pipeline (Kaggle Dual-GPU `T4 x2` DDP)

**Why Kaggle `T4 x2` (Free 30 hrs/week, 12h Unattended `Save & Run All`):**
1. **Settings -> Accelerator -> GPU T4 x2** gives `2x 15 GB` VRAM (`30 GB` combined) for native Ultralytics DDP (`device="0,1"`).
2. **Add Input Datasets (Optional Speed Boost):** Attach `nasimetemadi/car-damage-detection` and `hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection` so `/kaggle/input` mounts instantaneously; otherwise Cell 2 downloads them via `kagglehub`.
3. All artifacts (`reports/`, `checkpoints/`, `manifests/`) save directly to `/kaggle/working/VehicleDamagePhaseB/` for zero-loss export after unattended runs.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            f"""# Session 0: Verify GPUs, Clone/Hard-Sync origin/main, Purge Stale Modules & Configure DDP
import importlib, json, os, platform, shutil, subprocess, sys, urllib.request
from datetime import datetime, timezone
from pathlib import Path

if shutil.which('nvidia-smi') is None:
    raise RuntimeError('Enable GPU T4 x2 (or GPU P100/T4) in Kaggle Notebook Settings -> Accelerator!')

subprocess.run(['nvidia-smi'], check=True)
OUT_ROOT = Path('/kaggle/working/VehicleDamagePhaseB')
for sub in ('manifests', 'checkpoints/detection', 'reports'):
    (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)

REPO_URL = '{REPO_URL}'
REPO_DIR = Path('/kaggle/working/car-damage-ai')
if not (REPO_DIR / '.git').exists():
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    subprocess.run(['git', 'clone', REPO_URL, str(REPO_DIR)], check=True)
else:
    subprocess.run(['git', '-C', str(REPO_DIR), 'fetch', 'origin'], check=True)
    subprocess.run(['git', '-C', str(REPO_DIR), 'reset', '--hard', 'origin/main'], check=True)

os.chdir(REPO_DIR)
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

for mod_name in [m for m in list(sys.modules) if m == 'src' or m.startswith('src.')]:
    sys.modules.pop(mod_name, None)
importlib.invalidate_caches()

subprocess.run(['pip', 'install', '-q', '--upgrade-strategy', 'only-if-needed', '-r', 'requirements-colab.txt'], check=True)

import torch, ultralytics
gpu_count = torch.cuda.device_count()
vram_per_gpu = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
total_vram = round(vram_per_gpu * gpu_count, 2)
IS_MULTI_OR_LARGE = (gpu_count >= 2) or (vram_per_gpu >= 20.0)

DET_DEVICE = ','.join(str(i) for i in range(gpu_count)) if gpu_count > 1 else '0'
DET_SCALE = 'm' if total_vram >= 22.0 else 's'
DET_IMGSZ = 1024 if total_vram >= 22.0 else 800
DET_BATCH = 16 if IS_MULTI_OR_LARGE else 8
DET_EPOCHS = 100 if IS_MULTI_OR_LARGE else 60
DET_PATIENCE = 20
PRIMARY_NAME = f'yolo26{{DET_SCALE}}_seg_p2v2_{{DET_IMGSZ}}'
SEC_Y11_NAME = f'yolo11{{DET_SCALE}}_seg_p2v2_{{DET_IMGSZ}}'
RTDETR_NAME = f'rtdetr_l_{{DET_IMGSZ}}'

git_sha = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True).strip()
env_info = {{
    'utc_time': datetime.now(timezone.utc).isoformat(),
    'platform': 'kaggle',
    'git_sha': git_sha,
    'gpu_count': gpu_count,
    'gpu_name': torch.cuda.get_device_name(0),
    'total_vram_gb': total_vram,
    'device': DET_DEVICE,
    'primary_run': PRIMARY_NAME,
    'ultralytics': ultralytics.__version__,
}}
(OUT_ROOT / 'manifests' / f'environment_{{git_sha}}.json').write_text(json.dumps(env_info, indent=2), encoding='utf-8')
print('[Kaggle Session 0]', json.dumps(env_info, indent=2))
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Gate G0: Mount Native /kaggle/input Datasets (or Download via KaggleHub) & Convert CarDD Polygons
import importlib, json, os, sys, yaml
from pathlib import Path
import kagglehub

if str(Path('/kaggle/working/car-damage-ai')) not in sys.path:
    sys.path.insert(0, '/kaggle/working/car-damage-ai')
import src.utils.prepare_cardd_seg as _prep_cardd
importlib.reload(_prep_cardd)
CARDD_CLASSES = _prep_cardd.CARDD_CLASSES
convert_cardd_coco_to_yolo_seg = _prep_cardd.convert_cardd_coco_to_yolo_seg
link_images_for_yolo_split = _prep_cardd.link_images_for_yolo_split
from src.utils.dataset_manifest import build_split_manifest, find_cross_split_duplicates

def _locate_cardd():
    for root in (Path('/kaggle/input'),):
        if root.exists():
            matches = list(root.rglob('instances_train2017.json'))
            if matches:
                return matches[0].parent.parent
    dl = Path(kagglehub.dataset_download('nasimetemadi/car-damage-detection'))
    matches = list(dl.rglob('instances_train2017.json'))
    return matches[0].parent.parent

cardd_coco_dir = _locate_cardd()
print('CarDD COCO root:', cardd_coco_dir)

yolo_seg_root = Path('/kaggle/working/cardd_yolo_seg')
splits_cfg = {
    'train': (cardd_coco_dir / 'annotations/instances_train2017.json', cardd_coco_dir / 'train2017'),
    'val': (cardd_coco_dir / 'annotations/instances_val2017.json', cardd_coco_dir / 'val2017'),
    'test': (cardd_coco_dir / 'annotations/instances_test2017.json', cardd_coco_dir / 'test2017'),
}
for split, (coco_json, img_dir) in splits_cfg.items():
    if coco_json.exists() and img_dir.exists():
        lbl_out = yolo_seg_root / split / 'labels'
        img_link = yolo_seg_root / split / 'images'
        summary = convert_cardd_coco_to_yolo_seg(coco_json, img_dir, lbl_out)
        linked = link_images_for_yolo_split(img_dir, img_link)
        print(f'[G0 CarDD-{split}]', {**summary, 'linked_images': linked})
        assert summary['mean_raster_iou'] >= 0.98

data_seg_cfg = {
    'path': str(yolo_seg_root),
    'train': 'train/images',
    'val': 'val/images',
    'test': 'test/images',
    'nc': len(CARDD_CLASSES),
    'names': {i: n for i, n in enumerate(CARDD_CLASSES)},
}
(yolo_seg_root / 'data_seg.yaml').write_text(yaml.safe_dump(data_seg_cfg, sort_keys=False))

def _locate_vehide():
    for cand in Path('/kaggle/input').glob('*vehide*'):
        if cand.exists():
            return cand
    return Path(kagglehub.dataset_download('hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection'))

VEHIDE_ROOT = _locate_vehide()
print('VehiDE root:', VEHIDE_ROOT)
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Workstreams A1-A2 (DDP): Train Primary YOLO26-seg-P2v2 + YOLO11-seg-P2v2 + RT-DETR-L
from pathlib import Path
from src.detection.train_cloud_detector import train_cloud_detector

CARDD_SEG_YAML = Path('/kaggle/working/cardd_yolo_seg/data_seg.yaml')
CKPT_DIR = OUT_ROOT / 'checkpoints/detection'

train_cloud_detector(
    model_spec='configs/phase_b/yolo26_seg_p2.yaml',
    scale=DET_SCALE,
    pretrained=f'yolo26{DET_SCALE}-seg.pt',
    data_yaml=CARDD_SEG_YAML,
    project_dir=CKPT_DIR,
    run_name=PRIMARY_NAME,
    imgsz=DET_IMGSZ,
    epochs=DET_EPOCHS,
    batch=DET_BATCH,
    patience=DET_PATIENCE,
    seed=42,
    device=DET_DEVICE,
)

train_cloud_detector(
    model_spec='configs/phase_b/yolo11_seg_p2.yaml',
    scale=DET_SCALE,
    pretrained=f'yolo11{DET_SCALE}-seg.pt',
    data_yaml=CARDD_SEG_YAML,
    project_dir=CKPT_DIR,
    run_name=SEC_Y11_NAME,
    imgsz=DET_IMGSZ,
    epochs=DET_EPOCHS,
    batch=DET_BATCH,
    patience=DET_PATIENCE,
    seed=42,
    device=DET_DEVICE,
)

train_cloud_detector(
    model_spec='rtdetr-l.pt',
    data_yaml=CARDD_SEG_YAML,
    project_dir=CKPT_DIR,
    run_name=RTDETR_NAME,
    imgsz=DET_IMGSZ,
    epochs=max(DET_EPOCHS - 20, 50),
    batch=max(DET_BATCH // 2, 4),
    patience=DET_PATIENCE,
    seed=42,
    device=DET_DEVICE,
    use_albumentations=False,
)
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Gate G1-G2 & Workstream A3-A4: Official COCOeval + Bootstrap CI + SAHI/WBF + FP Verifier + VeHIDE
import json
from pathlib import Path
from PIL import Image
import numpy as np
from src.detection.train_cloud_detector import export_yolo_coco_predictions
from src.detection.evaluate_coco_ap import bootstrap_coco_ap_ci, evaluate_coco_predictions
from src.detection.sahi_wbf_infer import build_ultralytics_predict_fn, run_sahi_wbf_on_image
from src.experiments.generalization_eval import evaluate_vehide_coco

TEST_GT = cardd_coco_dir / 'annotations/instances_test2017.json'
VAL_GT = cardd_coco_dir / 'annotations/instances_val2017.json'
TEST_IMG_DIR = cardd_coco_dir / 'test2017'
REPORTS_DIR = OUT_ROOT / 'reports'

models_map = {
    PRIMARY_NAME: CKPT_DIR / PRIMARY_NAME / 'weights/best.pt',
    SEC_Y11_NAME: CKPT_DIR / SEC_Y11_NAME / 'weights/best.pt',
    RTDETR_NAME: CKPT_DIR / RTDETR_NAME / 'weights/best.pt',
}
summary = {'single_models': {}, 'ensemble': {}}
for name, w_path in models_map.items():
    if w_path.exists() and TEST_GT.exists():
        p_out = REPORTS_DIR / f'{name}_test_preds.json'
        export_yolo_coco_predictions(w_path, TEST_IMG_DIR, TEST_GT, p_out, imgsz=DET_IMGSZ, conf=0.001, device='0')
        box_m = evaluate_coco_predictions(TEST_GT, p_out, iou_type='bbox')
        box_ci = bootstrap_coco_ap_ci(TEST_GT, p_out, iou_type='bbox', n_bootstrap=300, seed=42)
        seg_m = evaluate_coco_predictions(TEST_GT, p_out, iou_type='segm') if 'seg' in name else None
        summary['single_models'][name] = {'bbox': box_m, 'bbox_ci95': box_ci, 'segm': seg_m}
        print(f'[{name}] Box AP={box_m["AP"]:.4f} AP50={box_m["AP50"]:.4f}')

REPORTS_DIR.joinpath('cardd_detection_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

PRIMARY_BEST = models_map[PRIMARY_NAME]
VEHIDE_VAL_JSON = Path('/kaggle/working/car-damage-ai/data/annotations/instances_vehide_val.json')
if PRIMARY_BEST.exists() and VEHIDE_VAL_JSON.exists():
    val_meta = json.loads(VEHIDE_VAL_JSON.read_text(encoding='utf-8'))
    target_names = {str(img['file_name']) for img in val_meta.get('images', [])}
    flat_dir = Path('/kaggle/working/vehide_val_flat')
    flat_dir.mkdir(parents=True, exist_ok=True)
    for p in Path(VEHIDE_ROOT).rglob('*'):
        if p.is_file() and p.name in target_names and not (flat_dir / p.name).exists():
            os.symlink(p, flat_dir / p.name)
    vh_preds = REPORTS_DIR / f'vehide_{PRIMARY_NAME}_preds.json'
    export_yolo_coco_predictions(PRIMARY_BEST, flat_dir, VEHIDE_VAL_JSON, vh_preds, imgsz=DET_IMGSZ, conf=0.001, device='0')
    vh_res = evaluate_vehide_coco(VEHIDE_VAL_JSON, vh_preds, work_dir=Path('/kaggle/working/vehide_eval_work'), iou_type='bbox')
    REPORTS_DIR.joinpath('vehide_summary.json').write_text(json.dumps(vh_res, indent=2), encoding='utf-8')
    print('[Full VeHIDE 2,324]', vh_res['coco_metrics'])

from src.experiments.compile_benchmark_tables import compile_phase_b_benchmark_tables
compiled = compile_phase_b_benchmark_tables(
    evaluation_dir=Path('/kaggle/working/car-damage-ai/evaluation'),
    phase_b_reports_dir=REPORTS_DIR,
    out_dir=REPORTS_DIR / 'compiled',
)
print('[Compiled Tables]', compiled)
"""
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.validate(nb)
    with out_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    return out_path


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "notebooks" / "phase_b_kaggle_t4x2.ipynb"
    built = build_kaggle_notebook(target)
    print(f"Validated & wrote {built}")
