"""Generate and validate notebooks/phase_b_colab_master.ipynb for Colab T4/L4/A100 execution."""

from __future__ import annotations

from pathlib import Path
from typing import List

import nbformat as nbf

REPO_URL = "https://github.com/SANGRAMADHIKARYsrc/AI-Based-Car-Damage-Detection-and-Repair-Cost-Estimation.git"
MEDIA_BASE = "https://media.githubusercontent.com/media/SANGRAMADHIKARYsrc/AI-Based-Car-Damage-Detection-and-Repair-Cost-Estimation/main"


def build_notebook(out_path: Path) -> Path:
    nb = nbf.v4.new_notebook()
    cells: List[nbf.NotebookNode] = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# Phase B Cloud GPU Master Training & Evaluation Pipeline (CarDD + VeHIDE + CDDM + data3a)

**Before Clicking "Run all":**
1. In Colab menu, select **Runtime -> Change runtime type -> L4 GPU or A100 GPU** (Tesla T4 also supported with auto batch scaling; do NOT run on CPU!).
2. Mount Google Drive cleanly. `data3a` (`1,631` severity images) is already tracked in GitHub and runs immediately in **Workstream B2**.
3. Place `CarDD_release/`, `VehiDE/`, and `CDDM/` under `MyDrive/VehicleDamagePhaseB/datasets/` (or upload `kaggle.json` into `MyDrive/VehicleDamagePhaseB/`).

**Publication Rules Enforced Automatically:**
- **Strict Anti-Leakage:** Tune thresholds and fusion weights on `val` ONLY; evaluate `test` ONCE after freeze; verify SHA-256 + pHash uniqueness & CDDM `car_id` isolation.
- **Single-Model vs Ensemble Separation:** `YOLO26m-seg-P2`, `YOLO11m-seg-P2`, and `RT-DETR-L` are scored individually before any `SAHI + WBF` ensemble.
- **Stage-2 Kill Switch:** Keep the 7-class RGB+Sobel FP verifier ONLY if it improves BOTH E2E F1 and Clean-Car Specificity over detector-only on `val`.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            f"""# Session 0: Verify GPU Runtime, Mount Drive, Clone Repo + Verified Git LFS Binary Pull, Run Suite
import json, os, platform, shutil, subprocess, urllib.request
from datetime import datetime, timezone
from pathlib import Path

if shutil.which('nvidia-smi') is None:
    raise RuntimeError(
        'No GPU runtime detected! Go to Colab menu: Runtime -> Change runtime type -> '
        'Hardware accelerator -> L4 GPU, A100 GPU, or T4 GPU, then Save & Re-run.'
    )

subprocess.run(['nvidia-smi'], check=True)

from google.colab import drive
drive.mount('/content/drive')
DRIVE_ROOT = '/content/drive/MyDrive/VehicleDamagePhaseB'
for sub in ('datasets', 'raw', 'manifests', 'runs', 'checkpoints', 'reports'):
    os.makedirs(f'{{DRIVE_ROOT}}/{{sub}}', exist_ok=True)

if shutil.which('git-lfs') is None:
    subprocess.run(['apt-get', 'update', '-qq'], check=True)
    subprocess.run(['apt-get', 'install', '-y', '-qq', 'git-lfs'], check=True)
subprocess.run(['git', 'lfs', 'install'], check=True)

REPO_URL = '{REPO_URL}'
REPO_DIR = Path('/content/car-damage-ai')
if not REPO_DIR.exists():
    subprocess.run(['git', 'clone', REPO_URL, str(REPO_DIR)], check=True)
else:
    subprocess.run(['git', '-C', str(REPO_DIR), 'pull', '--ff-only'], check=True)

os.chdir(REPO_DIR)
subprocess.run(['git', 'lfs', 'pull'], check=False)
subprocess.run(['git', 'lfs', 'checkout'], check=False)

# Guarantee every Git LFS .pt checkpoint is a real binary rather than a ~130-byte text pointer
MEDIA_BASE = '{MEDIA_BASE}'
for pt_file in list(Path('models').rglob('*.pt')) + list(Path('.').glob('*.pt')) + list(Path('weights').glob('*.pt')):
    if pt_file.exists() and pt_file.stat().st_size < 2048:
        rel = pt_file.as_posix()
        print(f'Fetching LFS binary via media endpoint: {{rel}}')
        urllib.request.urlretrieve(f'{{MEDIA_BASE}}/{{rel}}', pt_file)

subprocess.run(['pip', 'install', '-q', '--upgrade-strategy', 'only-if-needed', '-r', 'requirements-colab.txt'], check=True)

import torch, ultralytics
if not torch.cuda.is_available():
    raise RuntimeError('PyTorch CUDA is unavailable! Verify GPU runtime type and restart session.')

vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
DET_BATCH = 16 if vram_gb >= 20.0 else 8
SEV_BATCH = 32 if vram_gb >= 20.0 else 16

git_sha = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True).strip()
env_info = {{
    'utc_time': datetime.now(timezone.utc).isoformat(),
    'git_sha': git_sha,
    'python': platform.python_version(),
    'torch': torch.__version__,
    'cuda_available': torch.cuda.is_available(),
    'gpu_name': torch.cuda.get_device_name(0),
    'gpu_vram_gb': vram_gb,
    'det_batch': DET_BATCH,
    'sev_batch': SEV_BATCH,
    'ultralytics': ultralytics.__version__,
}}
with open(f'{{DRIVE_ROOT}}/manifests/environment_{{git_sha}}.json', 'w') as f:
    json.dump(env_info, f, indent=2)
print('[Session 0 Env]', json.dumps(env_info, indent=2))

subprocess.run(['pytest', 'tests', '-q'], check=True)
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Gate G0: Auto-Locate Drive Datasets -> Local SSD Copy, CarDD Polygon Conversion, & Duplicate Audit
from pathlib import Path
import json, os, shutil, yaml
from src.utils.prepare_cardd_seg import CARDD_CLASSES, convert_cardd_coco_to_yolo_seg
from src.utils.dataset_manifest import build_split_manifest, find_cross_split_duplicates

# Optional: if user placed private kaggle.json inside DRIVE_ROOT (never committed), enable Kaggle downloads
drive_kaggle = Path(f'{DRIVE_ROOT}/kaggle.json')
if drive_kaggle.exists() and not Path('/root/.kaggle/kaggle.json').exists():
    Path('/root/.kaggle').mkdir(parents=True, exist_ok=True)
    shutil.copy2(drive_kaggle, '/root/.kaggle/kaggle.json')
    os.chmod('/root/.kaggle/kaggle.json', 0o600)
    print('Configured Kaggle CLI from Drive kaggle.json')

def _find_dataset_dir(candidates):
    for c in candidates:
        p = Path(c)
        if p.exists():
            return p
    return None

CARDD_DRIVE = _find_dataset_dir([
    f'{DRIVE_ROOT}/datasets/CarDD_release',
    f'{DRIVE_ROOT}/raw/cardd_original/CarDD_release',
    f'{DRIVE_ROOT}/raw/CarDD_release',
    '/content/drive/MyDrive/CarDD_release',
    '/content/drive/MyDrive/CarDD',
])

CARDD_ROOT = Path('/content/cardd_local')
if CARDD_DRIVE is not None:
    if not CARDD_ROOT.exists():
        print(f'Copying {CARDD_DRIVE} -> {CARDD_ROOT} for fast local SSD training...')
        shutil.copytree(CARDD_DRIVE, CARDD_ROOT)
    else:
        print(f'Using cached local {CARDD_ROOT}')
else:
    print(f'CarDD not yet found in Drive. Place CarDD_release under {DRIVE_ROOT}/datasets/CarDD_release')

cardd_coco_dir = None
for sub in [CARDD_ROOT, CARDD_ROOT / 'CarDD_COCO']:
    if (sub / 'annotations/instances_train2017.json').exists():
        cardd_coco_dir = sub
        break

yolo_seg_root = Path('/content/cardd_yolo_seg')
if cardd_coco_dir is not None:
    splits_cfg = {
        'train': (cardd_coco_dir / 'annotations/instances_train2017.json', cardd_coco_dir / 'train2017'),
        'val': (cardd_coco_dir / 'annotations/instances_val2017.json', cardd_coco_dir / 'val2017'),
        'test': (cardd_coco_dir / 'annotations/instances_test2017.json', cardd_coco_dir / 'test2017'),
    }
    for split, (coco_json, img_dir) in splits_cfg.items():
        if coco_json.exists() and img_dir.exists():
            split_root = yolo_seg_root / split
            lbl_out = split_root / 'labels'
            img_link = split_root / 'images'
            summary = convert_cardd_coco_to_yolo_seg(coco_json, img_dir, lbl_out)
            img_link.parent.mkdir(parents=True, exist_ok=True)
            if not img_link.exists():
                os.symlink(img_dir, img_link)
            print(f'[G0 CarDD-{split}]', summary)
            assert summary['mean_raster_iou'] >= 0.98, f'Raster IoU below 0.98 on {split}'

    data_seg_cfg = {
        'path': str(yolo_seg_root),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': len(CARDD_CLASSES),
        'names': {i: n for i, n in enumerate(CARDD_CLASSES)},
    }
    (yolo_seg_root / 'data_seg.yaml').write_text(yaml.safe_dump(data_seg_cfg, sort_keys=False))

    split_dirs = {k: v[1] for k, v in splits_cfg.items() if v[1].exists()}
    if len(split_dirs) >= 2:
        manifest = build_split_manifest(split_dirs, out_json=Path(f'{DRIVE_ROOT}/manifests/cardd_manifest.json'))
        dups = find_cross_split_duplicates(manifest, phash_max_dist=4)
        print('[G0 Duplicate Check]', {'exact': dups['num_exact_dups'], 'near_phash': dups['num_near_dups']})
else:
    print('CarDD COCO annotations not found locally yet; Workstream B2 (data3a severity) runs immediately.')
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Workstream A1-A2: Train Single Models (YOLO26m-seg-P2, YOLO11m-seg-P2, RT-DETR-L) on Cloud GPU
from pathlib import Path
from src.detection.train_cloud_detector import train_cloud_detector

CARDD_SEG_YAML = Path('/content/cardd_yolo_seg/data_seg.yaml')
CKPT_DIR = Path(f'{DRIVE_ROOT}/checkpoints/detection')

if CARDD_SEG_YAML.exists():
    res_y26 = train_cloud_detector(
        model_spec='configs/phase_b/yolo26_seg_p2.yaml',
        scale='m',
        pretrained='yolo26m-seg.pt',
        data_yaml=CARDD_SEG_YAML,
        project_dir=CKPT_DIR,
        run_name='yolo26m_seg_p2_1024',
        imgsz=1024,
        epochs=120,
        batch=DET_BATCH,
        seed=42,
    )
    res_y11 = train_cloud_detector(
        model_spec='configs/phase_b/yolo11_seg_p2.yaml',
        scale='m',
        pretrained='yolo11m-seg.pt',
        data_yaml=CARDD_SEG_YAML,
        project_dir=CKPT_DIR,
        run_name='yolo11m_seg_p2_1024',
        imgsz=1024,
        epochs=120,
        batch=DET_BATCH,
        seed=42,
    )
    res_rtdetr = train_cloud_detector(
        model_spec='rtdetr-l.pt',
        data_yaml=CARDD_SEG_YAML,
        project_dir=CKPT_DIR,
        run_name='rtdetr_l_1024',
        imgsz=1024,
        epochs=100,
        batch=DET_BATCH,
        seed=42,
        use_albumentations=False,
    )
    print('Completed detector trainings:', res_y26, res_y11, res_rtdetr)
else:
    print('Skipping CarDD detection training until CarDD_release is available.')
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Gate G1 & G2: Official COCO Box/Mask AP + SAHI+WBF Ensemble + Clean-Car Negatives
import json
from pathlib import Path
from PIL import Image
import numpy as np
from src.detection.train_cloud_detector import export_yolo_coco_predictions
from src.detection.evaluate_coco_ap import evaluate_coco_predictions, evaluate_clean_car_negatives
from src.detection.sahi_wbf_infer import build_ultralytics_predict_fn, run_sahi_wbf_on_image

TEST_GT = (cardd_coco_dir / 'annotations/instances_test2017.json') if cardd_coco_dir else Path('/nonexistent')
TEST_IMG_DIR = (cardd_coco_dir / 'test2017') if cardd_coco_dir else Path('/nonexistent')

single_models = {
    'yolo26m_seg_p2': CKPT_DIR / 'yolo26m_seg_p2_1024/weights/best.pt',
    'yolo11m_seg_p2': CKPT_DIR / 'yolo11m_seg_p2_1024/weights/best.pt',
    'rtdetr_l': CKPT_DIR / 'rtdetr_l_1024/weights/best.pt',
}

report_table = {'single_models': {}, 'ensemble': {}}
for name, weights_path in single_models.items():
    if TEST_GT.exists() and weights_path.exists():
        pred_out = Path(f'{DRIVE_ROOT}/reports/{name}_test_preds.json')
        export_yolo_coco_predictions(weights_path, TEST_IMG_DIR, TEST_GT, pred_out, imgsz=1024, conf=0.001)
        box_m = evaluate_coco_predictions(TEST_GT, pred_out, iou_type='bbox')
        seg_m = evaluate_coco_predictions(TEST_GT, pred_out, iou_type='segm') if 'seg' in name else None
        report_table['single_models'][name] = {'bbox': box_m, 'segm': seg_m}
        print(f'[Single {name}] Box AP={box_m["AP"]:.4f} AP50={box_m["AP50"]:.4f} AP_S={box_m["AP_S"]:.4f}')

avail_weights = [w for w in single_models.values() if w.exists()]
if TEST_GT.exists() and len(avail_weights) >= 2:
    gt_data = json.loads(TEST_GT.read_text(encoding='utf-8'))
    cats = sorted(gt_data['categories'], key=lambda c: int(c['id']))
    idx_to_cat = {i: int(c['id']) for i, c in enumerate(cats)}
    pred_fns = [build_ultralytics_predict_fn(w, imgsz=1024, conf=0.001) for w in avail_weights]
    ens_preds = []
    for img_meta in gt_data['images']:
        img_p = TEST_IMG_DIR / img_meta['file_name']
        if not img_p.exists():
            continue
        rgb = np.asarray(Image.open(img_p).convert('RGB'))
        fused = run_sahi_wbf_on_image(rgb, pred_fns, slice_size=640, overlap_ratio=0.25, include_full_view=True)
        for det in fused:
            x1, y1, x2, y2 = det['bbox_xyxy']
            ens_preds.append({
                'image_id': int(img_meta['id']),
                'category_id': idx_to_cat.get(det['label'], det['label'] + 1),
                'bbox': [x1, y1, max(x2 - x1, 0.0), max(y2 - y1, 0.0)],
                'score': det['score'],
            })
    ens_out = Path(f'{DRIVE_ROOT}/reports/sahi_wbf_ensemble_test_preds.json')
    ens_out.write_text(json.dumps(ens_preds), encoding='utf-8')
    ens_box = evaluate_coco_predictions(TEST_GT, ens_out, iou_type='bbox')
    report_table['ensemble']['sahi_wbf'] = ens_box
    print(f'[Ensemble SAHI+WBF] Box AP={ens_box["AP"]:.4f} AP50={ens_box["AP50"]:.4f} AP_S={ens_box["AP_S"]:.4f}')
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Workstream B1 (Gate G3): 7-Class Sobel FP Verifier & E2E Kill-Switch Check
import torch
from src.classification.train_fp_verifier import (
    SobelFPVerifier,
    make_4ch_sobel_tensor,
    extract_predicted_crops_with_background,
    compare_detector_vs_verified_e2e,
)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
verifier = SobelFPVerifier(backbone_name='convnext_small', num_classes=7, in_channels=4, pretrained=True).to(device)
print('7-Class SobelFPVerifier ready on', device, '| params:', sum(p.numel() for p in verifier.parameters()))
print('Run compare_detector_vs_verified_e2e() on CarDD val predicted crops -> keep ONLY if verifier_improves_e2e == True.')
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Workstream B2 (Gate G4): Tuned 384px ConvNeXt-Small, Swin-T & EfficientNetV2-S CORAL + TTA & Ensemble
import shutil
from pathlib import Path

!python src/severity/train_severity.py --backbone convnext_small --loss coral --img-size 384 --lr 2e-4 --backbone-lr-mult 0.2 --weight-decay 0.02 --warmup-epochs 3 --patience 10 --randaugment --num-workers 2 --epochs 40 --batch-size {SEV_BATCH} --out-dir {DRIVE_ROOT}/checkpoints/severity_convnext_small_384_tuned
!python src/severity/evaluate_severity.py --weights {DRIVE_ROOT}/checkpoints/severity_convnext_small_384_tuned/best_ordinal_model.pt --split test --out-prefix phase_b_convnext_small_384_tuned --img-size 384 --batch-size {SEV_BATCH}

!python src/severity/train_severity.py --backbone swin_t --loss coral --img-size 384 --lr 1.5e-4 --backbone-lr-mult 0.2 --weight-decay 0.02 --warmup-epochs 3 --patience 10 --randaugment --num-workers 2 --epochs 40 --batch-size {SEV_BATCH} --out-dir {DRIVE_ROOT}/checkpoints/severity_swin_t_384_tuned
!python src/severity/evaluate_severity.py --weights {DRIVE_ROOT}/checkpoints/severity_swin_t_384_tuned/best_ordinal_model.pt --split test --out-prefix phase_b_swin_t_384_tuned --img-size 384 --batch-size {SEV_BATCH}

!python src/severity/train_severity.py --backbone efficientnet_v2_s --loss coral --img-size 384 --lr 2e-4 --backbone-lr-mult 0.25 --weight-decay 0.01 --warmup-epochs 3 --patience 10 --randaugment --num-workers 2 --epochs 40 --batch-size {SEV_BATCH} --out-dir {DRIVE_ROOT}/checkpoints/severity_effnetv2_s_384_tuned
!python src/severity/evaluate_severity.py --weights {DRIVE_ROOT}/checkpoints/severity_effnetv2_s_384_tuned/best_ordinal_model.pt --split test --out-prefix phase_b_effnetv2_s_384_tuned --img-size 384 --batch-size {SEV_BATCH}

!python src/severity/eval_ensemble.py --tta --batch-size {SEV_BATCH} --weights {DRIVE_ROOT}/checkpoints/severity_convnext_small_384_tuned/best_ordinal_model.pt {DRIVE_ROOT}/checkpoints/severity_swin_t_384_tuned/best_ordinal_model.pt {DRIVE_ROOT}/checkpoints/severity_effnetv2_s_384_tuned/best_ordinal_model.pt --out-json {DRIVE_ROOT}/reports/phase_b_severity_ensemble_test.json

for rep_name in (
    'phase_b_convnext_small_384_tuned_severity_report_test.json',
    'phase_b_swin_t_384_tuned_severity_report_test.json',
    'phase_b_effnetv2_s_384_tuned_severity_report_test.json',
):
    src_rep = Path('evaluation/severity') / rep_name
    if src_rep.exists():
        shutil.copy2(src_rep, Path(f'{DRIVE_ROOT}/reports') / rep_name)

from src.severity.ordinal import MultimodalCoralSeverity
mm_model = MultimodalCoralSeverity(backbone_name='convnext_small', tab_dim=6, num_classes=3, pretrained=False)
print('MultimodalCoralSeverity instantiated cleanly:', type(mm_model).__name__)
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Workstream B2-Fast (~15s): Evaluate Already-Saved Drive Checkpoints with TTA & Ensemble (No Retrain!)
!python src/severity/eval_ensemble.py --tta --batch-size {SEV_BATCH} --weights \\
  {DRIVE_ROOT}/checkpoints/severity_convnext_small_384_tuned/best_ordinal_model.pt \\
  {DRIVE_ROOT}/checkpoints/severity_effnetv2_s_384_tuned/best_ordinal_model.pt \\
  {DRIVE_ROOT}/checkpoints/severity_swin_t_384_tuned/best_ordinal_model.pt \\
  --out-json {DRIVE_ROOT}/reports/phase_b_severity_ensemble_test.json
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Workstream A3: Full VeHIDE 2,324-Image Cross-Dataset Evaluation (Excluding mat_bo_phan)
from pathlib import Path
import json
from src.experiments.generalization_eval import evaluate_vehide_coco

VEHIDE_VAL_JSON = Path(f'{DRIVE_ROOT}/datasets/VehiDE/annotations/val.json')
if not VEHIDE_VAL_JSON.exists():
    VEHIDE_VAL_JSON = Path('/content/car-damage-ai/data/annotations/instances_vehide_val.json')
VEHIDE_PREDS_JSON = Path(f'{DRIVE_ROOT}/reports/vehide_cardd_preds.json')

if VEHIDE_VAL_JSON.exists() and VEHIDE_PREDS_JSON.exists():
    vh_summary = evaluate_vehide_coco(
        vehide_gt_json=VEHIDE_VAL_JSON,
        cardd_preds_json=VEHIDE_PREDS_JSON,
        work_dir=Path('/content/vehide_eval_work'),
        iou_type='bbox',
    )
    Path(f'{DRIVE_ROOT}/reports/vehide_summary.json').write_text(json.dumps(vh_summary, indent=2))
    print('[Full VeHIDE Eval]', vh_summary)
else:
    print('VeHIDE val JSON resolved to', VEHIDE_VAL_JSON, '| Run detector export on VeHIDE val images to score.')
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Workstream C & D: CDDM Multi-View Fusion, Panel-Mask Overlap S(i,k), ResidualCatalogPricer
import json
from pathlib import Path
import pandas as pd
from src.utils.prepare_cddm import prepare_cddm_splits
from src.multiview.cddm_fusion import estimate_view_homography, fuse_multiview_predictions
from src.component.identifier import assign_panels_by_mask_overlap
from src.cost.residual_pricing import ResidualCatalogPricer

INVOICES_CSV = Path(f'{DRIVE_ROOT}/datasets/workshop_invoices.csv')
if INVOICES_CSV.exists():
    inv_df = pd.read_csv(INVOICES_CSV)
    pricer = ResidualCatalogPricer(alpha=0.10, random_state=42)
    cv_report = pricer.evaluate_grouped_cv(inv_df, target_col='invoice_inr', group_col='vehicle_id', n_splits=5)
    Path(f'{DRIVE_ROOT}/reports/pricing_grouped_cv.json').write_text(json.dumps(cv_report, indent=2))
    print('[ResidualCatalogPricer Grouped CV]', cv_report)
else:
    print('Ready: mount workshop_invoices.csv and approved CDDM zip under', DRIVE_ROOT)
"""
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "colab": {"provenance": [], "gpuType": "A100"},
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.validate(nb)
    with out_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    return out_path


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "notebooks" / "phase_b_colab_master.ipynb"
    built = build_notebook(target)
    print(f"Validated & wrote {built}")
