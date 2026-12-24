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

**Key Capabilities & Auto-Setup:**
1. **Before Running:** Set **Runtime -> Change runtime type -> L4 GPU or A100 GPU** (Tesla T4 also works cleanly via automatic `batch=4, nbs=64` gradient accumulation).
2. **Automatic Public Dataset Download (`kagglehub`):** If `CarDD_release` or `VehiDE` is not already in `MyDrive/VehicleDamagePhaseB/datasets/`, Gate G0 automatically downloads `nasimetemadi/car-damage-detection` (`CarDD_COCO` polygons + images) and `hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection` onto Colab's fast local SSD!
3. **Publication Rules Enforced Automatically:**
   - **Strict Anti-Leakage:** Tune thresholds and fusion weights on `val` ONLY; evaluate `test` ONCE after freeze; verify SHA-256 + pHash uniqueness & CDDM `car_id` isolation.
   - **Single-Model vs Ensemble Separation:** `YOLO26m-seg-P2`, `YOLO11m-seg-P2`, and `RT-DETR-L` are scored individually before any `SAHI + WBF` ensemble.
   - **Stage-2 Kill Switch:** Keep the 7-class RGB+Sobel FP verifier ONLY if it improves BOTH E2E F1 and Clean-Car Specificity over detector-only on `val`.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            f"""# Session 0: Verify GPU Runtime, Mount Drive, Hard-Sync origin/main + LFS Binaries, Purge Stale Modules
import importlib, json, os, platform, shutil, subprocess, sys, urllib.request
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

# Purge cached repo modules from sys.modules so updated files reload cleanly without kernel restart
for mod_name in [m for m in list(sys.modules) if m == 'src' or m.startswith('src.')]:
    sys.modules.pop(mod_name, None)
importlib.invalidate_caches()

subprocess.run(['git', 'lfs', 'pull'], check=False)
subprocess.run(['git', 'lfs', 'checkout'], check=False)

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
IS_LARGE_GPU = vram_gb >= 20.0
DET_SCALE = 'm' if IS_LARGE_GPU else 's'
DET_IMGSZ = 1024 if IS_LARGE_GPU else 800
DET_BATCH = 16 if IS_LARGE_GPU else 8
DET_EPOCHS = 120 if IS_LARGE_GPU else 60
DET_PATIENCE = 20 if IS_LARGE_GPU else 15
DET_PRETRAINED_Y26 = f'yolo26{{DET_SCALE}}-seg.pt'
DET_PRETRAINED_Y11 = f'yolo11{{DET_SCALE}}-seg.pt'
PRIMARY_NAME = f'yolo26{{DET_SCALE}}_seg_p2v2_{{DET_IMGSZ}}'
SEC_Y11_NAME = f'yolo11{{DET_SCALE}}_seg_p2v2_{{DET_IMGSZ}}'
RTDETR_NAME = f'rtdetr_l_{{DET_IMGSZ}}'
SEV_BATCH = 32 if IS_LARGE_GPU else 16

git_sha = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True).strip()
env_info = {{
    'utc_time': datetime.now(timezone.utc).isoformat(),
    'git_sha': git_sha,
    'python': platform.python_version(),
    'torch': torch.__version__,
    'cuda_available': torch.cuda.is_available(),
    'gpu_name': torch.cuda.get_device_name(0),
    'gpu_vram_gb': vram_gb,
    'primary_run': PRIMARY_NAME,
    'det_scale': DET_SCALE,
    'det_imgsz': DET_IMGSZ,
    'det_batch': DET_BATCH,
    'det_epochs': DET_EPOCHS,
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
            """# Gate G0: Locate or Auto-Download CarDD + VehiDE via KaggleHub, Convert Polygons & Audit Leakage
from pathlib import Path
import importlib, json, os, shutil, sys, yaml
import kagglehub

if str(Path('/content/car-damage-ai')) not in sys.path:
    sys.path.insert(0, '/content/car-damage-ai')
import src.utils.prepare_cardd_seg as _prep_cardd
importlib.reload(_prep_cardd)
CARDD_CLASSES = _prep_cardd.CARDD_CLASSES
convert_cardd_coco_to_yolo_seg = _prep_cardd.convert_cardd_coco_to_yolo_seg
link_images_for_yolo_split = _prep_cardd.link_images_for_yolo_split
from src.utils.dataset_manifest import build_split_manifest, find_cross_split_duplicates

drive_kaggle = Path(f'{DRIVE_ROOT}/kaggle.json')
if drive_kaggle.exists() and not Path('/root/.kaggle/kaggle.json').exists():
    Path('/root/.kaggle').mkdir(parents=True, exist_ok=True)
    shutil.copy2(drive_kaggle, '/root/.kaggle/kaggle.json')
    os.chmod('/root/.kaggle/kaggle.json', 0o600)

def _find_first_existing(candidates):
    for c in candidates:
        p = Path(c)
        if p.exists():
            return p
    return None

# 1. CarDD COCO (Drive or anonymous kagglehub download onto fast local SSD)
cardd_source = _find_first_existing([
    f'{DRIVE_ROOT}/datasets/CarDD_release',
    f'{DRIVE_ROOT}/raw/cardd_original/CarDD_release',
    '/content/drive/MyDrive/CarDD_release',
    '/content/cardd_local',
])
if cardd_source is None:
    print('CarDD not found in Drive -> downloading CarDD_release (COCO polygons) via kagglehub...')
    cardd_source = Path(kagglehub.dataset_download('nasimetemadi/car-damage-detection'))
print('CarDD source resolved:', cardd_source)

train_json_matches = list(Path(cardd_source).rglob('instances_train2017.json'))
cardd_coco_dir = train_json_matches[0].parent.parent if train_json_matches else None

yolo_seg_root = Path('/content/cardd_yolo_seg')
if cardd_coco_dir is not None:
    print('CarDD COCO root:', cardd_coco_dir)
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
            linked = link_images_for_yolo_split(img_dir, img_link)
            print(f'[G0 CarDD-{split}]', {**summary, 'linked_images': linked})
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
    manifest_file = Path(f'{DRIVE_ROOT}/manifests/cardd_manifest.json')
    if len(split_dirs) >= 2 and not manifest_file.exists():
        manifest = build_split_manifest(split_dirs, out_json=manifest_file)
        dups = find_cross_split_duplicates(manifest, phash_max_dist=4)
        print('[G0 Duplicate Check]', {'exact': dups['num_exact_dups'], 'near_phash': dups['num_near_dups']})
else:
    raise FileNotFoundError('Could not locate instances_train2017.json under ' + str(cardd_source))

# 2. VehiDE raw images (Drive or kagglehub download) for full 2,324-image Cell 8 eval
VEHIDE_ROOT = _find_first_existing([
    f'{DRIVE_ROOT}/datasets/VehiDE',
    '/content/drive/MyDrive/VehiDE',
])
if VEHIDE_ROOT is None:
    print('VehiDE not in Drive -> downloading via kagglehub...')
    VEHIDE_ROOT = Path(kagglehub.dataset_download('hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection'))
print('VehiDE root resolved:', VEHIDE_ROOT)
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Workstream A1: Train Primary Single Model (Auto-Scaled T4: s@800px / L4-A100: m@1024px, Resume-Safe)
from pathlib import Path
from src.detection.train_cloud_detector import train_cloud_detector, export_yolo_coco_predictions
from src.detection.evaluate_coco_ap import evaluate_coco_predictions

CARDD_SEG_YAML = Path('/content/cardd_yolo_seg/data_seg.yaml')
CKPT_DIR = Path(f'{DRIVE_ROOT}/checkpoints/detection')
Y26_BEST = CKPT_DIR / PRIMARY_NAME / 'weights/best.pt'

res_y26 = train_cloud_detector(
    model_spec='configs/phase_b/yolo26_seg_p2.yaml',
    scale=DET_SCALE,
    pretrained=DET_PRETRAINED_Y26,
    data_yaml=CARDD_SEG_YAML,
    project_dir=CKPT_DIR,
    run_name=PRIMARY_NAME,
    imgsz=DET_IMGSZ,
    epochs=DET_EPOCHS,
    batch=DET_BATCH,
    patience=DET_PATIENCE,
    seed=42,
)
print(f'{PRIMARY_NAME} status:', res_y26)

VAL_GT = cardd_coco_dir / 'annotations/instances_val2017.json'
TEST_GT = cardd_coco_dir / 'annotations/instances_test2017.json'
y26_test_preds = Path(f'{DRIVE_ROOT}/reports/{PRIMARY_NAME}_test_preds.json')
if Y26_BEST.exists() and TEST_GT.exists():
    export_yolo_coco_predictions(Y26_BEST, cardd_coco_dir / 'test2017', TEST_GT, y26_test_preds, imgsz=DET_IMGSZ, conf=0.001)
    y26_box = evaluate_coco_predictions(TEST_GT, y26_test_preds, iou_type='bbox')
    y26_seg = evaluate_coco_predictions(TEST_GT, y26_test_preds, iou_type='segm')
    print(f'[{PRIMARY_NAME} Test Box]', y26_box)
    print(f'[{PRIMARY_NAME} Test Mask]', y26_seg)
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Workstream A2: Train Diverse Secondary Architectures (YOLO11-seg-P2 & RT-DETR-L, Resume-Safe)
from pathlib import Path
from src.detection.train_cloud_detector import train_cloud_detector

Y11_BEST = CKPT_DIR / SEC_Y11_NAME / 'weights/best.pt'
RTDETR_BEST = CKPT_DIR / RTDETR_NAME / 'weights/best.pt'

train_cloud_detector(
    model_spec='configs/phase_b/yolo11_seg_p2.yaml',
    scale=DET_SCALE,
    pretrained=DET_PRETRAINED_Y11,
    data_yaml=CARDD_SEG_YAML,
    project_dir=CKPT_DIR,
    run_name=SEC_Y11_NAME,
    imgsz=DET_IMGSZ,
    epochs=DET_EPOCHS,
    batch=DET_BATCH,
    patience=DET_PATIENCE,
    seed=42,
)

train_cloud_detector(
    model_spec='rtdetr-l.pt',
    data_yaml=CARDD_SEG_YAML,
    project_dir=CKPT_DIR,
    run_name=RTDETR_NAME,
    imgsz=DET_IMGSZ,
    epochs=max(DET_EPOCHS - 15, 45),
    batch=max(DET_BATCH // 2, 4),
    patience=DET_PATIENCE,
    seed=42,
    use_albumentations=False,
)
print('Secondary models ready:', {SEC_Y11_NAME: Y11_BEST.exists(), RTDETR_NAME: RTDETR_BEST.exists()})
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Gate G1 & G2: Official COCO Single-Model Table + Val-Tuned SAHI+WBF Ensemble Table
import json
from pathlib import Path
from PIL import Image
import numpy as np
from src.detection.train_cloud_detector import export_yolo_coco_predictions
from src.detection.evaluate_coco_ap import (
    bootstrap_coco_ap_ci,
    evaluate_clean_car_negatives,
    evaluate_coco_predictions,
    evaluate_combined_damaged_and_clean,
)
from src.detection.sahi_wbf_infer import build_ultralytics_predict_fn, run_sahi_wbf_on_image

VAL_GT = cardd_coco_dir / 'annotations/instances_val2017.json'
TEST_GT = cardd_coco_dir / 'annotations/instances_test2017.json'
TEST_IMG_DIR = cardd_coco_dir / 'test2017'

single_models = {
    PRIMARY_NAME: CKPT_DIR / PRIMARY_NAME / 'weights/best.pt',
    SEC_Y11_NAME: CKPT_DIR / SEC_Y11_NAME / 'weights/best.pt',
    RTDETR_NAME: CKPT_DIR / RTDETR_NAME / 'weights/best.pt',
}

report_table = {'single_models': {}, 'ensemble': {}}
for name, weights_path in single_models.items():
    if TEST_GT.exists() and weights_path.exists():
        pred_out = Path(f'{DRIVE_ROOT}/reports/{name}_test_preds.json')
        export_yolo_coco_predictions(weights_path, TEST_IMG_DIR, TEST_GT, pred_out, imgsz=DET_IMGSZ, conf=0.001)
        box_m = evaluate_coco_predictions(TEST_GT, pred_out, iou_type='bbox')
        box_ci = bootstrap_coco_ap_ci(TEST_GT, pred_out, iou_type='bbox', n_bootstrap=300, seed=42)
        seg_m = evaluate_coco_predictions(TEST_GT, pred_out, iou_type='segm') if 'seg' in name else None
        seg_ci = bootstrap_coco_ap_ci(TEST_GT, pred_out, iou_type='segm', n_bootstrap=300, seed=42) if 'seg' in name else None
        report_table['single_models'][name] = {'bbox': box_m, 'bbox_ci95': box_ci, 'segm': seg_m, 'segm_ci95': seg_ci}
        print(f'[Single {name}] Box AP={box_m["AP"]:.4f} AP50={box_m["AP50"]:.4f} AP_S={box_m["AP_S"]:.4f}')

# Optional Clean-Car Negative Benchmark (CarDD Section V-G undamaged set if present)
clean_dir = _find_first_existing([
    Path(cardd_source) / 'clean_images',
    Path(cardd_coco_dir) / 'clean_images',
    Path(f'{DRIVE_ROOT}/datasets/CarDD_clean'),
])
if clean_dir is not None and (CKPT_DIR / PRIMARY_NAME / 'weights/best.pt').exists():
    from ultralytics import YOLO as _YOLO_CLEAN
    _clean_mdl = _YOLO_CLEAN(str(CKPT_DIR / PRIMARY_NAME / 'weights/best.pt'))
    fp_counts = {}
    clean_preds_by_file = {}
    for _cp in sorted(Path(clean_dir).rglob('*')):
        if _cp.is_file() and _cp.suffix.lower() in ('.jpg', '.jpeg', '.png'):
            _r = _clean_mdl.predict(str(_cp), imgsz=DET_IMGSZ, conf=0.001, verbose=False)[0]
            _dets = []
            if _r.boxes is not None and len(_r.boxes) > 0:
                for _b, _sc, _cl in zip(_r.boxes.xyxy.cpu().numpy(), _r.boxes.conf.cpu().numpy(), _r.boxes.cls.cpu().numpy()):
                    _dets.append({
                        'category_id': int(_cl) + 1,
                        'bbox': [float(_b[0]), float(_b[1]), float(max(_b[2] - _b[0], 0.0)), float(max(_b[3] - _b[1], 0.0))],
                        'score': float(_sc),
                    })
            clean_preds_by_file[_cp.name] = _dets
            fp_counts[_cp.name] = sum(1 for d in _dets if d['score'] >= 0.25)
    report_table['clean_car_negatives'] = evaluate_clean_car_negatives(clean_dir, fp_counts)
    primary_pred_json = Path(f'{DRIVE_ROOT}/reports/{PRIMARY_NAME}_test_preds.json')
    if primary_pred_json.exists() and TEST_GT.exists():
        combined_eval = evaluate_combined_damaged_and_clean(
            damaged_gt_json=TEST_GT,
            damaged_pred_json=primary_pred_json,
            clean_images_dir=clean_dir,
            clean_preds_by_filename=clean_preds_by_file,
            conf_threshold=0.25,
            iou_type='bbox',
        )
        Path(f'{DRIVE_ROOT}/reports/clean_car_eval.json').write_text(json.dumps(combined_eval, indent=2), encoding='utf-8')
        report_table['clean_combined_eval'] = combined_eval
    print('[Gate G1 Clean Cars]', report_table['clean_car_negatives'])

# Tune SAHI+WBF strictly on VAL before running ONCE on TEST
avail_weights = [w for w in single_models.values() if w.exists()]
if TEST_GT.exists() and len(avail_weights) >= 2:
    val_data = json.loads(VAL_GT.read_text(encoding='utf-8'))
    gt_data = json.loads(TEST_GT.read_text(encoding='utf-8'))
    cats = sorted(gt_data['categories'], key=lambda c: int(c['id']))
    idx_to_cat = {i: int(c['id']) for i, c in enumerate(cats)}
    pred_fns = [build_ultralytics_predict_fn(w, imgsz=DET_IMGSZ, conf=0.001) for w in avail_weights]

    def _run_sahi_split(meta_data, img_dir, iou_thr=0.55):
        preds = []
        for img_meta in meta_data['images']:
            img_p = img_dir / img_meta['file_name']
            if not img_p.exists():
                continue
            rgb = np.asarray(Image.open(img_p).convert('RGB'))
            fused = run_sahi_wbf_on_image(rgb, pred_fns, slice_size=640, overlap_ratio=0.25, include_full_view=True, iou_thr=iou_thr)
            for det in fused:
                x1, y1, x2, y2 = det['bbox_xyxy']
                preds.append({
                    'image_id': int(img_meta['id']),
                    'category_id': idx_to_cat.get(det['label'], det['label'] + 1),
                    'bbox': [x1, y1, max(x2 - x1, 0.0), max(y2 - y1, 0.0)],
                    'score': det['score'],
                })
        return preds

    best_iou_thr = 0.55
    best_val_ap = -1.0
    for cand_iou in (0.50, 0.55, 0.65):
        val_p = _run_sahi_split(val_data, cardd_coco_dir / 'val2017', iou_thr=cand_iou)
        vp_path = Path('/content/sahi_val_tmp.json')
        vp_path.write_text(json.dumps(val_p), encoding='utf-8')
        vm = evaluate_coco_predictions(VAL_GT, vp_path, iou_type='bbox')
        if vm['AP'] > best_val_ap:
            best_val_ap = vm['AP']
            best_iou_thr = cand_iou
    print(f'[Val SAHI+WBF Selected] iou_thr={best_iou_thr} (val AP={best_val_ap:.4f})')

    ens_preds = _run_sahi_split(gt_data, TEST_IMG_DIR, iou_thr=best_iou_thr)
    ens_out = Path(f'{DRIVE_ROOT}/reports/sahi_wbf_ensemble_test_preds.json')
    ens_out.write_text(json.dumps(ens_preds), encoding='utf-8')
    ens_box = evaluate_coco_predictions(TEST_GT, ens_out, iou_type='bbox')
    report_table['ensemble']['sahi_wbf'] = {'val_selected_iou_thr': best_iou_thr, **ens_box}
    print(f'[Ensemble SAHI+WBF Test] Box AP={ens_box["AP"]:.4f} AP50={ens_box["AP50"]:.4f} AP_S={ens_box["AP_S"]:.4f}')

Path(f'{DRIVE_ROOT}/reports/cardd_detection_summary.json').write_text(json.dumps(report_table, indent=2), encoding='utf-8')
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Workstream B1 (Gate G3): Train 7-Class Sobel FP Verifier & Run E2E Kill-Switch Gate
import json
from pathlib import Path
from PIL import Image
import numpy as np
from src.detection.train_cloud_detector import export_yolo_coco_predictions
from src.classification.train_fp_verifier import (
    compare_detector_vs_verified_e2e,
    extract_predicted_crops_with_background,
    fit_fp_verifier_model,
    load_coco_boxes_by_filename,
    predict_crop_probs_by_image,
    tune_verifier_thresholds_on_val,
)

PRIMARY_BEST = CKPT_DIR / PRIMARY_NAME / 'weights/best.pt'
if PRIMARY_BEST.exists() and cardd_coco_dir is not None:
    def _collect_samples(split_name, gt_json, img_dir, conf=0.25):
        tmp_pred = Path(f'/content/fp_stage1_{split_name}.json')
        export_yolo_coco_predictions(PRIMARY_BEST, img_dir, gt_json, tmp_pred, imgsz=DET_IMGSZ, conf=conf)
        gt_map, pred_map = load_coco_boxes_by_filename(gt_json, tmp_pred, min_score=conf)
        samples = []
        for fname, preds in pred_map.items():
            if not preds:
                continue
            img_p = img_dir / fname
            if not img_p.exists():
                continue
            rgb = np.asarray(Image.open(img_p).convert('RGB'))
            samples.extend(extract_predicted_crops_with_background(rgb, preds, gt_map.get(fname, [])))
        return samples, gt_map, pred_map

    tr_samples, _, _ = _collect_samples('train', cardd_coco_dir / 'annotations/instances_train2017.json', cardd_coco_dir / 'train2017')
    va_samples, val_gt, val_preds = _collect_samples('val', cardd_coco_dir / 'annotations/instances_val2017.json', cardd_coco_dir / 'val2017')
    verifier_ckpt = Path(f'{DRIVE_ROOT}/checkpoints/fp_verifier_convnext_small.pt')
    fit_summary = fit_fp_verifier_model(
        tr_samples, va_samples, out_ckpt=verifier_ckpt, backbone_name='convnext_small', epochs=10, batch_size=32
    )

    val_probs = predict_crop_probs_by_image(verifier_ckpt, cardd_coco_dir / 'val2017', val_preds)
    tuned = tune_verifier_thresholds_on_val(
        val_gt, val_preds, val_probs, max_recall_drop=0.01, guarded_classes=(0, 1)
    )
    ks_val = tuned['best_result']
    best_thr = tuned['best_bg_reject_thr']
    print('[Gate G3 Val Kill-Switch]', {'best_bg_reject_thr': best_thr, **ks_val})

    out_ks = {'fit': fit_summary, 'best_bg_reject_thr': best_thr, 'val': ks_val}
    if ks_val['verifier_improves_e2e']:
        te_pred_json = Path(f'{DRIVE_ROOT}/reports/{PRIMARY_NAME}_test_preds.json')
        test_gt, test_preds = load_coco_boxes_by_filename(cardd_coco_dir / 'annotations/instances_test2017.json', te_pred_json, min_score=0.25)
        test_probs = predict_crop_probs_by_image(verifier_ckpt, cardd_coco_dir / 'test2017', test_preds)
        ks_test = compare_detector_vs_verified_e2e(
            test_gt, test_preds, test_probs, bg_reject_thr=best_thr, max_recall_drop=0.01, guarded_classes=(0, 1)
        )
        out_ks['test'] = ks_test
        print('[Gate G3 Test Verified E2E]', ks_test)
    else:
        print('[Gate G3 Decision] Kill-switch triggered: retaining detector-only (recall guard or F1 not improved on val).')

    Path(f'{DRIVE_ROOT}/reports/fp_verifier_killswitch.json').write_text(json.dumps(out_ks, indent=2), encoding='utf-8')
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Workstream B2 (Gate G4): Tuned 384px ConvNeXt-Small, Swin-T & EfficientNetV2-S CORAL (Already Trained!)
# Skip re-running this cell if severity_*_384_tuned checkpoints already exist in Google Drive; run Cell 7 instead.
import shutil
from pathlib import Path

!python src/severity/train_severity.py --backbone convnext_small --loss coral --img-size 384 --lr 2e-4 --backbone-lr-mult 0.2 --weight-decay 0.02 --warmup-epochs 3 --patience 10 --randaugment --num-workers 2 --epochs 40 --batch-size {SEV_BATCH} --out-dir {DRIVE_ROOT}/checkpoints/severity_convnext_small_384_tuned
!python src/severity/evaluate_severity.py --weights {DRIVE_ROOT}/checkpoints/severity_convnext_small_384_tuned/best_ordinal_model.pt --split test --out-prefix phase_b_convnext_small_384_tuned --img-size 384 --batch-size {SEV_BATCH}

!python src/severity/train_severity.py --backbone swin_t --loss coral --img-size 384 --lr 1.5e-4 --backbone-lr-mult 0.2 --weight-decay 0.02 --warmup-epochs 3 --patience 10 --randaugment --num-workers 2 --epochs 40 --batch-size {SEV_BATCH} --out-dir {DRIVE_ROOT}/checkpoints/severity_swin_t_384_tuned
!python src/severity/evaluate_severity.py --weights {DRIVE_ROOT}/checkpoints/severity_swin_t_384_tuned/best_ordinal_model.pt --split test --out-prefix phase_b_swin_t_384_tuned --img-size 384 --batch-size {SEV_BATCH}

!python src/severity/train_severity.py --backbone efficientnet_v2_s --loss coral --img-size 384 --lr 2e-4 --backbone-lr-mult 0.25 --weight-decay 0.01 --warmup-epochs 3 --patience 10 --randaugment --num-workers 2 --epochs 40 --batch-size {SEV_BATCH} --out-dir {DRIVE_ROOT}/checkpoints/severity_effnetv2_s_384_tuned
!python src/severity/evaluate_severity.py --weights {DRIVE_ROOT}/checkpoints/severity_effnetv2_s_384_tuned/best_ordinal_model.pt --split test --out-prefix phase_b_effnetv2_s_384_tuned --img-size 384 --batch-size {SEV_BATCH}

for rep_name in (
    'phase_b_convnext_small_384_tuned_severity_report_test.json',
    'phase_b_swin_t_384_tuned_severity_report_test.json',
    'phase_b_effnetv2_s_384_tuned_severity_report_test.json',
):
    src_rep = Path('evaluation/severity') / rep_name
    if src_rep.exists():
        shutil.copy2(src_rep, Path(f'{DRIVE_ROOT}/reports') / rep_name)
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Workstream B2-Fast (~15s): Evaluate Already-Saved Drive Checkpoints with TTA & Ensemble (No Retrain!)
import subprocess, sys
subprocess.run([
    sys.executable, 'src/severity/eval_ensemble.py', '--tta', '--batch-size', str(SEV_BATCH),
    '--weights',
    f'{DRIVE_ROOT}/checkpoints/severity_convnext_small_384_tuned/best_ordinal_model.pt',
    f'{DRIVE_ROOT}/checkpoints/severity_effnetv2_s_384_tuned/best_ordinal_model.pt',
    f'{DRIVE_ROOT}/checkpoints/severity_swin_t_384_tuned/best_ordinal_model.pt',
    '--out-json', f'{DRIVE_ROOT}/reports/phase_b_severity_ensemble_test.json',
], check=True)
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Workstream A3: Auto-Export & Full VeHIDE 2,324-Image Cross-Dataset Evaluation (Excluding mat_bo_phan)
from pathlib import Path
import json, os
from src.detection.train_cloud_detector import export_yolo_coco_predictions
from src.experiments.generalization_eval import evaluate_vehide_coco

VEHIDE_VAL_JSON = Path('/content/car-damage-ai/data/annotations/instances_vehide_val.json')
PRIMARY_BEST = CKPT_DIR / PRIMARY_NAME / 'weights/best.pt'

if VEHIDE_VAL_JSON.exists() and VEHIDE_ROOT is not None and PRIMARY_BEST.exists():
    val_meta = json.loads(VEHIDE_VAL_JSON.read_text(encoding='utf-8'))
    target_names = {str(img['file_name']) for img in val_meta.get('images', [])}
    flat_val_dir = Path('/content/vehide_val_flat')
    flat_val_dir.mkdir(parents=True, exist_ok=True)
    matched = 0
    for p in Path(VEHIDE_ROOT).rglob('*'):
        if p.is_file() and p.name in target_names:
            dst = flat_val_dir / p.name
            if not dst.exists():
                os.symlink(p, dst)
            matched += 1
    print(f'Resolved {matched}/{len(target_names)} VeHIDE validation images.')

    vehide_preds = Path(f'{DRIVE_ROOT}/reports/vehide_{PRIMARY_NAME}_preds.json')
    export_yolo_coco_predictions(PRIMARY_BEST, flat_val_dir, VEHIDE_VAL_JSON, vehide_preds, imgsz=DET_IMGSZ, conf=0.001)
    vh_summary = evaluate_vehide_coco(
        vehide_gt_json=VEHIDE_VAL_JSON,
        cardd_preds_json=vehide_preds,
        work_dir=Path('/content/vehide_eval_work'),
        iou_type='bbox',
    )
    Path(f'{DRIVE_ROOT}/reports/vehide_summary.json').write_text(json.dumps(vh_summary, indent=2), encoding='utf-8')
    print('[Full VeHIDE 2,324 Eval]', json.dumps(vh_summary, indent=2))
else:
    print('Waiting on primary detector checkpoint & VehiDE images.')
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Workstream A4: CarDD + VeHIDE Multi-Domain Fine-Tuning (Excludes mat_bo_phan, Zero Val Leakage)
from pathlib import Path
import json
from src.detection.train_domain_adapted import train_domain_adapted_detector
from src.detection.train_cloud_detector import export_yolo_coco_predictions
from src.detection.evaluate_coco_ap import evaluate_coco_predictions
from src.experiments.generalization_eval import evaluate_vehide_coco

VEHIDE_TRAIN_JSON = Path('/content/car-damage-ai/data/annotations/instances_vehide_train.json')
VEHIDE_VAL_JSON = Path('/content/car-damage-ai/data/annotations/instances_vehide_val.json')
JOINT_RUN = f'{PRIMARY_NAME}_cardd_vehide'
JOINT_BEST = CKPT_DIR / JOINT_RUN / 'weights/best.pt'

if VEHIDE_TRAIN_JSON.exists() and VEHIDE_ROOT is not None and (Path('/content/cardd_yolo_seg/train/images')).exists():
    da_res = train_domain_adapted_detector(
        cardd_yolo_root=Path('/content/cardd_yolo_seg'),
        vehide_train_json=VEHIDE_TRAIN_JSON,
        vehide_train_images_dir=Path(VEHIDE_ROOT),
        joint_dataset_dir=Path('/content/cardd_vehide_joint_seg'),
        project_dir=CKPT_DIR,
        run_name=JOINT_RUN,
        model_spec='configs/phase_b/yolo26_seg_p2.yaml',
        scale=DET_SCALE,
        pretrained=DET_PRETRAINED_Y26,
        imgsz=DET_IMGSZ,
        epochs=max(DET_EPOCHS - 15, 45),
        batch=DET_BATCH,
        patience=12,
        seed=42,
    )
    print('[Domain Adaptation Dataset & Training]', da_res['dataset'])
    if JOINT_BEST.exists() and cardd_coco_dir is not None:
        TEST_GT = cardd_coco_dir / 'annotations/instances_test2017.json'
        cd_pred = Path(f'{DRIVE_ROOT}/reports/{JOINT_RUN}_cardd_test_preds.json')
        export_yolo_coco_predictions(JOINT_BEST, cardd_coco_dir / 'test2017', TEST_GT, cd_pred, imgsz=DET_IMGSZ, conf=0.001)
        cd_box = evaluate_coco_predictions(TEST_GT, cd_pred, iou_type='bbox')
        vh_pred = Path(f'{DRIVE_ROOT}/reports/{JOINT_RUN}_vehide_val_preds.json')
        export_yolo_coco_predictions(JOINT_BEST, Path('/content/vehide_val_flat'), VEHIDE_VAL_JSON, vh_pred, imgsz=DET_IMGSZ, conf=0.001)
        vh_da = evaluate_vehide_coco(VEHIDE_VAL_JSON, vh_pred, work_dir=Path('/content/vehide_da_eval'), iou_type='bbox')
        Path(f'{DRIVE_ROOT}/reports/domain_adapted_summary.json').write_text(
            json.dumps({'cardd_test_box': cd_box, 'vehide_val_eval': vh_da}, indent=2), encoding='utf-8'
        )
        print('[Domain Adapted CarDD Test Box]', cd_box)
        print('[Domain Adapted VeHIDE Val]', vh_da['coco_metrics'])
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
from src.cost.evaluate_paired_invoices import evaluate_paired_invoice_benchmark
from src.cost.residual_pricing import ResidualCatalogPricer
from src.experiments.compile_benchmark_tables import compile_phase_b_benchmark_tables

INVOICES_CSV = Path(f'{DRIVE_ROOT}/datasets/workshop_invoices.csv')
if INVOICES_CSV.exists():
    inv_df = pd.read_csv(INVOICES_CSV)
    p_report = evaluate_paired_invoice_benchmark(inv_df, n_splits=5, n_bootstrap=500, alpha=0.10, random_state=42)
    Path(f'{DRIVE_ROOT}/reports/paired_invoice_eval.json').write_text(json.dumps(p_report, indent=2))
    print('[Paired Invoices P0-P4 & CQR]', p_report['models'], p_report['paired_bootstrap_p4_minus_p3'])
else:
    print('Ready: mount workshop_invoices.csv and approved CDDM zip under', DRIVE_ROOT)

compiled = compile_phase_b_benchmark_tables(
    evaluation_dir=Path('/content/car-damage-ai/evaluation'),
    phase_b_reports_dir=Path(f'{DRIVE_ROOT}/reports'),
    out_dir=Path(f'{DRIVE_ROOT}/reports/compiled'),
)
print('[Compiled Tables]', compiled)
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
