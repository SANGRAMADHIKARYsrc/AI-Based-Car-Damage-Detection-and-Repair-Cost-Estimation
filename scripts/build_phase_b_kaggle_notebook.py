"""Generate and validate notebooks/phase_b_kaggle_t4x2.ipynb for unattended Kaggle T4 x2 DDP execution."""

from __future__ import annotations

from pathlib import Path
from typing import List

import nbformat as nbf

REPO_URL = "https://github.com/SANGRAMADHIKARYsrc/AI-Based-Car-Damage-Detection-and-Repair-Cost-Estimation.git"


def build_kaggle_notebook(out_path: Path) -> Path:
    nb = nbf.v4.new_notebook()
    cells: List[nbf.NotebookNode] = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# Phase B Unattended Cloud GPU Pipeline (Kaggle Dual-GPU `T4 x2` DDP)

**Before Clicking `Save & Run All (Commit)`:**
1. **Settings -> Accelerator -> `GPU T4 x2`** (`2x 14.56 GB` VRAM -> runs `YOLO26s-seg-P2v2 @ 1024px` + `YOLO11s-seg-P2v2 @ 1024px` + `RT-DETR-L @ 800px` with `batch=8` (`4`/GPU), zero OOM, ~6–8h total).
2. **Settings -> Internet -> `On`**.
3. **Add Input Datasets:** Attach `nasimetemadi/car-damage-detection` and `hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection` (or Cell 2 downloads via `kagglehub`).
4. Repo & scratch data live under `/tmp/` so `/kaggle/working/VehicleDamagePhaseB/` stays clean without hitting Kaggle's 500-file output cap.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            f"""# Session 0: Verify GPUs, Clone/Hard-Sync origin/main to /tmp, Purge Stale Modules & Configure DDP
import importlib, json, os, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

if shutil.which('nvidia-smi') is None:
    raise RuntimeError('Enable GPU T4 x2 (or GPU P100/T4) in Kaggle Notebook Settings -> Accelerator!')

subprocess.run(['nvidia-smi'], check=True)
OUT_ROOT = Path('/kaggle/working/VehicleDamagePhaseB')
for sub in ('manifests', 'checkpoints/detection', 'reports'):
    (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)

os.environ.setdefault('NCCL_P2P_DISABLE', '1')
os.environ.setdefault('NCCL_IB_DISABLE', '1')

REPO_URL = '{REPO_URL}'
REPO_DIR = Path('/tmp/car-damage-ai')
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
IS_LARGE_PER_GPU = vram_per_gpu >= 20.0

DET_DEVICE = ','.join(str(i) for i in range(gpu_count)) if gpu_count > 1 else '0'
# On 2x T4 (14.56 GB per GPU): s@1024px batch=8 (4/GPU) fits cleanly (~4.5 GB/GPU) and finishes inside 12h commit
DET_SCALE = 'm' if IS_LARGE_PER_GPU else 's'
DET_IMGSZ = 1024
DET_BATCH = 16 if IS_LARGE_PER_GPU else (8 if gpu_count >= 2 else 4)
DET_EPOCHS = 100 if IS_LARGE_PER_GPU else 65
DET_PATIENCE = 15
RTDETR_IMGSZ = 1024 if IS_LARGE_PER_GPU else 800
PRIMARY_NAME = f'yolo26{{DET_SCALE}}_seg_p2v2_{{DET_IMGSZ}}'
SEC_Y11_NAME = f'yolo11{{DET_SCALE}}_seg_p2v2_{{DET_IMGSZ}}'
RTDETR_NAME = f'rtdetr_l_{{RTDETR_IMGSZ}}'

git_sha = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True).strip()
env_info = {{
    'utc_time': datetime.now(timezone.utc).isoformat(),
    'platform': 'kaggle',
    'git_sha': git_sha,
    'gpu_count': gpu_count,
    'gpu_name': torch.cuda.get_device_name(0),
    'vram_per_gpu_gb': vram_per_gpu,
    'total_vram_gb': total_vram,
    'device': DET_DEVICE,
    'det_scale': DET_SCALE,
    'det_imgsz': DET_IMGSZ,
    'det_batch': DET_BATCH,
    'det_epochs': DET_EPOCHS,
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
            """# Gate G0: Mount Native /kaggle/input Datasets or Stream Public HTTP Archive to /tmp
import importlib, json, os, sys, yaml
from pathlib import Path

if str(Path('/tmp/car-damage-ai')) not in sys.path:
    sys.path.insert(0, '/tmp/car-damage-ai')
import src.utils.prepare_cardd_seg as _prep_cardd
importlib.reload(_prep_cardd)
CARDD_CLASSES = _prep_cardd.CARDD_CLASSES
convert_cardd_coco_to_yolo_seg = _prep_cardd.convert_cardd_coco_to_yolo_seg
download_kaggle_dataset_zip = _prep_cardd.download_kaggle_dataset_zip
link_images_for_yolo_split = _prep_cardd.link_images_for_yolo_split

input_root = Path('/kaggle/input')
if input_root.exists():
    print('[Kaggle Input Dirs]', [p.name for p in sorted(input_root.iterdir())])

def _locate_cardd():
    if input_root.exists():
        matches = sorted(input_root.rglob('instances_train2017.json'))
        if matches:
            return matches[0].parent.parent
    dl = download_kaggle_dataset_zip('nasimetemadi/car-damage-detection', Path('/tmp/cardd_raw'))
    matches = sorted(dl.rglob('instances_train2017.json'))
    if not matches:
        raise FileNotFoundError(f'instances_train2017.json not found in {dl}')
    return matches[0].parent.parent

cardd_coco_dir = _locate_cardd()
print('CarDD COCO root:', cardd_coco_dir)

yolo_seg_root = Path('/tmp/cardd_yolo_seg')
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
    if input_root.exists():
        for cand in sorted(input_root.glob('*vehide*')):
            if cand.exists() and any(cand.rglob('*.jpg')):
                return cand
    return download_kaggle_dataset_zip(
        'hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection',
        Path('/tmp/vehide_raw'),
    )

VEHIDE_ROOT = _locate_vehide()
print('VehiDE root:', VEHIDE_ROOT)
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Workstreams A1-A2 (DDP): Train Primary YOLO26s-seg-P2v2 + YOLO11s-seg-P2v2 + RT-DETR-L
import json, traceback
from pathlib import Path
from src.detection.train_cloud_detector import train_cloud_detector

CARDD_SEG_YAML = Path('/tmp/cardd_yolo_seg/data_seg.yaml')
CKPT_DIR = OUT_ROOT / 'checkpoints/detection'
REPORTS_DIR = OUT_ROOT / 'reports'
run_status = {}

jobs = [
    (PRIMARY_NAME, dict(model_spec='configs/phase_b/yolo26_seg_p2.yaml', scale=DET_SCALE, pretrained=f'yolo26{DET_SCALE}-seg.pt', imgsz=DET_IMGSZ, epochs=DET_EPOCHS, batch=DET_BATCH, patience=DET_PATIENCE, use_albumentations=True)),
    (SEC_Y11_NAME, dict(model_spec='configs/phase_b/yolo11_seg_p2.yaml', scale=DET_SCALE, pretrained=f'yolo11{DET_SCALE}-seg.pt', imgsz=DET_IMGSZ, epochs=DET_EPOCHS, batch=DET_BATCH, patience=DET_PATIENCE, use_albumentations=True)),
    (RTDETR_NAME, dict(model_spec='rtdetr-l.pt', scale=None, pretrained=None, imgsz=RTDETR_IMGSZ, epochs=max(DET_EPOCHS - 15, 45), batch=DET_BATCH, patience=DET_PATIENCE, use_albumentations=False)),
]

for run_name, kwargs in jobs:
    try:
        res = train_cloud_detector(
            data_yaml=CARDD_SEG_YAML,
            project_dir=CKPT_DIR,
            run_name=run_name,
            seed=42,
            device=DET_DEVICE,
            **kwargs,
        )
        run_status[run_name] = res
    except Exception as exc:
        tb = traceback.format_exc()
        print(f'[ERROR in {run_name}]', tb)
        run_status[run_name] = {'status': 'failed', 'error': str(exc), 'traceback': tb}
        if run_name == PRIMARY_NAME:
            REPORTS_DIR.joinpath('run_status.json').write_text(json.dumps(run_status, indent=2), encoding='utf-8')
            raise

REPORTS_DIR.joinpath('run_status.json').write_text(json.dumps(run_status, indent=2), encoding='utf-8')
print('[Training Status]', json.dumps({k: v.get('status') for k, v in run_status.items()}, indent=2))
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Gate G1-G2 & Workstream A3: Official COCOeval + Bootstrap CI + VeHIDE 2,324 + Table Compiler
import json, os
from pathlib import Path
from src.detection.train_cloud_detector import export_yolo_coco_predictions
from src.detection.evaluate_coco_ap import bootstrap_coco_ap_ci, evaluate_coco_predictions
from src.experiments.generalization_eval import evaluate_vehide_coco
from src.experiments.compile_benchmark_tables import compile_phase_b_benchmark_tables

TEST_GT = cardd_coco_dir / 'annotations/instances_test2017.json'
TEST_IMG_DIR = cardd_coco_dir / 'test2017'
REPORTS_DIR = OUT_ROOT / 'reports'

models_map = {
    PRIMARY_NAME: (CKPT_DIR / PRIMARY_NAME / 'weights/best.pt', DET_IMGSZ),
    SEC_Y11_NAME: (CKPT_DIR / SEC_Y11_NAME / 'weights/best.pt', DET_IMGSZ),
    RTDETR_NAME: (CKPT_DIR / RTDETR_NAME / 'weights/best.pt', RTDETR_IMGSZ),
}
summary = {'single_models': {}, 'ensemble': {}}
for name, (w_path, m_imgsz) in models_map.items():
    if w_path.exists() and TEST_GT.exists():
        p_out = REPORTS_DIR / f'{name}_test_preds.json'
        export_yolo_coco_predictions(w_path, TEST_IMG_DIR, TEST_GT, p_out, imgsz=m_imgsz, conf=0.001, device='0')
        box_m = evaluate_coco_predictions(TEST_GT, p_out, iou_type='bbox')
        box_ci = bootstrap_coco_ap_ci(TEST_GT, p_out, iou_type='bbox', n_bootstrap=300, seed=42)
        seg_m = evaluate_coco_predictions(TEST_GT, p_out, iou_type='segm') if 'seg' in name else None
        summary['single_models'][name] = {'bbox': box_m, 'bbox_ci95': box_ci, 'segm': seg_m}
        print(f'[{name}] Box AP={box_m["AP"]:.4f} AP50={box_m["AP50"]:.4f}')

REPORTS_DIR.joinpath('cardd_detection_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

PRIMARY_BEST = models_map[PRIMARY_NAME][0]
VEHIDE_VAL_JSON = Path('/tmp/car-damage-ai/data/annotations/instances_vehide_val.json')
if PRIMARY_BEST.exists() and VEHIDE_VAL_JSON.exists():
    val_meta = json.loads(VEHIDE_VAL_JSON.read_text(encoding='utf-8'))
    target_names = {str(img['file_name']) for img in val_meta.get('images', [])}
    flat_dir = Path('/tmp/vehide_val_flat')
    flat_dir.mkdir(parents=True, exist_ok=True)
    for p in Path(VEHIDE_ROOT).rglob('*'):
        if p.is_file() and p.name in target_names and not (flat_dir / p.name).exists():
            os.symlink(p, flat_dir / p.name)
    vh_preds = REPORTS_DIR / f'vehide_{PRIMARY_NAME}_preds.json'
    export_yolo_coco_predictions(PRIMARY_BEST, flat_dir, VEHIDE_VAL_JSON, vh_preds, imgsz=DET_IMGSZ, conf=0.001, device='0')
    vh_res = evaluate_vehide_coco(VEHIDE_VAL_JSON, vh_preds, work_dir=Path('/tmp/vehide_eval_work'), iou_type='bbox')
    REPORTS_DIR.joinpath('vehide_summary.json').write_text(json.dumps(vh_res, indent=2), encoding='utf-8')
    print('[Full VeHIDE 2,324]', vh_res['coco_metrics'])

compiled = compile_phase_b_benchmark_tables(
    evaluation_dir=Path('/tmp/car-damage-ai/evaluation'),
    phase_b_reports_dir=REPORTS_DIR,
    out_dir=REPORTS_DIR / 'compiled',
)
print('[Compiled Tables]', compiled)
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Step 2 (Clean-Car & Copy-Paste D3) + Step 5 (Recall-Guarded Sobel Verifier + CarDD-VeHIDE Domain Adapt)
import json
from pathlib import Path
from PIL import Image
import numpy as np
from src.detection.train_cloud_detector import train_cloud_detector, export_yolo_coco_predictions
from src.detection.evaluate_coco_ap import evaluate_coco_predictions, evaluate_combined_damaged_and_clean
from src.detection.train_domain_adapted import train_domain_adapted_detector
from src.experiments.generalization_eval import evaluate_vehide_coco
from src.classification.train_fp_verifier import (
    compare_detector_vs_verified_e2e,
    extract_predicted_crops_with_background,
    fit_fp_verifier_model,
    load_coco_boxes_by_filename,
    predict_crop_probs_by_image,
    tune_verifier_thresholds_on_val,
)

# 1. Clean-Car Benchmark (when clean/undamaged car directory is attached under /kaggle/input or /tmp)
CLEAN_CAR_CANDIDATES = [
    p for p in (
        list(Path('/kaggle/input').rglob('clean_images'))
        + [cardd_coco_dir / 'clean_images', Path('/tmp/cardd_clean_images')]
    )
    if p.exists()
]
PRIMARY_BEST = CKPT_DIR / PRIMARY_NAME / 'weights/best.pt'
if CLEAN_CAR_CANDIDATES and PRIMARY_BEST.exists() and TEST_GT.exists():
    from ultralytics import YOLO as _YOLO_CLEAN
    clean_dir = CLEAN_CAR_CANDIDATES[0]
    _mdl = _YOLO_CLEAN(str(PRIMARY_BEST))
    clean_preds_map = {}
    for cp in sorted(clean_dir.rglob('*')):
        if cp.is_file() and cp.suffix.lower() in ('.jpg', '.jpeg', '.png'):
            r = _mdl.predict(str(cp), imgsz=DET_IMGSZ, conf=0.001, device='0', verbose=False)[0]
            dets = []
            if r.boxes is not None and len(r.boxes) > 0:
                for b, sc, cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                    dets.append({'category_id': int(cl) + 1, 'bbox': [float(b[0]), float(b[1]), float(max(b[2] - b[0], 0.0)), float(max(b[3] - b[1], 0.0))], 'score': float(sc)})
            clean_preds_map[cp.name] = dets
    clean_eval = evaluate_combined_damaged_and_clean(
        damaged_gt_json=TEST_GT,
        damaged_pred_json=REPORTS_DIR / f'{PRIMARY_NAME}_test_preds.json',
        clean_images_dir=clean_dir,
        clean_preds_by_filename=clean_preds_map,
        conf_threshold=0.25,
    )
    REPORTS_DIR.joinpath('clean_car_eval.json').write_text(json.dumps(clean_eval, indent=2), encoding='utf-8')
    print('[Clean-Car Audit]', clean_eval['clean_only'])

# 2. Step 5A: Train 7-Class SobelFPVerifier + Val Threshold Sweep (<=1 pp scratch/dent recall drop)
if PRIMARY_BEST.exists() and (cardd_coco_dir / 'annotations/instances_val2017.json').exists():
    def _collect(split_name, gt_j, img_d):
        tmp_p = Path(f'/tmp/fp_{split_name}.json')
        export_yolo_coco_predictions(PRIMARY_BEST, img_d, gt_j, tmp_p, imgsz=DET_IMGSZ, conf=0.25, device='0')
        gt_m, pred_m = load_coco_boxes_by_filename(gt_j, tmp_p, min_score=0.25)
        samples = []
        for fn, prs in pred_m.items():
            ip = img_d / fn
            if prs and ip.exists():
                samples.extend(extract_predicted_crops_with_background(np.asarray(Image.open(ip).convert('RGB')), prs, gt_m.get(fn, [])))
        return samples, gt_m, pred_m

    tr_s, _, _ = _collect('train', cardd_coco_dir / 'annotations/instances_train2017.json', cardd_coco_dir / 'train2017')
    va_s, va_gt, va_pr = _collect('val', cardd_coco_dir / 'annotations/instances_val2017.json', cardd_coco_dir / 'val2017')
    v_ckpt = OUT_ROOT / 'checkpoints' / 'fp_verifier_convnext_small.pt'
    fit_s = fit_fp_verifier_model(tr_s, va_s, out_ckpt=v_ckpt, backbone_name='convnext_small', epochs=10, batch_size=32)
    va_probs = predict_crop_probs_by_image(v_ckpt, cardd_coco_dir / 'val2017', va_pr, device='cuda:0')
    tuned = tune_verifier_thresholds_on_val(va_gt, va_pr, va_probs, max_recall_drop=0.01, guarded_classes=(0, 1))
    out_ks = {'fit': fit_s, 'best_bg_reject_thr': tuned['best_bg_reject_thr'], 'val': tuned['best_result']}
    if tuned['best_result']['verifier_improves_e2e']:
        te_gt, te_pr = load_coco_boxes_by_filename(TEST_GT, REPORTS_DIR / f'{PRIMARY_NAME}_test_preds.json', min_score=0.25)
        te_probs = predict_crop_probs_by_image(v_ckpt, TEST_IMG_DIR, te_pr, device='cuda:0')
        out_ks['test'] = compare_detector_vs_verified_e2e(te_gt, te_pr, te_probs, bg_reject_thr=tuned['best_bg_reject_thr'], max_recall_drop=0.01, guarded_classes=(0, 1))
    REPORTS_DIR.joinpath('fp_verifier_killswitch.json').write_text(json.dumps(out_ks, indent=2), encoding='utf-8')
    print('[Step 5 Verifier]', out_ks)

# 3. Step 5B: CarDD + VeHIDE Supervised Domain Adaptation
VEHIDE_TR_JSON = Path('/tmp/car-damage-ai/data/annotations/instances_vehide_train.json')
if VEHIDE_TR_JSON.exists() and VEHIDE_VAL_JSON.exists() and VEHIDE_ROOT is not None:
    joint_name = f'{PRIMARY_NAME}_cardd_vehide'
    da_res = train_domain_adapted_detector(
        cardd_yolo_root=Path('/tmp/cardd_yolo_seg'),
        vehide_train_json=VEHIDE_TR_JSON,
        vehide_train_images_dir=Path(VEHIDE_ROOT),
        joint_dataset_dir=Path('/tmp/cardd_vehide_joint_seg'),
        project_dir=CKPT_DIR,
        run_name=joint_name,
        model_spec='configs/phase_b/yolo26_seg_p2.yaml',
        scale=DET_SCALE,
        pretrained=f'yolo26{DET_SCALE}-seg.pt',
        imgsz=DET_IMGSZ,
        epochs=max(DET_EPOCHS - 15, 45),
        batch=DET_BATCH,
        patience=12,
        seed=42,
        device=DET_DEVICE,
    )
    joint_best = CKPT_DIR / joint_name / 'weights/best.pt'
    if joint_best.exists():
        cd_p = REPORTS_DIR / f'{joint_name}_cardd_test_preds.json'
        export_yolo_coco_predictions(joint_best, TEST_IMG_DIR, TEST_GT, cd_p, imgsz=DET_IMGSZ, conf=0.001, device='0')
        cd_m = evaluate_coco_predictions(TEST_GT, cd_p, iou_type='bbox')
        vh_p = REPORTS_DIR / f'{joint_name}_vehide_val_preds.json'
        export_yolo_coco_predictions(joint_best, Path('/tmp/vehide_val_flat'), VEHIDE_VAL_JSON, vh_p, imgsz=DET_IMGSZ, conf=0.001, device='0')
        vh_m = evaluate_vehide_coco(VEHIDE_VAL_JSON, vh_p, work_dir=Path('/tmp/vehide_da_eval'), iou_type='bbox')
        REPORTS_DIR.joinpath('domain_adapted_summary.json').write_text(json.dumps({'cardd_test_box': cd_m, 'vehide_val': vh_m}, indent=2), encoding='utf-8')
        print('[Domain Adaptation]', cd_m, vh_m['coco_metrics'])

compiled = compile_phase_b_benchmark_tables(
    evaluation_dir=Path('/tmp/car-damage-ai/evaluation'),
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
