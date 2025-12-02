#!/usr/bin/env python3
"""
train_swinunetr_classifier.py

Train SwinUNETR-V2 encoder -> classifier on small dataset (patient-level CV).
Assumptions:
 - Data directory contains files: <patient_id>_ct.nii.gz and <patient_id>_mask.nii.gz (or similar)
 - labels.csv exists with columns: patient_id,label  (0 or 1)
 - MONAI, huggingface_hub, einops are installed and working (for model wrapper)
 - This script uses the SwinUNETRv2Classifier wrapper (HF-ready) we prepared earlier.
"""

import os
import random
import time
import argparse
import nrrd
from glob import glob
from collections import defaultdict

import numpy as np
from nibabel.loadsave import load
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score

# change this import path if your wrapper file has different name or location
from swin_unetr_v2_classifier_hf_direct_extract import SwinUNETRv2Classifier

# Prefer SimpleITK for robust medical image I/O/resampling; fallback if not present
try:
    import SimpleITK as sitk
except Exception:
    sitk = None

# -----------------------------
# Config / hyperparams
# -----------------------------
TARGET_SHAPE = (64, 128, 128)   # D,H,W
IN_CHANNELS = 2                 # using CT + mask during training
NUM_CLASSES = 2
FEATURE_SIZE = 12               # match HF config.json if available
USE_V2 = False                  # set True if checkpoint is v2
BATCH_SIZE = 1                  # 3D models are memory heavy; batch=1 common
NUM_EPOCHS = 200
LR = 1e-2
WEIGHT_DECAY = 1e-2
PATIENCE = 250                    # early stopping patience on val AUC (fold-level)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

# For safer debugging, default DataLoader workers = 0 (change if you need speed)
DEFAULT_NUM_WORKERS = 2

# -----------------------------
# Utilities: preprocessing
# -----------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# robust CT loader that returns (D,H,W)
def load_nifti(path):
    """
    Return CT numpy array in (D, H, W) order (Z, Y, X).
    Prefer SimpleITK for consistent metadata; fallback to nibabel then transpose.
    """
    if sitk is not None:
        try:
            img = sitk.ReadImage(path)
            arr = sitk.GetArrayFromImage(img).astype(np.float32)  # (Z,Y,X)
            return arr
        except Exception:
            # fallback to nibabel below
            pass

    # nibabel fallback (gives (X,Y,Z))
    arr = load(path).get_fdata().astype(np.float32)
    if arr.ndim == 3:
        # convert (X,Y,Z) -> (Z,Y,X)
        arr = np.transpose(arr, (2, 1, 0)).copy()
    return arr

def clip_normalize(ct):
    # HU windowing typical for chest/abdomen - adjust if needed
    ct = np.clip(ct, -135, 215)
    # use robust normalization: zero mean unit std
    ct = (ct - ct.mean()) / (ct.std() + 1e-8)
    return ct

def center_crop_pad(vol, target):
    z, y, x = vol.shape
    tz, ty, tx = target
    out = np.zeros(target, dtype=vol.dtype)
    sz = max(0, (z - tz)//2); sy = max(0, (y - ty)//2); sx = max(0, (x - tx)//2)
    cz = min(z, tz); cy = min(y, ty); cx = min(x, tx)
    src = vol[sz:sz+cz, sy:sy+cy, sx:sx+cx]
    dz = max(0, (tz - z)//2); dy = max(0, (ty - y)//2); dx = max(0, (tx - x)//2)
    out[dz:dz+cz, dy:dy+cy, dx:dx+cx] = src
    return out

def load_mask_nrrd(path):
    """
    Load mask and return numpy array in (D, H, W) order if possible.
    If SimpleITK present we return SITK array (Z,Y,X). If only pynrrd present we return array as given.
    """
    if sitk is not None:
        try:
            img = sitk.ReadImage(path)
            arr = sitk.GetArrayFromImage(img).astype(np.float32)  # (Z,Y,X)
            return arr
        except Exception:
            pass

    # fallback to pynrrd
    if nrrd is not None:
        arr, hdr = nrrd.read(path)
        return arr.astype(np.float32)
    else:
        raise RuntimeError("Cannot read mask: install SimpleITK or pynrrd.")

def preprocess_ct_and_mask(ct_path, mask_path, target_shape=TARGET_SHAPE, use_mask=True):
    """
    Loads CT and mask, resamples/aligned mask to CT grid if possible,
    ensures both arrays are (D,H,W), applies normalization and center_crop_pad,
    and returns stacked input (C, D, H, W)
    """
    # 1) load CT (D,H,W)
    ct = load_nifti(ct_path)   # already (D,H,W)

    # 2) normalize CT
    ct = clip_normalize(ct)

    # 3) load mask in a robust way
    if use_mask:
        if sitk is not None:
            # Use SITK to resample mask onto CT grid (preserve labels).
            try:
                # Read images
                ct_img = sitk.ReadImage(ct_path)
                mask_img = sitk.ReadImage(mask_path)
                # Resample mask to CT grid using nearest neighbour
                mask_rs = sitk.Resample(
                    mask_img,
                    ct_img,
                    sitk.Transform(),
                    sitk.sitkNearestNeighbor,
                    0,
                    mask_img.GetPixelID(),
                )
                mask = sitk.GetArrayFromImage(mask_rs).astype(np.float32)  # (Z,Y,X)
            except Exception as e:
                # fallback: try simple load and hope shapes match
                print("Warning: SimpleITK resample failed, falling back to raw nrrd read:", e)
                mask = load_mask_nrrd(mask_path)
                # ensure ordering (if loaded via nrrd and shape equals ct after transpose)
                if mask.shape != ct.shape and mask.ndim == 3 and mask.shape[::-1] == ct.shape:
                    mask = np.transpose(mask, (2,1,0)).copy()
        else:
            # no SITK: attempt pynrrd read and try to align by transposing if needed
            mask = load_mask_nrrd(mask_path)
            if mask.shape != ct.shape:
                # common case: mask from nrrd might be (X,Y,Z) — try transpose -> (Z,Y,X)
                if mask.ndim == 3 and mask.shape[::-1] == ct.shape:
                    mask = np.transpose(mask, (2,1,0)).copy()
                else:
                    # If still mismatch, raise so you notice early
                    raise ValueError(f"Mask shape {mask.shape} does not match CT shape {ct.shape}. Install SimpleITK for robust resampling.")
        # binarize
        mask = (mask > 0).astype(np.float32)
    else:
        mask = np.zeros_like(ct, dtype=np.float32)

    # 4) sanity checks BEFORE any resizing/cropping
    if ct.shape != mask.shape:
        raise ValueError(f"After load/resample CT and mask shapes differ: CT={ct.shape} mask={mask.shape}")

    if mask.sum() == 0 and use_mask:
        # not fatal, but warn loudly
        print(f"Warning: mask has zero positive voxels after resampling for {os.path.basename(ct_path)}")

    # 5) center crop / pad to target shape (function expects vol shaped (D,H,W))
    ct = center_crop_pad(ct, target_shape)
    mask = center_crop_pad(mask, target_shape)

    inp = np.stack([ct, mask], axis=0).astype(np.float32)  # (C, D, H, W)
    return inp

# -----------------------------
# Dataset
# -----------------------------
class CTMaskDataset(Dataset):
    def __init__(self, samples, labels_map, transform=None, use_mask=True):
        """
        samples: list of dicts {'patient_id', 'ct', 'mask'}
        labels_map: dict patient_id -> int label
        use_mask: if False uses zero mask (still keeps two channels)
        """
        self.samples = samples
        self.labels_map = labels_map
        self.transform = transform
        self.use_mask = use_mask

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        x = preprocess_ct_and_mask(s['ct'], s['mask'], target_shape=TARGET_SHAPE, use_mask=self.use_mask)
        y = int(self.labels_map[s['patient_id']])
        # convert to torch: shape -> (C, D, H, W)
        x = torch.from_numpy(x)
        y = torch.tensor(y, dtype=torch.long)
        # occasional debug print to verify shapes during training (remove after confirming)
        if random.random() < 0.01:
            print(f"DEBUG sample {s['patient_id']}: x.shape={x.shape} y={y.item()}")
        return x, y

# -----------------------------
# Training & evaluation helpers
# -----------------------------
def train_one_epoch(model, loader, opt, loss_fn, device):
    model.train()
    running_loss = 0.0
    n = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        running_loss += loss.item() * xb.size(0)
        n += xb.size(0)
    return running_loss / max(n,1)

def evaluate(model, loader, loss_fn, device):
    model.eval()
    preds = []
    trues = []
    loss_sum = 0.0
    n = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss_sum += loss.item() * xb.size(0)
            n += xb.size(0)
            probs = torch.softmax(logits, dim=1)[:,1].cpu().numpy()
            preds.extend(probs.tolist())
            trues.extend(yb.cpu().numpy().tolist())
    # compute AUC if both classes present
    try:
        auc = roc_auc_score(trues, preds) if len(set(trues)) > 1 else float('nan')
    except Exception:
        auc = float('nan')
    return loss_sum / max(n,1), auc, preds, trues

# -----------------------------
# Main training pipeline: leave-one-out CV (N patients)
# -----------------------------
def run_training(data_dir, labels_csv, out_dir, use_mask=True, zero_mask_inference=False, num_workers=DEFAULT_NUM_WORKERS):
    os.makedirs(out_dir, exist_ok=True)

    # read labels.csv
    labels_map = {}
    with open(labels_csv, 'r') as f:
        header = f.readline().strip().split(',')
        pid_idx = header.index('patient_id')
        label_idx = header.index('label')
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < max(pid_idx, label_idx)+1:
                continue
            pid = parts[pid_idx]
            lab = int(parts[label_idx])
            labels_map[pid] = lab

    # find CT and mask files
    samples = []
    for pid in labels_map.keys():
        ct_glob = (
            glob(os.path.join(data_dir, f"{pid}*ct*.nii")) +
            glob(os.path.join(data_dir, f"{pid}*ct*.nii.gz")) +
            glob(os.path.join(data_dir, f"{pid}*.nii")) +
            glob(os.path.join(data_dir, f"{pid}*.nii.gz"))
        )

        mask_glob = (
            glob(os.path.join(data_dir, f"{pid}*mask*.nrrd")) +
            glob(os.path.join(data_dir, f"{pid}*.seg.nrrd")) +
            glob(os.path.join(data_dir, f"{pid}*mask*.nii")) +
            glob(os.path.join(data_dir, f"{pid}*mask*.nii.gz"))
        )

        ct_file = ct_glob[0] if ct_glob else None
        mask_file = mask_glob[0] if mask_glob else None
        if ct_file is None:
            raise FileNotFoundError(f"CT file not found for {pid} in {data_dir}")
        if mask_file is None:
            # allow missing masks (use zeros)
            mask_file = ct_file  # dummy; will be ignored if use_mask False
        samples.append({'patient_id': pid, 'ct': ct_file, 'mask': mask_file})

    # leave-one-out CV
    pids = [s['patient_id'] for s in samples]
    for fold_idx, test_pid in enumerate(pids):
        print(f"\n=== Fold {fold_idx+1}/{len(pids)}: test patient = {test_pid} ===")
        train_samples = [s for s in samples if s['patient_id'] != test_pid]
        val_samples = [s for s in samples if s['patient_id'] == test_pid]

        train_ds = CTMaskDataset(train_samples, labels_map, use_mask=use_mask)
        val_ds = CTMaskDataset(val_samples, labels_map, use_mask=use_mask)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                  num_workers=num_workers, pin_memory=False)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                                num_workers=num_workers, pin_memory=False)

        # build model: use HF checkpoint for encoder
        # build model
        swin_kwargs = dict(feature_size=FEATURE_SIZE, use_v2=USE_V2)
        model = SwinUNETRv2Classifier(in_channels=IN_CHANNELS, num_classes=NUM_CLASSES,
                                    swin_kwargs=swin_kwargs,
                                    pretrained_hf_repo="darragh/swinunetr-btcv-tiny")

        # move model to device first (so layers created on right device if needed)
        model = model.to(DEVICE)

        # --- ensure classifier head exists by doing a dummy forward (lazy init) ---
        print("Running dummy forward to initialize classifier head (if lazy)...")
        model.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, IN_CHANNELS, TARGET_SHAPE[0], TARGET_SHAPE[1], TARGET_SHAPE[2], device=DEVICE)
            _ = model(dummy)
        print("Dummy forward done.")

        # ----------------- NOW freeze encoder (only) -----------------
        print("Attempting to freeze Swin UNETR encoder weights...")

        frozen = False
        candidates = ["swin", "encoder", "swinViT", "swin_vit", "feature_extractor"]
        for name in candidates:
            if hasattr(model, name):
                attr = getattr(model, name)
                if isinstance(attr, torch.nn.Module):
                    for p in attr.parameters():
                        p.requires_grad = False
                    try:
                        attr.eval()
                    except Exception:
                        pass
                    print(f"Froze parameters in model.{name} (module).")
                    frozen = True
                    break

        if not frozen:
            for n, m in model.named_children():
                if "swin" in n.lower() or "encoder" in n.lower():
                    for p in m.parameters():
                        p.requires_grad = False
                    try:
                        m.eval()
                    except Exception:
                        pass
                    print(f"Froze parameters in child module model.{n}.")
                    frozen = True
                    break

        # confirm trainable params exist (the classifier/head)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen_count = total - trainable
        print(f"After freezing: Trainable params: {trainable:,}  Frozen params: {frozen_count:,}  Total: {total:,}")

        if trainable == 0:
            raise RuntimeError("No trainable parameters found after freezing. Did the dummy forward create the classifier?")

        # Build optimizer only for parameters that require grad (i.e. classifier head)
        opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                lr=LR, weight_decay=WEIGHT_DECAY)

        loss_fn = nn.CrossEntropyLoss()

        best_auc = -np.inf
        patience_ctr = 0

        for epoch in range(1, NUM_EPOCHS+1):
            t0 = time.time()
            tr_loss = train_one_epoch(model, train_loader, opt, loss_fn, DEVICE)
            val_loss, val_auc, _, _ = evaluate(model, val_loader, loss_fn, DEVICE)
            dt = time.time() - t0

            print(f"Fold {fold_idx+1} Epoch {epoch:02d}  train_loss={tr_loss:.4f}  val_loss={val_loss:.4f}  val_auc={val_auc:.4f}  time={dt:.1f}s")

            # save last checkpoint
            last_ckpt = os.path.join(out_dir, f"last_fold_{fold_idx+1}.pth")
            torch.save({'epoch': epoch, 'model_state': model.state_dict(), 'opt_state': opt.state_dict()}, last_ckpt)

            # track best by val AUC
            if not np.isnan(val_auc) and val_auc > best_auc:
                best_auc = val_auc
                patience_ctr = 0
                best_ckpt = os.path.join(out_dir, f"best_fold_{fold_idx+1}.pth")
                torch.save({'epoch': epoch, 'model_state': model.state_dict(), 'opt_state': opt.state_dict(), 'val_auc': val_auc}, best_ckpt)
                print(f"  -> new best AUC: {val_auc:.4f} saved {best_ckpt}")
            else:
                patience_ctr += 1

            if patience_ctr >= PATIENCE:
                print(f"Early stopping fold {fold_idx+1} at epoch {epoch} (patience {PATIENCE})")
                break

        # after fold: run inference on held-out patient and print/save probs
        print("Running inference on held-out patient (fold {})...".format(fold_idx+1))
        model.eval()
        with torch.no_grad():
            results = []
            for xb, yb in val_loader:
                # xb: tensor of shape (B, C, D, H, W)
                true_labels = yb.cpu().numpy().tolist()

                if IN_CHANNELS == 2 and zero_mask_inference:
                    # use zero mask channel
                    xb_in = xb.clone()
                    xb_in[:, 1] = 0.0
                else:
                    xb_in = xb

                xb_in = xb_in.to(DEVICE)
                logits = model(xb_in)
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()  # positive class prob

                # print descriptive message depending on mode
                if IN_CHANNELS == 2 and zero_mask_inference:
                    print("Zero-mask probs:", probs.tolist())
                else:
                    print("Real-mask probs:", probs.tolist())

                # collect per-sample results (patient_id from val_samples)
                for i, prob in enumerate(probs.tolist()):
                    pid = val_samples[i]['patient_id'] if i < len(val_samples) else f"fold{fold_idx+1}_sample{i}"
                    true_label = int(true_labels[i])
                    results.append({'fold': fold_idx+1, 'patient_id': pid, 'true_label': true_label, 'prob_pos': float(prob)})

            # append fold results to a CSV for aggregation later
            csv_path = os.path.join(out_dir, "cv_predictions.csv")
            write_header = not os.path.exists(csv_path)
            import csv
            with open(csv_path, "a", newline="") as cf:
                writer = csv.DictWriter(cf, fieldnames=['fold','patient_id','true_label','prob_pos'])
                if write_header:
                    writer.writeheader()
                for row in results:
                    writer.writerow(row)
            print(f"Saved fold {fold_idx+1} predictions to {csv_path}")

    print("Training done. Checkpoints saved to:", out_dir)


# -----------------------------
# CLI
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True, help='Directory with CT/mask NIfTI files')
    parser.add_argument('--labels_csv', type=str, required=True, help='CSV with patient_id,label')
    parser.add_argument('--out_dir', type=str, default='checkpoints', help='Where to save checkpoints')
    parser.add_argument('--use_mask', action='store_true', help='Train with real mask channel if set (default True if provided)')
    parser.add_argument('--zero_mask_inference', action='store_true', help='After training, run zero-mask inference on held-out patients')
    parser.add_argument('--num_workers', type=int, default=DEFAULT_NUM_WORKERS, help='num_workers for DataLoader (default 0 for safe debug)')
    args = parser.parse_args()

    set_seed(SEED)
    run_training(args.data_dir, args.labels_csv, args.out_dir, use_mask=True, zero_mask_inference=args.zero_mask_inference, num_workers=args.num_workers)



"""

CUDA_VISIBLE_DEVICES="" python train_swinunetr_classifier.py \
  --data_dir ./data --labels_csv ./data/labels.csv --out_dir ./checkpoints --num_workers 8

"""