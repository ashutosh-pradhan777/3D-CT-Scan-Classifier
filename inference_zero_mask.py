# inference_zero_mask.py
import os
import argparse
from glob import glob
import csv
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F

# import your wrapper (adjust path if needed)
from swin_unetr_v2_classifier_hf_direct_extract import SwinUNETRv2Classifier

# -------------------------
# Preprocessing helpers (same as training)
# -------------------------
def load_nifti(path):
    return nib.load(path).get_fdata().astype(np.float32)

def clip_normalize(ct):
    ct = np.clip(ct, -135, 215)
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

def preprocess_ct_zero_mask(ct_path, target_shape):
    ct = load_nifti(ct_path)
    ct = clip_normalize(ct)
    ct = center_crop_pad(ct, target_shape)
    mask = np.zeros(target_shape, dtype=np.float32)
    inp = np.stack([ct, mask], axis=0).astype(np.float32)  # (2, D, H, W)
    return inp

# -------------------------
# Utility: load checkpoint state to model
# -------------------------
def load_model_from_checkpoint(ckpt_path, in_channels, num_classes, swin_kwargs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SwinUNETRv2Classifier(in_channels=in_channels, num_classes=num_classes, swin_kwargs=swin_kwargs, pretrained_ckpt=None, pretrained_hf_repo=None)
    # load checkpoint
    ck = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ck, dict) and "model_state" in ck:
        state = ck["model_state"]
    elif isinstance(ck, dict) and "state_dict" in ck:
        state = ck["state_dict"]
    else:
        state = ck  # maybe raw state_dict
    # try direct load (non-strict)
    try:
        model.load_state_dict(state, strict=False)
    except Exception:
        # fallback: try to load into swin + classifier separately
        try:
            # some checkpoints saved model.state_dict() as-is -> load_state_dict should've worked
            # we try again with model.swin and model.classifier keys
            model_state = model.state_dict()
            for k in list(state.keys()):
                if k in model_state:
                    model_state[k] = state[k]
            model.load_state_dict(model_state, strict=False)
        except Exception as e:
            print("Warning: strict load failed; attempting partial load. Error:", e)
            model.load_state_dict(state, strict=False)
    model = model.to(device)
    model.eval()
    return model, device

# -------------------------
# Main
# -------------------------
def run_inference(input_dir, ckpt_path, output_csv, target_shape=(64,128,128), feature_size=48, use_v2=False):
    # find CT files (common extensions)
    files = sorted(glob(os.path.join(input_dir, "*_ct.nii*")) + glob(os.path.join(input_dir, "*.nii*")) )
    # heuristics: prefer *_ct.nii.gz; if many niftis present, user can pass explicit list
    if not files:
        raise FileNotFoundError(f"No nifti files found in {input_dir}")
    # build model
    swin_kwargs = dict(feature_size=feature_size, use_v2=use_v2)
    model, device = load_model_from_checkpoint(ckpt_path, in_channels=2, num_classes=2, swin_kwargs=swin_kwargs)

    # prepare csv
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    with open(output_csv, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["file", "prob_pos", "pred_label"])

        for f in files:
            try:
                inp = preprocess_ct_zero_mask(f, target_shape)  # (2, D, H, W)
                x = torch.from_numpy(inp).unsqueeze(0).float().to(device)  # (1,2,D,H,W)
                with torch.no_grad():
                    logits = model(x)  # (1, num_classes)
                    probs = F.softmax(logits, dim=1).cpu().numpy()[0]
                    prob_pos = float(probs[1])  # positive class probability
                    pred = int(probs.argmax())
                writer.writerow([os.path.basename(f), prob_pos, pred])
                print(f"{os.path.basename(f)} -> prob_pos={prob_pos:.4f} pred={pred}")
            except Exception as e:
                print(f"Failed for {f}: {e}")
                writer.writerow([os.path.basename(f), "error", "error"])

    print("Done. Results written to:", output_csv)


# -------------------------
# CLI
# -------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference (zero mask) for SwinUNETR classifier")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory with CT nifti files (or *_ct.nii.gz).")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to saved checkpoint (best_fold_*.pth or last_fold_*.pth).")
    parser.add_argument("--output_csv", type=str, required=True, help="CSV file to write results to.")
    parser.add_argument("--dz", type=int, default=64, help="Target D (depth)")
    parser.add_argument("--hy", type=int, default=128, help="Target H")
    parser.add_argument("--wx", type=int, default=128, help="Target W")
    parser.add_argument("--feature_size", type=int, default=48, help="feature_size used for model init")
    parser.add_argument("--use_v2", action="store_true", help="Use SwinUNETR-V2 option if checkpoint/config expects it")
    args = parser.parse_args()

    target_shape = (args.dz, args.hy, args.wx)
    run_inference(args.input_dir, args.ckpt, args.output_csv, target_shape=target_shape, feature_size=args.feature_size, use_v2=args.use_v2)


"""
python inference_zero_mask.py \
  --input_dir ./data \
  --ckpt ./checkpoints/best_fold_1.pth \
  --output_csv ./results/inference_results.csv \
  --dz 64 --hy 128 --wx 128 \
  --feature_size 12

"""