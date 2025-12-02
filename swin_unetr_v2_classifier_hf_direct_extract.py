# swin_unetr_v2_classifier_hf_direct_extract.py
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

# HuggingFace utilities
try:
    from huggingface_hub import snapshot_download
    _HAS_HF = True
except Exception:
    snapshot_download = None
    _HAS_HF = False

# -------------------------------
# Try to import MONAI's SwinUNETR implementation
# -------------------------------
try:
    from monai.networks.nets.swin_unetr import SwinUNETR
    _MONAI_HAS_SWIN = True
except Exception:
    try:
        # fallback import path (keeps compatibility)
        from monai.networks.nets.swin_unetr import SwinUNETR as SwinUNETR_impl
        SwinUNETR = SwinUNETR_impl
        _MONAI_HAS_SWIN = True
    except Exception:
        SwinUNETR = None
        _MONAI_HAS_SWIN = False


class SwinUNETRv2Classifier(nn.Module):
    """
    Wrapper around MONAI's SwinUNETR that uses the encoder's final high-level
    features for classification.

    This version *directly* calls the internal swinViT extractor (if exposed)
    to obtain encoder features and thus avoids running the heavy decoder.

    Args:
        in_channels: input channels (1 for CT only, 2 for CT+mask)
        num_classes: number of output classes for classification
        swin_kwargs: dict forwarded to SwinUNETR constructor (feature_size, depths, num_heads, use_v2, ...)
        pretrained_ckpt: optional local checkpoint path (str)
        pretrained_hf_repo: optional HF repo id (str) e.g. 'username/repo' - if set, downloads snapshot and picks the first .pth/.pt/.bin file.
    """

    def __init__(
        self,
        in_channels=2,
        num_classes=2,
        swin_kwargs=None,
        pretrained_ckpt=None,
        pretrained_hf_repo=None,
    ):
        super().__init__()
        if swin_kwargs is None:
            swin_kwargs = {}

        if not _MONAI_HAS_SWIN:
            raise ImportError("MONAI's SwinUNETR not found. Install monai and ensure it's importable.")

        if SwinUNETR is None or not callable(SwinUNETR):
            raise ImportError("MONAI's SwinUNETR class is not available; ensure monai is installed and importable.")

        # Build the SwinUNETR model. out_channels is not used for classification.
        self.swin = SwinUNETR(in_channels=in_channels, out_channels=1, **swin_kwargs)

        # If HF repo specified, download checkpoint
        if pretrained_hf_repo is not None:
            if not _HAS_HF:
                raise ImportError("huggingface_hub is required to download checkpoints from HF. Install it with `pip install huggingface_hub`.")
            ckpt_path = self._download_first_ckpt_from_hf(pretrained_hf_repo)
            pretrained_ckpt = ckpt_path

        # optional: load a pretrained checkpoint if provided (path to .pth/.pt/.bin)
        if pretrained_ckpt is not None:
            self._load_pretrained(pretrained_ckpt)

        # classification head: global pooling + MLP (built lazily)
        self.classifier = None
        self.num_classes = num_classes
        self.in_channels = in_channels

    def _download_first_ckpt_from_hf(self, repo_id):
        """
        Download repo snapshot and return path to first .pth/.pt/.bin file found.
        """
        if snapshot_download is None or not callable(snapshot_download):
            raise ImportError("huggingface_hub.snapshot_download is not available; install huggingface_hub and ensure it's importable.")
        try:
            local_dir = snapshot_download(repo_id=repo_id)
        except Exception as e:
            raise RuntimeError(f"Failed to download HF repo '{repo_id}': {e}")

        # scan for checkpoint files (.pth, .pt, .bin)
        candidates = []
        for root, _, files in os.walk(local_dir):
            for f in files:
                if f.endswith((".pth", ".pt", ".bin")):
                    candidates.append(os.path.join(root, f))
        if not candidates:
            # helpful listing
            sample_files = []
            for root, _, files in os.walk(local_dir):
                sample_files.extend([os.path.join(root, f) for f in files][:20])
            raise FileNotFoundError(
                f"No .pth/.pt/.bin checkpoint found in HF repo snapshot: {repo_id}. "
                f"Sample files in snapshot: {sample_files[:10]}"
            )
        # pick the first candidate (you may want to pick explicitly)
        return candidates[0]

    def _load_pretrained(self, ckpt_path):
        """
        Load checkpoint robustly: try common wrapper keys and fallbacks.
        """
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        try:
            ck = torch.load(ckpt_path, map_location="cpu")
        except Exception as e:
            raise RuntimeError(f"Failed to load checkpoint '{ckpt_path}': {e}")

        # Common wrapper keys: 'state_dict', 'model', 'model_state_dict'
        candidate = None
        if isinstance(ck, dict):
            if "state_dict" in ck:
                candidate = ck["state_dict"]
            elif "model" in ck and isinstance(ck["model"], dict):
                candidate = ck["model"]
            elif "model_state_dict" in ck:
                candidate = ck["model_state_dict"]
            else:
                sample_keys = list(ck.keys())[:10]
                if all(isinstance(ck[k], torch.Tensor) for k in sample_keys):
                    candidate = ck
                else:
                    candidate = ck
        else:
            candidate = ck

        # Try direct state_dict load (non-strict) first
        try:
            self.swin.load_state_dict(candidate, strict=False)
            print(f"Loaded pretrained weights from {ckpt_path} (strict=False).")
            return
        except Exception as e:
            try:
                top_keys = list(candidate.keys())[:20]
            except Exception:
                top_keys = None
            print("Direct load_state_dict failed:", e)
            print("Checkpoint sample keys:", top_keys)

        # As a last resort, try copying keys with MONAI utilities if available
        try:
            from monai.networks.utils import copy_model_state
            from monai.networks.nets.swin_unetr import filter_swinunetr
            dst_dict, loaded, not_loaded = copy_model_state(self.swin, candidate, filter_func=filter_swinunetr)
            print(f"copy_model_state loaded {len(loaded)} keys, {len(not_loaded)} keys not loaded.")
            return
        except Exception as e:
            print("copy_model_state fallback failed or not available:", e)

        # If we reach here, give an explicit error
        raise RuntimeError(
            "Failed to load pretrained weights into MONAI SwinUNETR. "
            "See the printed debugging info above (sample keys and error message)."
        )

    def _build_head_if_needed(self, feature_tensor):
        # feature_tensor: (B, C, d, h, w)
        if not isinstance(feature_tensor, torch.Tensor):
            raise ValueError("feature_tensor must be a torch.Tensor")
        B, C, D, H, W = feature_tensor.shape
        pool_dim = C

        # If classifier exists but expects a different input size, rebuild it.
        rebuild = False
        if self.classifier is not None:
            # inspect the classifier's first linear layer in_features if possible
            try:
                # find the first nn.Linear in self.classifier
                first_linear = None
                for m in self.classifier.modules():
                    if isinstance(m, nn.Linear):
                        first_linear = m
                        break
                if first_linear is not None:
                    expected_in = first_linear.in_features
                    if expected_in != pool_dim:
                        rebuild = True
                else:
                    # no linear found; safer to rebuild
                    rebuild = True
            except Exception:
                rebuild = True

        if self.classifier is None or rebuild:
            # (re)create classifier to match current pool_dim
            self.classifier = nn.Sequential(
                nn.AdaptiveAvgPool3d((1, 1, 1)),
                nn.Flatten(),
                nn.Dropout(0.4),
                nn.Linear(pool_dim, max(128, pool_dim // 2)),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(max(128, pool_dim // 2), self.num_classes),
            )
            # if model parameters were already on CUDA, move classifier as well
            try:
                if next(self.swin.parameters()).is_cuda:
                    self.classifier = self.classifier.cuda()
            except StopIteration:
                pass


    def _extract_encoder_features(self, x):
       
        # Preferred: call internal swinViT extractor if available
        swinvit = getattr(self.swin, "swinViT", None)
        if callable(swinvit):
            try:
                # many MONAI versions expect `normalize` flag
                normalize_flag = getattr(self.swin, "normalize", True)
                hidden = swinvit(x, normalize_flag)
                # hidden is typically a list: [x0_out, x1_out, x2_out, x3_out, x4_out]
                if isinstance(hidden, (list, tuple)) and len(hidden) > 0:
                    feat = hidden[-1]
                    if isinstance(feat, torch.Tensor):
                        return feat
                if isinstance(hidden, torch.Tensor):
                    return hidden
            except Exception:
                # if swinViT call fails, fall back to the full forward pass below
                pass

        # Fallback: run full model and try to pick deepest output
        out = self.swin(x)
        # out might be segmentation logits (tensor) or a list of features
        if isinstance(out, (list, tuple)) and len(out) > 0:
            return out[-1]
        if isinstance(out, torch.Tensor):
            # If this is likely segmentation logits (channels == 1 or equals out_channels),
            # try once more to get encoder features via swinViT (maybe available but failed earlier).
            # Heuristic: if channel dim is small (<=4) and we expected a large embed_dim, try swinViT again.
            if out.dim() == 5:
                ch = out.shape[1]
                # try to detect seg-logits: small channel count vs typical embed dims
                if ch <= 4 and callable(swinvit):
                    try:
                        normalize_flag = getattr(self.swin, "normalize", True)
                        hidden = swinvit(x, normalize_flag)
                        if isinstance(hidden, (list, tuple)) and len(hidden) > 0:
                            return hidden[-1]
                    except Exception:
                        pass
            # last resort: return the tensor (may be seg logits)
            return out
        raise RuntimeError("Could not extract encoder features from SwinUNETR forward pass")


    def forward(self, x):
        """
        x: tensor (B, C=in_channels, D, H, W)
        returns: logits (B, num_classes)
        """
        feat = self._extract_encoder_features(x)
        self._build_head_if_needed(feat)
        if self.classifier is None:
            raise RuntimeError("Classifier head was not built successfully.")
        logits = self.classifier(feat)
        return logits


# -------------------------------
# Example usage (skeleton)
# -------------------------------
if __name__ == "__main__":
    model_kwargs = dict(feature_size=48, use_v2=False)  # adjust to match HF config.json
    try:
        # use pretrained_hf_repo or pretrained_ckpt
        model = SwinUNETRv2Classifier(
            in_channels=2,
            num_classes=2,
            swin_kwargs=model_kwargs,
            pretrained_hf_repo="darragh/swinunetr-btcv-tiny",
        )
        x = torch.randn(1, 2, 64, 128, 128)
        logits = model(x)
        print("logits.shape =", logits.shape)
    except Exception as e:
        print("Error:", e)
