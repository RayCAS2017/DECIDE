#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
finetune_aligned.py -- VB-CGCD-aligned base-session fine-tuning + feature extraction.

One script for all four benchmarks (the previous four per-dataset copies were ~95%
identical; the differences are now a table, DATASETS, at the top of this file).

Pipeline, mirroring VB-CGCD's sl_finetuned_model.py:
  backbone  AutoModel.from_pretrained("facebook/dino-vitb16", use_safetensors=True)
  adapter   BOFT(block=4, butterfly=2, dropout=0.1, bias="boft_only",
                 target_modules=["output.dense", "mlp.fc1", "mlp.fc2"])
  feature   backbone(x).pooler_output      (--no_pooler switches to the raw CLS token)
  head      Linear(hidden, head_classes)   built wide, trained on the base classes only
  train     AdamW lr=1e-3, batch 128, 10 epochs, cross-entropy
  transform Resize(256, bicubic) -> CenterCrop(224) -> ToTensor -> ImageNet norm
            VB-CGCD's extraction transform additionally applies ColorJitter; the
            fine-tuning transform does not. --jitter_extract restores it.

Reported metric: closed-set top-1 on the TEST split restricted to the base classes.
This is the only well-defined supervised metric here, because the head is trained on
the base classes alone. It is directly comparable to VB-CGCD's per-epoch test_acc.

Extraction: the fine-tuned features of the WHOLE dataset (all classes, train + test)
are saved as a blob for continual_cgcd.py.

Examples:
  python finetune_aligned.py --dataset cifar100
  python finetune_aligned.py --dataset cub200 --source parquet --parquet_dir ./data/cub200
  python finetune_aligned.py --dataset imagenet100 --source imagefolder \
      --train_dir /data/IN100/train --test_dir /data/IN100/val
"""
import argparse
import io
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from peft import BOFTConfig, get_peft_model
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm
from transformers import AutoModel

# Optional local copies of the backbone (a directory pairing config + safetensors).
LOCAL_MODELS = {"facebook/dino-vitb16": os.path.expanduser("~/models/dino-vitb16")}
HF_NAME = {"dino_vitb16": "facebook/dino-vitb16", "dinov2_vitb14": "facebook/dinov2-base"}

# Per-dataset specification. `label_from_text` reproduces VB-CGCD's CUB label map:
# the class-NAME strings are sorted alphabetically and numbered 0..199, which is NOT
# the raw 1..200 id order. Getting this wrong would select a different "base 100".
DATASETS = {
    "cifar100": dict(
        repo="uoft-cs/cifar100", splits=("train", "test"),
        img_key="img", label_key="fine_label", label_from_text=False,
        base=50, head_classes=100),
    "imagenet100": dict(
        repo="clane9/imagenet-100", splits=("train", "validation"),
        img_key="image", label_key="label", label_from_text=False,
        base=50, head_classes=100),
    "tinyimagenet": dict(
        repo="zh-plus/tiny-imagenet", splits=("train", "valid"),
        img_key="image", label_key="label", label_from_text=False,
        base=100, head_classes=200),
    "cub200": dict(
        repo="cassiekang/cub200_dataset", splits=("train", "test"),
        img_key="image", label_key="text", label_from_text=True,
        base=100, head_classes=200),
}


# --------------------------------------------------------------------- transform
def build_transform(jitter=False, image_size=224, crop_pct=0.875):
    ops = [T.Lambda(lambda im: im.convert("RGB") if im.mode != "RGB" else im),
           T.Resize(int(image_size / crop_pct), interpolation=3),   # 3 = bicubic
           T.CenterCrop(image_size)]
    if jitter:
        ops.append(T.ColorJitter())
    ops += [T.ToTensor(),
            T.Normalize(mean=torch.tensor((0.485, 0.456, 0.406)),
                        std=torch.tensor((0.229, 0.224, 0.225)))]
    return T.Compose(ops)


# --------------------------------------------------------------------- model
class Wrapper(nn.Module):
    def __init__(self, backbone, head, use_pooler=True):
        super().__init__()
        self.backbone, self.head, self.use_pooler = backbone, head, use_pooler

    def forward(self, x):
        out = self.backbone(x)
        feat = out.pooler_output if self.use_pooler else out.last_hidden_state[:, 0]
        return self.head(feat), feat


def load_model(num_classes, model_name, use_pooler=True):
    hf = HF_NAME.get(model_name, model_name)
    local = LOCAL_MODELS.get(hf)
    src = local if (local and os.path.isdir(local)) else hf
    model = AutoModel.from_pretrained(src, use_safetensors=True)
    backbone = get_peft_model(model, BOFTConfig(
        boft_block_size=4, boft_n_butterfly_factor=2,
        target_modules=["output.dense", "mlp.fc1", "mlp.fc2"],
        boft_dropout=0.1, bias="boft_only"))
    dim = backbone.config.hidden_size
    m = Wrapper(backbone, nn.Linear(dim, num_classes), use_pooler=use_pooler)
    m.train()
    backbone.print_trainable_parameters()
    return m, dim


# --------------------------------------------------------------------- datasets
def _decode(im):
    """HuggingFace image columns arrive as PIL, {bytes, path} dicts, or raw bytes."""
    if isinstance(im, dict):
        return Image.open(io.BytesIO(im["bytes"])) if im.get("bytes") else Image.open(im["path"])
    if isinstance(im, (bytes, bytearray)):
        return Image.open(io.BytesIO(im))
    return im


class HFWrap(Dataset):
    """HuggingFace image dataset -> (tensor, int label). Labels may be precomputed."""

    def __init__(self, hf_ds, transform, img_key, labels):
        self.ds, self.t, self.ik = hf_ds, transform, img_key
        self.targets = np.asarray(labels).astype(int)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.t(_decode(self.ds[i][self.ik])), int(self.targets[i])


class CUBDataset(Dataset):
    """Official CUB_200_2011 directory layout, with VB-CGCD's alphabetical label map."""

    def __init__(self, root, split, transform, name2idx=None):
        images, labels, splits, class_names = {}, {}, {}, {}
        with open(os.path.join(root, "images.txt")) as f:
            for line in f:
                i, rel = line.split()
                images[i] = rel
        with open(os.path.join(root, "image_class_labels.txt")) as f:
            for line in f:
                i, lab = line.split()
                labels[i] = int(lab)
        with open(os.path.join(root, "train_test_split.txt")) as f:
            for line in f:
                i, tr = line.split()
                splits[i] = int(tr)
        with open(os.path.join(root, "classes.txt")) as f:
            for line in f:
                i, name = line.split(maxsplit=1)
                class_names[int(i)] = name.strip()

        ids = sorted(images, key=lambda x: int(x))
        if name2idx is None:
            names_all = [class_names[labels[i]] for i in ids]
            name2idx = {t: k for k, t in enumerate(np.unique(np.array(names_all)))}
        self.name2idx = name2idx

        keep = 1 if split == "train" else 0
        rows = [(os.path.join(root, "images", images[i]), class_names[labels[i]])
                for i in ids if splits[i] == keep]
        self.rows = [(p, name2idx[n]) for p, n in rows]
        self.transform = transform
        self.targets = np.array([lab for _, lab in self.rows])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        p, y = self.rows[i]
        return self.transform(Image.open(p).convert("RGB")), int(y)


def _hf_labels(raw, spec, name2idx=None):
    """Integer labels for a HuggingFace split, honouring the alphabetical text map."""
    col = np.array(raw[spec["label_key"]])
    if not spec["label_from_text"]:
        return col.astype(int), None
    if name2idx is None:
        name2idx = {t: i for i, t in enumerate(np.unique(col))}
    return np.array([name2idx[t] for t in col]).astype(int), name2idx


def make_loaders(args, spec, tf_train, tf_eval):
    """Return (train_all, test_all, base_train, base_test) as datasets."""
    base = args.base

    if args.source == "cub_root":
        full_train = CUBDataset(args.cub_root, "train", tf_train)
        train_all = CUBDataset(args.cub_root, "train", tf_eval, full_train.name2idx)
        test_all = CUBDataset(args.cub_root, "test", tf_eval, full_train.name2idx)

    elif args.source == "imagefolder":
        from torchvision.datasets import ImageFolder
        full_train = ImageFolder(args.train_dir, tf_train)
        train_all = ImageFolder(args.train_dir, tf_eval)
        test_all = ImageFolder(args.test_dir, tf_eval)
        for ds in (full_train, train_all, test_all):
            ds.targets = np.asarray(ds.targets).astype(int)

    else:  # "hf" (online) or "parquet" (locally downloaded shards)
        from datasets import load_dataset
        if args.source == "parquet":
            import glob
            tr_files = sorted(glob.glob(os.path.join(args.parquet_dir, "train-*.parquet")))
            te_files = sorted(glob.glob(os.path.join(args.parquet_dir, "test-*.parquet")))
            if not tr_files or not te_files:
                raise SystemExit(f"no train-*/test-*.parquet under {args.parquet_dir}")
            ds = load_dataset("parquet", data_files={"train": tr_files, "test": te_files})
            tr_raw, te_raw = ds["train"], ds["test"]
        else:
            tr_raw = load_dataset(spec["repo"], split=spec["splits"][0])
            te_raw = load_dataset(spec["repo"], split=spec["splits"][1])

        img_key = spec["img_key"]
        if img_key not in tr_raw.column_names:
            img_key = "image" if "image" in tr_raw.column_names else tr_raw.column_names[0]
        ytr, name2idx = _hf_labels(tr_raw, spec)
        yte, _ = _hf_labels(te_raw, spec, name2idx)

        full_train = HFWrap(tr_raw, tf_train, img_key, ytr)
        train_all = HFWrap(tr_raw, tf_eval, img_key, ytr)
        test_all = HFWrap(te_raw, tf_eval, img_key, yte)

    idx_tr = np.where(np.asarray(full_train.targets) < base)[0].tolist()
    idx_te = np.where(np.asarray(test_all.targets) < base)[0].tolist()
    return train_all, test_all, Subset(full_train, idx_tr), Subset(test_all, idx_te)


# --------------------------------------------------------------------- train / extract
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    tot_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out, _ = model(x)
        tot_loss += F.cross_entropy(out, y).item() * y.size(0)
        correct += (out.argmax(-1) == y).sum().item()
        n += y.size(0)
    model.train()
    return tot_loss / max(n, 1), 100.0 * correct / max(n, 1)


@torch.no_grad()
def extract(model, loader, device, tag=""):
    model.eval()
    feats, labels = [], []
    for i, (x, y) in enumerate(loader):
        _, f = model(x.to(device))
        feats.append(f.float().cpu().numpy())
        labels.append(np.asarray(y))
        if (i + 1) % 20 == 0:
            print(f"    [{tag}] {i + 1}/{len(loader)}")
    return np.concatenate(feats), np.concatenate(labels).astype(np.int64)


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    ap.add_argument("--source", default="hf",
                    choices=["hf", "parquet", "imagefolder", "cub_root"])
    ap.add_argument("--train_dir", default=None)
    ap.add_argument("--test_dir", default=None)
    ap.add_argument("--parquet_dir", default="./data/cub200")
    ap.add_argument("--cub_root", default="/data/CUB_200_2011")
    ap.add_argument("--model", default="dino_vitb16", choices=list(HF_NAME.keys()))
    ap.add_argument("--base", type=int, default=None, help="override the base class count")
    ap.add_argument("--head_classes", type=int, default=None, help="override the head width")
    ap.add_argument("--no_pooler", action="store_true",
                    help="use the raw CLS token instead of the pretrained pooler")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jitter_extract", action="store_true",
                    help="add ColorJitter to the extraction transform (VB-CGCD bit-parity)")
    ap.add_argument("--output_dir", default="./features")
    ap.add_argument("--tag", default=None, help="output name prefix, defaults to --dataset")
    ap.add_argument("--out_suffix", default="perf_aligned")
    return ap.parse_args()


def main():
    args = get_args()
    spec = DATASETS[args.dataset]
    args.base = args.base or spec["base"]
    args.head_classes = args.head_classes or spec["head_classes"]
    args.tag = args.tag or args.dataset

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device) if torch.cuda.is_available() else torch.device("cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    tf_train = build_transform(jitter=False)
    tf_eval = build_transform(jitter=args.jitter_extract)

    model, dim = load_model(args.head_classes, args.model, use_pooler=not args.no_pooler)
    model.to(device)
    print(f"[model] {HF_NAME[args.model]} + BOFT, "
          f"{'CLS token' if args.no_pooler else 'pooler_output'}, "
          f"head={args.head_classes}-way, trained on classes < {args.base}")

    train_all, test_all, base_tr, base_te = make_loaders(args, spec, tf_train, tf_eval)
    print(f"[data] source={args.source}  base-train={len(base_tr)}  base-test={len(base_te)}  "
          f"full-train={len(train_all)}  full-test={len(test_all)}")

    ft_loader = DataLoader(base_tr, batch_size=args.batch_size, shuffle=True,
                           num_workers=args.num_workers)
    eval_loader = DataLoader(base_te, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers)

    opt = AdamW(model.parameters(), lr=args.lr)
    print(f"[finetune] AdamW lr={args.lr} bs={args.batch_size} epochs={args.epochs}")
    best = 0.0
    for epoch in range(args.epochs):
        model.train()
        for x, y in tqdm(ft_loader, desc=f"epoch {epoch + 1}/{args.epochs}"):
            x, y = x.to(device), y.to(device)
            out, _ = model(x)
            loss = F.cross_entropy(out, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        tl, ta = evaluate(model, eval_loader, device)
        best = max(best, ta)
        print(f"[TEST] epoch={epoch + 1} loss={tl:.4f} test_acc={ta:.2f} "
              f"(base-{args.base} closed-set top-1, {len(base_te)} test images)")
    print(f"[TEST-FINAL] dataset={args.dataset} base={args.base} "
          f"last={ta:.2f} best={best:.2f}")

    full_tr = DataLoader(train_all, batch_size=args.batch_size, shuffle=False,
                         num_workers=args.num_workers)
    full_te = DataLoader(test_all, batch_size=args.batch_size, shuffle=False,
                         num_workers=args.num_workers)
    print("[extract] train ...")
    Xtr, ytr = extract(model, full_tr, device, "train")
    print("[extract] test ...")
    Xte, yte = extract(model, full_te, device, "test")

    out = os.path.join(args.output_dir, f"{args.tag}_{args.model}_{args.out_suffix}.pt")
    torch.save({"features": torch.tensor(Xtr, dtype=torch.float32),
                "ys": torch.tensor(ytr, dtype=torch.long),
                "test_features": torch.tensor(Xte, dtype=torch.float32),
                "test_ys": torch.tensor(yte, dtype=torch.long),
                "backbone": args.model, "feat_dim": int(Xtr.shape[1])}, out)
    print(f"[save] {out}  train{Xtr.shape}  test{Xte.shape}")
    print("[done]")


if __name__ == "__main__":
    main()
