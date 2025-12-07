# Melanoma_Training_CUDA.py
"""
Training + lightweight inference script for ISIC-2019.
- Samples a smaller subset per class for quick, representative training.
- Uses GPU.
- Optional Gradio upload UI: run with `--gradio` to launch a file-explorer upload form.
"""

import os
import sys
import time
import json
import glob
import subprocess
from pathlib import Path
import random

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# -------------------- Configuration --------------------
DATA_DIR = Path('./isic2019')
IMAGE_DIR = DATA_DIR / 'images'
LABEL_CSV = DATA_DIR / 'ISIC_2019_Training_GroundTruth.csv'
NUM_CLASSES = 9 
BATCH_SIZE = 192
SEED = 42
MODEL_CHECKPOINT = Path('best_melanoma_model.pt')
PRED_DIR = Path('predictions')
PRED_DIR.mkdir(exist_ok=True)

# -------------------- Helper: ensure dataset via Kaggle CLI --------------------
def ensure_dataset(kaggle_dataset_slug='andrewmvd/isic-2019'):
    """If DATA_DIR doesn't exist or missing label CSV, try to download using kaggle CLI.
    The user must have kaggle CLI configured (kaggle.json placed correctly) and
    'kaggle' available on PATH.
    """
    if LABEL_CSV.exists() and IMAGE_DIR.exists():
        print('Dataset already present at', DATA_DIR)
        return True

    print('Dataset not found locally. Attempting to download via kaggle CLI...')
    try:
        subprocess.check_call([
            'kaggle', 'datasets', 'download', '-d', kaggle_dataset_slug,
            '-p', str(DATA_DIR), '--unzip'
        ])
        print('Kaggle download/unzip completed.')
    except FileNotFoundError:
        print('ERROR: kaggle CLI not found on PATH. Please ensure kaggle is installed and in PATH.')
        return False
    except subprocess.CalledProcessError as e:
        print('Kaggle CLI failed with exit code', e.returncode)
        return False

    return LABEL_CSV.exists() and IMAGE_DIR.exists()

# -------------------- Device and workers --------------------
import torch.backends.cudnn as cudnn
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Using device:', device)
if device.type == 'cuda':
    cudnn.benchmark = True

NUM_WORKERS = 4 if device.type == 'cuda' else 0

# --- AMP compatibility (works across torch versions) ---
# prefer torch.amp APIs if available, otherwise fall back to torch.cuda.amp
try:
    autocast_fn = torch.amp.autocast  # newer API
except Exception:
    try:
        from torch.cuda.amp import autocast as _autocast_fallback
        autocast_fn = _autocast_fallback
    except Exception:
        autocast_fn = None  # AMP not available

# GradScaler compatibility (try torch.amp then torch.cuda.amp)
try:
    from torch.amp import GradScaler as _GradScaler
except Exception:
    try:
        from torch.cuda.amp import GradScaler as _GradScaler
    except Exception:
        _GradScaler = None

# instantiate scaler in a version-tolerant way (try device_type then fallback to no-arg)
if device.type == 'cuda' and _GradScaler is not None:
    try:
        scaler = _GradScaler(device_type='cuda')
    except TypeError:
        scaler = _GradScaler()
else:
    scaler = None
# --- end AMP compatibility ---

# -------------------- Transforms --------------------
train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7,1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

val_transforms = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# -------------------- Dataset class --------------------
class SkinDataset(Dataset):
    def __init__(self, df, image_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def _resolve_path(self, image_name):
        # CSV may have names without extension like "ISIC_0000000"
        p = self.image_dir / str(image_name)
        if p.exists() and p.is_file():
            return p
        # Try with .jpg
        p_jpg = self.image_dir / (str(image_name) + '.jpg')
        if p_jpg.exists() and p_jpg.is_file():
            return p_jpg
        # Try with .jpeg
        p_jpeg = self.image_dir / (str(image_name) + '.jpeg')
        if p_jpeg.exists() and p_jpeg.is_file():
            return p_jpeg
        # Try with the value already containing an extension
        if Path(image_name).suffix:
            alt = self.image_dir / Path(image_name).name
            if alt.exists():
                return alt
        raise FileNotFoundError(f"Image file not found for CSV entry '{image_name}'. Checked: {p}, {p_jpg}, {p_jpeg}")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self._resolve_path(row['image'])
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        label = int(row['label'])
        return img, label

# -------------------- Sampling helper --------------------
def build_class_balanced_subset(df, image_col='image', max_per_class=1200, sample_seed=42):
    """Sample up to max_per_class rows per class, choosing items periodically for spread."""
    random.seed(sample_seed)
    sampled_rows = []
    if 'label' not in df.columns:
        raise RuntimeError("Expected 'label' column in df for sampling.")
    labels = sorted(df['label'].unique())
    for lab in labels:
        lab_rows = df[df['label'] == lab].copy()
        n = len(lab_rows)
        if n <= max_per_class:
            sampled = lab_rows
        else:
            step = max(1, n // max_per_class)
            sampled = lab_rows.iloc[::step].head(max_per_class)
        sampled_rows.append(sampled)
    out = pd.concat(sampled_rows).sample(frac=1, random_state=sample_seed).reset_index(drop=True)
    return out

# -------------------- Utility: prediction saver --------------------
def save_prediction_json(prediction_name, probs, name, age, sex, ethnicity, notes):
    out = {
        'timestamp': time.time(),
        'name': str(name),
        'age': str(age),
        'sex': str(sex),
        'ethnicity': str(ethnicity),
        'notes': str(notes),
        'prediction': str(prediction_name),
        'probabilities': probs.tolist()
    }
    fname = PRED_DIR / f"pred_{int(time.time())}.json"
    with open(fname, 'w') as f:
        json.dump(out, f, indent=2)
    return str(fname)

# -------------------- TRAIN / EVAL FUNCTIONS --------------------
def train_epoch(model, loader, optimizer, criterion, scaler):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()

        if device.type == 'cuda' and scaler is not None and autocast_fn is not None:
            try:
                with autocast_fn(device_type='cuda'):
                    outputs = model(imgs)
                    loss = criterion(outputs, labels)
            except TypeError:
                with autocast_fn():
                    outputs = model(imgs)
                    loss = criterion(outputs, labels)

            # scale + backward + step with GradScaler
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct/total

def eval_epoch(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    preds_list = []
    labels_list = []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * imgs.size(0)
            preds_list.append(outputs.softmax(dim=1).cpu().numpy())
            labels_list.append(labels.cpu().numpy())
    preds = np.vstack(preds_list)
    labels = np.concatenate(labels_list)
    pred_labels = preds.argmax(axis=1)
    return running_loss / len(labels), pred_labels, labels

# -------------------- Inference helper (can be used by Gradio) --------------------
def preprocess_pil(img_pil):
    return val_transforms(img_pil).unsqueeze(0)

def predict_image_and_save_inplace(model_for_pred, img_pil, name, age, sex, ethnicity, notes, class_names_map):
    x = preprocess_pil(img_pil).to(device)
    if device.type == 'cuda' and autocast_fn is not None:
        try:
            with autocast_fn(device_type='cuda'):
                logits = model_for_pred(x)
        except TypeError:
            with autocast_fn():
                logits = model_for_pred(x)
    else:
        logits = model_for_pred(x)

    probs = torch.softmax(logits, dim=1).cpu().detach().numpy()[0]
    top_idx = int(np.argmax(probs))
    top_name = class_names_map.get(top_idx, str(top_idx))
    fname = save_prediction_json(top_name, probs, name, age, sex, ethnicity, notes)
    return top_name + f" (p={probs[top_idx]:.3f})", fname


# -------------------- Model loading for inference --------------------
def load_model_for_inference(checkpoint_path=MODEL_CHECKPOINT, num_classes=None):
    if num_classes is None:
        num_classes = NUM_CLASSES
    model_inf = models.resnet50(pretrained=False)
    model_inf.fc = nn.Linear(model_inf.fc.in_features, num_classes)
    if checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device)
        model_inf.load_state_dict(ckpt)
    else:
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
    model_inf.to(device)
    model_inf.eval()
    return model_inf

# -------------------- MAIN FLOW --------------------
if __name__ == '__main__':
    launch_gradio = '--gradio' in sys.argv

    # 1) Ensure dataset present (or attempt to download)
    ok = ensure_dataset()
    if not ok:
        print("\nDataset not available. Please place data in ./isic2019/ or ensure kaggle CLI works.")
        if launch_gradio:
            print("Gradio mode requested but dataset/checkpoint may be missing — you can still run Gradio if you have a saved checkpoint.")
        # continue to try loading CSV
    if not LABEL_CSV.exists():
        print("Label CSV not found at:", LABEL_CSV)
        # if user wants only inference, they can still proceed if checkpoint exists
    else:
        raw = pd.read_csv(LABEL_CSV)

        if 'label' in raw.columns and 'image' in raw.columns:
            df = raw[['image','label']].copy()
            label_cols = ['label']
        elif 'image' in raw.columns:
            images = raw['image']
            label_cols = [c for c in raw.columns if c != 'image']
            label_cols = sorted(label_cols)  # deterministic ordering
            labels_idx = raw[label_cols].values.argmax(axis=1)
            df = pd.DataFrame({'image': images, 'label': labels_idx})
        else:
            raise RuntimeError('Unexpected CSV format for ISIC labels. Please inspect the CSV file.')

        # Create class name mapping from label_cols if available
        class_names = {i: label_cols[i] if i < len(label_cols) else str(i) for i in range(len(label_cols))}
        NUM_CLASSES = len(label_cols)
        print('Detected classes:', class_names)

        MAX_PER_CLASS = 1200
        subset_df = build_class_balanced_subset(df, max_per_class=MAX_PER_CLASS, sample_seed=SEED)
        print("Using a sampled subset -> total rows:", len(subset_df))

        # Train/val/test split on subset
        train_df, temp_df = train_test_split(subset_df, test_size=0.30, stratify=subset_df['label'], random_state=SEED)
        val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['label'], random_state=SEED)

        train_ds = SkinDataset(train_df, IMAGE_DIR, transform=train_transforms)
        val_ds = SkinDataset(val_df, IMAGE_DIR, transform=val_transforms)
        test_ds = SkinDataset(test_df, IMAGE_DIR, transform=val_transforms)

        print('split sizes -> train:', len(train_ds), 'val:', len(val_ds), 'test:', len(test_ds))

        # Build sample weights
        label_counts = train_df['label'].value_counts().to_dict()
        samples_weight = train_df['label'].map(lambda x: 1.0 / label_counts[int(x)]).values
        samples_weight = torch.tensor(samples_weight, dtype=torch.double)
        sampler = WeightedRandomSampler(samples_weight, num_samples=len(samples_weight), replacement=True)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=NUM_WORKERS)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

        # -------------------- Model setup --------------------
        model = models.resnet50(pretrained=True)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
        model = model.to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-4)

        # NOTE: scaler already created in AMP compatibility block above (scaler variable)
        # -------------------- Training loop --------------------
        best_val_acc = 0.0
        NUM_EPOCHS = 30
        for epoch in range(1, NUM_EPOCHS + 1):
            train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, scaler)
            val_loss, val_preds, val_labels = eval_epoch(model, val_loader, criterion)
            val_acc = (val_preds == val_labels).mean()
            print(f"Epoch {epoch} - train loss {train_loss:.4f} acc {train_acc:.3f} | val acc {val_acc:.3f}")
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), MODEL_CHECKPOINT)
        print('training finished. best val acc =', best_val_acc)

        # -------------------- Evaluation on test set --------------------
        model = models.resnet50(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
        if MODEL_CHECKPOINT.exists():
            model.load_state_dict(torch.load(MODEL_CHECKPOINT, map_location=device))
            model.to(device)
            model.eval()
            _, test_preds, test_labels = eval_epoch(model, test_loader, criterion)
            print(classification_report(test_labels, test_preds))
            cm = confusion_matrix(test_labels, test_preds)
            print('Confusion matrix:\n', cm)
        else:
            print("No checkpoint found for evaluation.")

    # -------------------- Optionally launch Gradio for quick file-explorer upload inference ----
    # Use python Melanoma_Training_CUDA.py --gradio
    if launch_gradio:
        try:
            import gradio as gr
        except Exception as e:
            print("Gradio not installed. Install with `pip install gradio` to use the upload UI.")
            sys.exit(1)

        # Lazy load model for inference (use saved checkpoint if available)
        def get_inference_model():
            global _INF_MODEL, class_names
            if '_INF_MODEL' in globals() and _INF_MODEL is not None:
                return _INF_MODEL
            try:
                _INF_MODEL = load_model_for_inference(MODEL_CHECKPOINT, num_classes=NUM_CLASSES)
            except Exception as e:
                # If checkpoint missing, fall back to the trained model variable if available
                if 'model' in globals():
                    _INF_MODEL = model
                    _INF_MODEL.to(device)
                    _INF_MODEL.eval()
                else:
                    raise e
            return _INF_MODEL

        def gradio_predict(img_pil, name, age, sex, ethnicity, notes):
            mdl = get_inference_model()
            return predict_image_and_save_inplace(mdl, img_pil, name, age, sex, ethnicity, notes, class_names)

        iface = gr.Interface(
            fn=gradio_predict,
            inputs=[
                gr.Image(type='pil', label='Upload image (file explorer)'),
                gr.Textbox(label='Name'),
                gr.Number(label='Age'),
                gr.Dropdown(['Male','Female','Other'], label='Sex'),
                gr.Textbox(label='Ethnicity'),
                gr.Textbox(label='Notes', lines=2)
            ],
            outputs=[gr.Textbox(label='Prediction'), gr.File(label='Saved JSON')],
            title='Melanoma quick inference (upload image)'
        )
        print("Launching Gradio inference UI -- open the displayed URL in your browser.")
        iface.launch(share=False)

    print("\n=== Finished script ===\n")
