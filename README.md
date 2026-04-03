## Unsupervised Domain Adaptation for Helmet Detection (CycleGAN + YOLOv8)

This project adapts a **labeled source** helmet dataset (e.g., India) to a **target** region (e.g., Southeast Asia) using an **unsupervised** image-to-image translation model (CycleGAN), then trains **YOLOv8** on the adapted images.

### High-level pipeline

1. **Preprocess**
   - Resize/copy source images to `data/cyclegan/trainA`
   - Resize/copy target images to `data/cyclegan/trainB`
   - Resize/copy source images+labels to `data/det/images/{train,val}` and `data/det/labels/{train,val}`
2. **Train CycleGAN** `source -> target` (unpaired)
3. **Adapt source training images**
   - Translate source images to target style into `data/adapted/images/{train,val}`
   - Copy YOLO labels unchanged into `data/adapted/labels/{train,val}`
4. **Train YOLOv8** on adapted images (labels reused from source)
5. **Evaluate** on a small labeled target test set (optional but recommended)

### Folder layout (what scripts expect)

After preprocessing you should have:

- `data/cyclegan/trainA/*.jpg` (source, unlabeled for GAN)
- `data/cyclegan/trainB/*.jpg` (target, unlabeled for GAN)
- `data/det/images/train|val/*.jpg`
- `data/det/labels/train|val/*.txt` (YOLO normalized labels)
- `data/adapted/images/train|val/*.jpg`
- `data/adapted/labels/train|val/*.txt` (copied from source)

### Install dependencies

```powershell
cd "C:\Users\metan\OneDrive\Desktop\app1"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For PyTorch, you may need to install a CUDA-enabled wheel depending on your machine. See comments in `requirements.txt`.

### Datasets you need (real project)

| Role | Labels? | What to collect |
|------|---------|------------------|
| **Source** | Yes (YOLO `.txt`) | Helmet / rider scenes from your “training region” (e.g., India): same camera types as you care about if possible. |
| **Target** | No | Unlabeled road / bike scenes from the **new region** (e.g., Southeast Asia): varied lighting, helmets, backgrounds. |
| **Evaluation (recommended)** | Yes | A **small** held-out target set (hundreds to a few thousand images) labeled only for metrics—not used to train the GAN or detector. |

**Where to get data (you download manually; most need a free account):**

- [Roboflow Universe – helmet / motorcycle helmet](https://universe.roboflow.com/search?q=helmet) — export **YOLOv8** (images + `labels` folder).
- [Kaggle – helmet detection / hard hat](https://www.kaggle.com/search?q=helmet+detection+in%3Adatasets) — convert to YOLO if the archive is COCO/VOC.
- **Target (unlabeled):** your own deployment footage, or generic traffic / street image sets (no labels required for CycleGAN).

After download, use folders like:

- `.../source/images` + `.../source/labels` (matching basenames)
- `.../target/images` (only images)

### Run end-to-end with a built-in demo (no download)

This generates **synthetic** images + fake YOLO boxes so you can verify the pipeline runs. **Replace with real data** for meaningful detection quality.

```powershell
cd "C:\Users\metan\OneDrive\Desktop\app1"
.\.venv\Scripts\Activate.ps1

python scripts\create_demo_dataset.py --out data\demo --num_source 24 --num_target 24

python scripts\preprocess_for_cyclegan.py `
  --source_images "data\demo\source\images" `
  --source_labels "data\demo\source\labels" `
  --target_images "data\demo\target\images" `
  --out_dir "data" `
  --img_size 256 `
  --val_ratio 0.1

python scripts\train_cyclegan.py `
  --trainA "data\cyclegan\trainA" `
  --trainB "data\cyclegan\trainB" `
  --out_dir "outputs\cyclegan" `
  --img_size 256 `
  --epochs 5

python scripts\adapt_source_to_target.py `
  --ckpt "outputs\cyclegan\checkpoints\G_ab_final.pt" `
  --source_images "data\det\images\train" `
  --source_labels "data\det\labels\train" `
  --out_images "data\adapted\images\train" `
  --out_labels "data\adapted\labels\train" `
  --img_size 256

python scripts\adapt_source_to_target.py `
  --ckpt "outputs\cyclegan\checkpoints\G_ab_final.pt" `
  --source_images "data\det\images\val" `
  --source_labels "data\det\labels\val" `
  --out_images "data\adapted\images\val" `
  --out_labels "data\adapted\labels\val" `
  --img_size 256

python scripts\train_yolo8.py `
  --data_root "data\adapted" `
  --model yolov8n.pt `
  --epochs 5 `
  --imgsz 256 `
  --num_classes 1
```

For real training, use more images and higher `--epochs` (CycleGAN often **100–200+**; YOLO **50–100+**). Use GPU if available.

### Step 1: Preprocess

You provide:
- `--source_images`: folder containing labeled source images
- `--source_labels`: folder containing YOLO `.txt` labels (same basenames as images)
- `--target_images`: folder containing unlabeled target images

Example:

```powershell
python scripts\preprocess_for_cyclegan.py `
  --source_images "D:\datasets\source_helmet\images" `
  --source_labels "D:\datasets\source_helmet\labels" `
  --target_images "D:\datasets\target_southeast_asia\images" `
  --out_dir "data" `
  --img_size 256 `
  --val_ratio 0.1
```

### Step 2: Train CycleGAN

```powershell
python scripts\train_cyclegan.py `
  --trainA "data\cyclegan\trainA" `
  --trainB "data\cyclegan\trainB" `
  --out_dir "outputs\cyclegan" `
  --img_size 256 `
  --epochs 200
```

This produces `outputs\cyclegan\checkpoints\G_ab_final.pt`

### Step 3: Adapt source images to target style

```powershell
python scripts\adapt_source_to_target.py `
  --ckpt "outputs\cyclegan\checkpoints\G_ab_final.pt" `
  --source_images "data\det\images\train" `
  --source_labels "data\det\labels\train" `
  --out_images "data\adapted\images\train" `
  --out_labels "data\adapted\labels\train" `
  --img_size 256
```

Repeat Step 3 for `val`:

```powershell
python scripts\adapt_source_to_target.py `
  --ckpt "outputs\cyclegan\checkpoints\G_ab_final.pt" `
  --source_images "data\det\images\val" `
  --source_labels "data\det\labels\val" `
  --out_images "data\adapted\images\val" `
  --out_labels "data\adapted\labels\val" `
  --img_size 256
```

### Step 4: Train YOLOv8 on adapted images

```powershell
python scripts\train_yolo8.py `
  --data_root "data\adapted" `
  --model yolov8n.pt `
  --epochs 80 `
  --imgsz 640 `
  --num_classes 1
```

### Step 5: Evaluate (optional)

Evaluation on target requires a labeled target test set. If you have it, structure it like:
- `target_test/images/*.jpg`
- `target_test/labels/*.txt`

Then run `scripts\evaluate_yolo8.py`.

### Notes / assumptions

- Labels are assumed to be **YOLO txt format** with normalized coordinates.
- CycleGAN expects **unpaired** images: it does not use labels.
- Resize is applied consistently; labels remain valid for detection because YOLO coordinates are normalized.

