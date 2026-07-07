# CTLAS Demo

<p align="center">
  <img src="assets/readme/paradigm_absence.gif" width="360" alt="Component absence animation">
  <img src="assets/readme/paradigm_misplaced.gif" width="360" alt="Component misplacement animation">
</p>

<p align="center">
  <img src="assets/readme/paradigm_redundant.gif" width="360" alt="Component redundancy animation">
  <img src="assets/readme/paradigm_grounded_replace.gif" width="360" alt="Grounded-SAM local replacement animation">
</p>

## Run Demo

```bash
cd CTLAS_0706
python ctlas_demo.py
```

Outputs are saved to:

```text
save_images/
```

Run one anomaly type:

```bash
python ctlas_demo.py --anomaly_type absence
python ctlas_demo.py --anomaly_type misplaced
python ctlas_demo.py --anomaly_type redundant
python ctlas_demo.py --anomaly_type replace
```

## Download Large Files

Large model files are not included in this repository. Download them and place them exactly as shown below.

| File | Download | Place at |
| --- | --- | --- |
| GroundingDINO Swin-T checkpoint | `https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth` | `groundingdino_swint_ogc.pth` |
| Segment Anything ViT-H checkpoint | `https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth` | `sam_vit_h_4b8939.pth` |
| LaMa Big-Lama checkpoint | Big-Lama pretrained checkpoint from LaMa / Inpaint-Anything | `pretrained_models/big-lama/models/best.ckpt` |
| Stable Diffusion Inpainting | HuggingFace model `runwayml/stable-diffusion-inpainting` | HuggingFace cache, or use `--cache_dir /path/to/cache` |
| GroundingDINO tokenizer | HuggingFace model `bert-base-uncased` | HuggingFace cache |

The LaMa checkpoint folder should look like:

```text
pretrained_models/big-lama/
+-- config.yaml
+-- models/
    +-- best.ckpt
```

## Included Demo Files

```text
CTLAS_0706/
+-- README.md
+-- ctlas_demo.py
+-- synthesis_utils.py
+-- lama_inpaint.py
+-- utils/
+-- source/
+|   +-- breakfast_box/train/good/001.png
+|   +-- juice_bottle/train/good/001.png
+|   +-- pushpins/train/good/001.png
+|   +-- splicing_connectors/train/good/001.png
+-- selecet_mask/
+|   +-- breakfast_box/001.png
+|   +-- juice_bottle/001.png
+|   +-- pushpins/001.png
+|   +-- splicing_connectors/001.png
+-- mvtec_loco_mask/
+|   +-- juice_bottle/001.png
+-- lama/
+-- pretrained_models/big-lama/config.yaml
+-- GroundingDINO/
+-- segment_anything/
+-- assets/readme/
```

## Acknowledgments

This demo builds on LaMa, GroundingDINO, Segment Anything, Stable Diffusion Inpainting, and the MVTec LOCO AD dataset.
