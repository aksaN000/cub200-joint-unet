# Bird segmentation and species classification on CUB-200-2011

CSE428 (Image Processing) project, BRAC University. One network looks at a bird photo and gives two answers: a mask of the bird's pixels and the species, out of 200. The encoder is shared; a U-Net decoder produces the mask and a classifier head on the deepest encoder map produces the species. Both tasks are trained together with one loss.

| Model | What it is | Input | Role |
|---|---|---|---|
| A1 | U-Net + classifier head, everything trained from scratch | 256 px | required |
| A2 | Attention U-Net + classifier head, everything from scratch | 256 px | required |
| B1 | U-Net decoder and head on an ImageNet-pretrained ResNet-50 | 384 px | comparison |
| B2 | Attention U-Net decoder and head on the pretrained ResNet-50 | 384 px | comparison |

In B1 and B2 only the encoder starts from ImageNet weights; the decoder and the head are trained from random weights.

## Results

Official CUB test split, 5,794 photos, masks scored at the original photo size. The interval is a 95% bootstrap interval (1,000 resamples).

| Model | Top-1 | Top-5 | Macro F1 | mIoU | Bird IoU | Params (M) | GMACs |
|---|---|---|---|---|---|---|---|
| A1 | 0.709 (0.697 to 0.721) | 0.882 | 0.707 | 0.928 | 0.875 | 31.45 | 48.17 |
| A2 | 0.718 (0.706 to 0.729) | 0.886 | 0.716 | 0.929 | 0.877 | 32.48 | 48.77 |
| B1 | 0.813 (0.802 to 0.822) | 0.950 | 0.814 | 0.952 | 0.917 | 31.29 | 20.77 |
| B2 | 0.828 (0.818 to 0.837) | 0.953 | 0.828 | 0.956 | 0.923 | 35.17 | 21.91 |

- Attention gates help a little: on the same test photos A2 is right on 336 that A1 gets wrong and wrong on 285 that A1 gets right (sign test p = 0.045); B2 against B1 is 236 against 147 (p = 6e-6).
- ImageNet pretraining is worth about ten points of top-1.
- Bonus 1 (seven encoders): a ViT-S/16 encoder reaches 0.881 +/- 0.003 test top-1 over three seeds, ConvNeXt-T 0.853 +/- 0.004, ResNet-50 (B2) 0.819 +/- 0.008. Both winners were pretrained on ImageNet-21k, the others on ImageNet-1k.
- Bonus 2 (four optimisers, five learning rates from 1e-4 to 1e-2): Adam, RMSprop and AdamW tie at their best (validation top-1 0.793, 0.788, 0.783); SGD needs larger rates (0.742 at 1e-2), and RMSprop diverges at 1e-2.
- Bonus 3 (EfficientDet's BiFPN as the U-Net decoder): better masks with fewer parameters (mIoU 0.928 to 0.941 from scratch, 0.952 to 0.957 pretrained; 21.5 M instead of 31.4 M parameters from scratch), while top-1 stays within the seed spread.
- Ablations: training the two tasks together gives no measurable gain to either task; fine-tuning the encoder is worth 4.4 points of top-1 over freezing it.

## Files

| Path | What it holds |
|---|---|
| `project.ipynb` | The whole project, sections 1 to 13: data, preprocessing, models, training, evaluation, results, bonus tasks, live demo. Its first cell maps every guideline requirement to a section. |
| `experiments.ipynb` | The longer bonus runs (encoders, seeds, ablations, optimisers, BiFPN), trained on a rented RTX 5090. It runs the project notebook's own code and appends one row per run to `results/experiments/runs.csv`. |
| `results/` | Metrics tables, per-epoch histories, per-photo test outputs (`results/test/*.npz`), the training log and the figures. |
| `checkpoints/` | Trained weights (not in git; see below). |
| `data/` | CUB-200-2011 and its segmentations, plus the letterbox caches (not in git). |

## Running it

Python 3.12. On a PC with an NVIDIA GPU:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

On a Mac (Apple silicon), install the same file without the extra index; PyTorch uses the `mps` device.

The first cell of `project.ipynb` sets `TRAIN = False`. In that mode every model is loaded from `checkpoints/<name>_best.pt` and nothing is retrained; running the notebook from the top then takes minutes. With `TRAIN = True` it trains A1, A2, B1 and B2 (about 10 hours in total on an RTX 3060 12 GB) and can resume from `checkpoints/<name>_last.pt` after an interruption.

**Data.** The notebook downloads CUB-200-2011 and the segmentations into `data/` if they are missing and checks their MD5 sums. If the Caltech server refuses the download, get `CUB_200_2011.tgz` and `segmentations.tgz` from the dataset page and put them in `data/raw/`.

**Weights.** The trained checkpoints are on Hugging Face at [aksaN000/cub200-joint-unet](https://huggingface.co/aksaN000/cub200-joint-unet):

```
huggingface-cli download aksaN000/cub200-joint-unet --include "checkpoints/*" --local-dir .
```

**Demo.** Section 13 of the notebook: set `DEMO_MODEL` to `"A1"`, `"A2"`, `"B1"` or `"B2"`, put image paths or test indices in `DEMO_IMAGES`, and run the cell. Each image is shown in the guideline's format: the original image, the image with the true mask, the image with the predicted mask, and the original class, predicted class and IoU. Section 13.2 checks that the machine reproduces the saved test results.

## Limitations

- The scratch and pretrained models differ in input size (256 against 384 px) as well as in pretraining.
- Each main model was trained once; B2's three seeds span 0.813 to 0.828 top-1.
- CUB overlaps ImageNet: Picek et al. (WACV 2022) count 43 of the 5,794 test photos (0.74%). This can only affect the pretrained models.
- At least 4% of CUB's labels are wrong (Van Horn et al., CVPR 2015).

## Licence

**Code, trained weights and results tables:** Creative Commons Attribution-NonCommercial 4.0 (CC BY-NC 4.0), see `LICENSE`. You may reuse and adapt them for non-commercial purposes with credit.

**CUB-200-2011 photos are not covered by this licence.** Caltech provides CUB-200-2011 (Wah et al., 2011) for non-commercial research and educational purposes and states that it does not own the copyrights to the images; each photo belongs to its photographer. The dataset itself is not in this repository, and the notebook downloads it from the source. However, some CUB photos and masks appear inside this repository, shown only to document the method:

- the figures `results/figures/grid_3x3.png`, `letterbox.png`, `augmentation.png`, `boxes.png` and `attention_maps.png`;
- the saved outputs of `project.ipynb` (data exploration, demo predictions, Grad-CAM).

These copies are included for non-commercial research and education under Caltech's terms. They may not be reused commercially or relicensed, and the CC BY-NC licence above does not apply to them. To use the photos, obtain CUB-200-2011 from Caltech and follow its terms.
