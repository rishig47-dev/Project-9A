# Occlusion-Aware ViT for Cross-Camera Person Re-Identification

A compact **Vision Transformer (3.04 M parameters)** for cross-camera person re-identification (Re-ID) that is robust to **occlusion** and to **unseen camera styles**, with a complete path from synthetic data to **ONNX / TensorRT deployment on NVIDIA Jetson**.

> Author: **Galla Rishi**, Master's in Robotics, Mahindra University

## Idea in one line
*First decide which image patches are visible, then trust the visible patches more.*

- **Visibility head** predicts a visible/occluded score for each of the 32 patches (trained with the known occlusion mask).
- **Visibility-biased attention** adds `log(v + eps)` to attention scores, so occluded patches are ignored.
- **Visibility-weighted pooling** + 4 body-part features (head / torso / legs / feet).
- **Domain generalisation:** MixStyle on tokens + camera-style augmentation (colour cast, grayscale, blur, low resolution, noise).
- **Training recipe:** ID loss (label smoothing) + batch-hard triplet + part loss + visibility loss, BNNeck embedding (256-d).

```
Image 128x64 -> Patch embed (32 tokens) -> Blocks 1-2 (+MixStyle) -> Blocks 3-6 (visibility-biased attention)
                                                 |                              |
                                          Visibility head ---------> Visibility-weighted pooling + parts -> BNNeck 256-d
```

## Results (synthetic benchmark, single run, seed 0, NVIDIA T4)
Test identities are never seen in training. *Unseen cameras* 4-6 have different styles from training cameras 0-3. Occluded queries receive a random 25-50 % occluder.

| Test cameras | Query | Baseline mAP / R-1 | Proposed mAP / R-1 |
|---|---|---|---|
| Seen | clean | **99.8 / 100.0** | 92.3 / 98.6 |
| Seen | occluded | 46.3 / 43.8 | **70.3 / 76.2** |
| Unseen | clean | 1.0 / 0.0 | **23.9 / 38.9** |
| Unseen | occluded | 2.0 / 0.8 | **16.0 / 24.1** |

Full numbers (including Rank-5/10) are in [`results/results.csv`](results/results.csv). The *baseline* is the identical network trained without occlusion augmentation, MixStyle/style augmentation and visibility-biased attention.

**Honest notes**
- Data are **synthetic**; this validates the pipeline and the occlusion / camera-shift logic, not real-world accuracy. Fine-tune on real Re-ID data (e.g. Market-1501, MSMT17) before real use.
- Single seed and no per-component ablation yet; the baseline removes all proposed parts at once.
- Style augmentation includes grayscale / low-resolution effects that resemble some unseen test cameras.
- Jetson latency has not been benchmarked in this repository's results yet (use `jetson_reid.py --benchmark`).

## Repository structure
```
.
├── reid/                   # Python package
│   ├── constants.py        # image size, patch grid
│   ├── synthetic.py        # procedural multi-camera person generator
│   ├── augment.py          # occlusion (+GT visibility), geometric and camera-style augmentation
│   ├── model.py            # MixStyle, visibility-biased attention, OccReIDViT
│   └── engine.py           # training loop, feature extraction, CMC / mAP evaluation
├── scripts/
│   ├── train.py            # train baseline + proposed, evaluate, save results
│   ├── evaluate.py         # evaluate saved checkpoints
│   └── export_onnx.py      # ONNX export + verification + CPU benchmark
├── jetson/
│   ├── jetson_reid.py      # ONNX Runtime (TensorRT FP16) runtime + cross-camera gallery
│   └── deploy_jetson.sh    # Jetson setup, trtexec engine build, benchmark commands
├── notebooks/              # self-contained Google Colab notebook (train -> test -> export)
├── paper/main.tex          # Overleaf-ready paper
├── results/results.csv     # measured results
├── tests/test_smoke.py     # quick CPU sanity tests
├── requirements.txt
├── requirements-jetson.txt
└── LICENSE
```

## Quick start

### Option A: Google Colab (easiest)
Open `notebooks/occlusion_aware_reid_vit_jetson.ipynb` in Colab, set **Runtime -> T4 GPU**, and **Run all** (about 10 minutes). The last cells export the ONNX model and download `jetson_bundle.zip`.

### Option B: local / server
```bash
git clone <your-repo-url> && cd <repo-folder>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -q                                   # optional sanity tests
python scripts/train.py                     # full run: 2 models x 2500 steps (about 3 min on a T4 GPU)
python scripts/train.py --steps 300         # quick smoke run
python scripts/evaluate.py outputs/baseline.pt outputs/proposed.pt
python scripts/export_onnx.py outputs/proposed.pt --out outputs/reid_vit.onnx
```
`train.py` writes to `outputs/`: checkpoints, `results.csv`, `results_latex_rows.txt` (paste into the paper table) and `loss_curves.png`.

## Deploy on NVIDIA Jetson
1. Copy `outputs/reid_vit.onnx` and the `jetson/` folder to the device:
   ```bash
   scp outputs/reid_vit.onnx jetson/* user@<jetson-ip>:~/reid/
   ```
2. On the Jetson (JetPack 5.x / 6.x): follow `requirements-jetson.txt`, then
   ```bash
   cd ~/reid && bash deploy_jetson.sh                       # max-performance mode, trtexec FP16 engine, benchmark
   python3 jetson_reid.py --benchmark                       # latency through ONNX Runtime + TensorRT EP
   python3 jetson_reid.py --source 0 --cam-name cam0 --gallery gallery.npz --show
   python3 jetson_reid.py --source rtsp://user:pass@ip/stream --cam-name gate_east --gallery gallery.npz
   ```
   One process per camera sharing `gallery.npz` keeps global identities consistent across cameras. Heavily occluded crops (mean visibility < 0.75) are matched but never written into the gallery. The default person detector is OpenCV HOG; replace `detect()` with a YOLO/TensorRT detector for production, and calibrate `--thr` on your own cameras.

**Model I/O:** input `float32 [B,3,128,64]` RGB in 0-1; outputs `embedding [B,256]` (L2-normalised) and `visibility [B,32]`.

## Paper
`paper/main.tex` is a single file: upload it to [Overleaf](https://www.overleaf.com) and compile with pdfLaTeX.

## Responsible use
Person Re-ID processes biometric-like data. Use it only where it is lawful and authorised, with access control, retention limits and audit logs on the identity gallery.

## References
1. A. Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, ICLR 2021.
2. S. He et al., *TransReID: Transformer-based Object Re-Identification*, ICCV 2021.
3. K. Zhou et al., *Domain Generalization with MixStyle*, ICLR 2021.
4. H. Luo et al., *Bag of Tricks and a Strong Baseline for Deep Person Re-Identification*, CVPR Workshops 2019.
5. J. Miao et al., *Pose-Guided Feature Alignment for Occluded Person Re-Identification*, ICCV 2019.

## License
MIT, see [LICENSE](LICENSE).
