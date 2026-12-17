# SCoBR: RGB-D Grading of Phoenix Oyster Mushroom Caps for Selective Harvesting under Sparse Depth Observations

SCoBR performs sparse-depth-conditioned boundary refinement. The grading stage combines regional RGB features with geometry measured inside aligned depth masks and falls back to RGB when the depth admission conditions are unmet.

## Setup

Use Python 3.8 or 3.9 with PyTorch 2.4.0 and TorchVision 0.19.0. For GPU inference, install compatible CUDA builds. Install Git LFS before cloning.

    git clone https://github.com/DayongWang-coder/SCoBR.git
    cd SCoBR
    git lfs pull
    python -m pip install -r requirements.txt
    python infer.py --verify-weights

TorchVision retrieves its public Mask R-CNN initialization at first use unless already cached. The included task weights replace those parameters. The weight manifest records SHA-256 checksums for the distributed files and original checkpoints. Profiles share byte-identical tensors within each fold. Inference reconstructs the complete tensor state without changing parameter values. The four largest checkpoints are stored in Git LFS fragments and reassembled in memory.

## Inference

Provide an RGB image, the corresponding aligned single-channel raw depth TIFF and the camera capture metadata JSON. Geometry needs the RGB intrinsics, successful Z-unit readback and the depth-to-RGB alignment flag. Missing metadata selects RGB grading.

    python infer.py --rgb frame_rgb.png --depth frame_depth.tiff --metadata frame.json --output outputs/grades.json
    python infer.py --rgb frame_rgb.png --depth frame_depth.tiff --metadata frame.json --segmentation scobr --output outputs/scobr_grades.json
    python infer.py --rgb frame_rgb.png --depth frame_depth.tiff --segmentation scobr --profile fixed --segmentation-only --output outputs/masks.json

The first command uses the ordinary RGB proposals and regional RGB-D grading. It averages the nine retained seed-42 group classifiers, as in the dated transport check. Use the option --grading-group log_01 to select that held-out group classifier. The second command uses fold-1 SCoBR masks with the same grading backbone. The option --segmentation consensus selects the matched RGB segmentation. JSON outputs include COCO-format RLE masks, detection scores and, when grading is enabled, suitable-class probabilities.

The fixed profile is the 18-image segmentation configuration rated at 63.99 mask AP. The three fold profiles are the original grouped validation configurations rated at 58.31 pooled AP. The original data and annotations are maintained separately. Reproducing the reported evaluation requires these data and splits.
