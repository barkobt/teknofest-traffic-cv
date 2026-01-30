# Teknofest Traffic CV

Computer Vision pipeline for traffic image processing. Developed for **Teknofest 2024 Ulaşımda Yapay Zeka Yarışması**. Our team advanced to the 2nd stage.

## Data

**Images are NOT included in this repository** due to Teknofest competition data usage restrictions and copyright. Place your own traffic images in `data/images/` before running the pipeline.

## Quick Start

1. **Install requirements:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run processing:**
   ```bash
   python run.py
   ```

3. **Find results in `data/output/`**

## Output Folders

| Folder | Contents |
|--------|----------|
| `noise/white` | Images with white (salt) noise added |
| `noise/black` | Images with black (pepper) noise added |
| `filtered` | Median blur - reduces noise, keeps edges |
| `morphology/gradient` | Edge detection (morphological gradient) |
| `morphology/erosion` | Shrinks bright regions |
| `morphology/dilation` | Expands bright regions |
| `morphology/opening` | Removes small objects |
| `morphology/closing` | Fills small holes |
| `thresholded` | Binary images (adaptive threshold) |

## Project Structure

```
teknofest-traffic-cv/
├── README.md
├── requirements.txt
├── run.py
├── data/
│   ├── images/     # Put your traffic images here
│   └── output/     # Processed results
└── src/
    ├── utils.py
    ├── noise.py
    ├── filter.py
    ├── morph.py
    ├── threshold.py
    └── blend.py
```
