# Smart Waste Classification System

Supervised multi-class image classification project covering **6 waste categories** (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`) with a **2,521-image cleaned dataset** split **80% train / 10% validation / 10% test**.

## Deliverables
- `Minahil_CMS_0016_Code.py` — Unified CLI script for dataset cleaning/splitting, classical ML training & evaluation (SVM, Random Forest, KNN), PyTorch `CompactCNN` training, and single-image inference.
- `Minahil_CMS_0016_ML.ipynb` — Jupyter Notebook for dataset inspection, 80/10/10 split verification, feature extraction (HOG + RGB histograms), and model training/comparison.
- `Minahil_CMS_0016_PPT.pptx` — Project presentation.
- `dataset/metadata.csv` & `dataset/class_names.txt` — Cleaned dataset metadata and class labels (`dataset/images/` added once populated).
- `reports/` — Model summary metrics, evaluation JSON/CSV files, and confusion matrices.

## Usage
```bash
pip install -r requirements.txt
python Minahil_CMS_0016_Code.py --mode train_ml
python Minahil_CMS_0016_Code.py --mode train_cnn --epochs 15
python Minahil_CMS_0016_Code.py --mode predict --image path/to/image.jpg
```
