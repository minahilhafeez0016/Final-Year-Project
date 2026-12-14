# Model Comparison Summary

- **Features (Classical ML):** `48x48` resized image with HOG (`orientations=9`, `pixels_per_cell=(8,8)`, `cells_per_block=(2,2)`) + 16-bin per-channel RGB colour histogram.
- **Models Evaluated:** SVM (RBF), Random Forest, K-Nearest Neighbors (KNN), and PyTorch `CompactCNN` (`128x128` RGB input).
