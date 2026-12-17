# Plant Guard
Run (Python 3.10 to 3.13), from this folder:

    pip install -r requirements.txt
    python app.py

Open http://127.0.0.1:5000. Demo images are in `samples/`. Admin password: `plantguard` (change with ADMIN_PASSWORD).

Retrain from scratch: delete model.keras, then `python train.py <PlantVillage/raw/color> 20`
(dataset: github.com/spMohanty/PlantVillage-Dataset). Up to 700 images per class, split 70/15/15.

Requirements covered: FR-01 to FR-10, and use cases 1 to 5. Test results are in metrics.json and on the About page.
Note: the split is by image, and PlantVillage has several photos of some leaves, so test accuracy may be optimistic.
