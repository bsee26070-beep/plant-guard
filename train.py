"""Train the Plant Guard CNN. Usage: python train.py <PlantVillage color folder> [epochs]"""
import sys, os, json, glob, random
import numpy as np, tensorflow as tf
from PIL import Image
from tensorflow.keras import layers as L

random.seed(42); tf.keras.utils.set_random_seed(42)
root, epochs = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20
classes = sorted(c for c in os.listdir(root) if c.startswith(("Potato", "Pepper", "Tomato")))
split = {"train": [], "val": [], "test": []}
for i, c in enumerate(classes):
    files = sorted(glob.glob(f"{root}/{c}/*")); random.shuffle(files); files = files[:700]
    a, b = int(.7 * len(files)), int(.85 * len(files))
    for name, part in zip(split, (files[:a], files[a:b], files[b:])):
        split[name] += [(f, i) for f in part]

def load(items):
    x = np.stack([np.asarray(Image.open(f).convert("RGB").resize((64, 64))) for f, _ in items])
    return x, np.array([y for _, y in items])

(xt, yt), (xv, yv), (xs, ys) = (load(split[k]) for k in split)
if os.path.exists("model.keras"):
    model = tf.keras.models.load_model("model.keras"); model.optimizer.learning_rate = 5e-4
else:
    model = tf.keras.Sequential([L.Input((64, 64, 3)), L.Rescaling(1 / 255), L.RandomFlip(), L.RandomRotation(.1)])
    for n in (32, 64, 128, 128):
        model.add(L.Conv2D(n, 3, padding="same", use_bias=False)); model.add(L.BatchNormalization(momentum=.9))
        model.add(L.ReLU()); model.add(L.MaxPooling2D())
    for layer in (L.GlobalAveragePooling2D(), L.Dropout(.3), L.Dense(len(classes), activation="softmax")):
        model.add(layer)
    model.compile(tf.keras.optimizers.Adam(2e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(xt, yt, validation_data=(xv, yv), epochs=epochs, batch_size=64, verbose=2,
          callbacks=[tf.keras.callbacks.ModelCheckpoint("model.keras", save_best_only=True),
                     tf.keras.callbacks.ReduceLROnPlateau(patience=4)])
model = tf.keras.models.load_model("model.keras")
pred = model.predict(xs, verbose=0).argmax(1)
cm = np.zeros((len(classes),) * 2, int); np.add.at(cm, (ys, pred), 1)
report = {"classes": classes, "train": len(yt), "val": len(yv), "test": len(ys),
          "accuracy": float((pred == ys).mean()), "confusion_matrix": cm.tolist(),
          "recall": {c: float(cm[i, i] / cm[i].sum()) for i, c in enumerate(classes)}}
json.dump(report, open("metrics.json", "w"), indent=1)
print("TEST ACCURACY", report["accuracy"])
os.makedirs("samples", exist_ok=True)
for i, c in enumerate(classes):
    f = next(f for (f, y), p in zip(split["test"], pred) if y == i == p)
    Image.open(f).save(f"samples/{c}.jpg")
