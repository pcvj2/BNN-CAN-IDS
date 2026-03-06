import os
import csv
import numpy as np
import tensorflow as tf
import larq_compute_engine as lce
import larq as lq
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
from collections import defaultdict
import matplotlib.pyplot as plt
from keras.layers import Lambda

# ----------------------------
# Configuration
# ----------------------------
dataset_dir = "./datasets/"
# Map datasets to classes: 0=Normal, 1=Fuzzy Attack, 2=RPM Spoofing, 3=Gear Spoofing
dataset_files = {
    "Fuzzy_dataset.csv": 1,
    "RPM_dataset.csv": 2,
    "gear_dataset.csv": 3
}
window_length = 48
window_step   = 10
batch_size    = 32
max_windows_per_class = 10000
train_ratio   = 0.8
epochs         = 20

# ----------------------------
# One-Hot Encoding
# ----------------------------
def encode_onehot(can_id_hex):
    can_id_hex = can_id_hex.strip().upper().zfill(3)
    bits = []
    for digit in can_id_hex[-3:]:
        d = int(digit, 16)
        onehot = [0] * 16
        onehot[d] = 1
        bits.extend(onehot)
    return bits

# ----------------------------
# Parse CSV Rows
# ----------------------------
def parse_tokens(tokens, attack_class):
    if len(tokens) < 2:
        return None
    feat = encode_onehot(tokens[1])
    if len(feat) != 48:
        return None
    label = 0 if tokens[-1].upper().strip() == 'R' else attack_class
    return feat, label

# ----------------------------
# Build windows
# ----------------------------
all_windows = []
all_labels  = []
for fname, cls in dataset_files.items():
    path = os.path.join(dataset_dir, fname)
    msgs, labs = [], []
    with open(path, newline='') as f:
        reader = csv.reader(f)
        for row in reader:
            parsed = parse_tokens(row, cls)
            if parsed:
                x, y = parsed
                msgs.append(x)
                labs.append(y)
    msgs = np.array(msgs, dtype=np.float32)
    labs = np.array(labs, dtype=np.int32)
    for i in range(0, len(msgs) - window_length + 1, window_step):
        win = msgs[i:i+window_length]
        lab = labs[i:i+window_length].max()  
        all_windows.append(win.reshape(window_length, window_length, 1))
        all_labels.append(lab)


all_windows = np.stack(all_windows)
all_labels  = np.array(all_labels)
print(f"Built {len(all_windows)} windows")

# ----------------------------
# Down-sample per class
# ----------------------------
by_class = defaultdict(list)
for img, lbl in zip(all_windows, all_labels):
    by_class[lbl].append(img)

X, y = [], []
for lbl, imgs in by_class.items():
    cnt = len(imgs)
    sel = np.random.permutation(cnt)[:max_windows_per_class] if cnt > max_windows_per_class else np.arange(cnt)
    for idx in sel:
        X.append(imgs[idx])
        y.append(lbl)
X = np.stack(X)
y = np.array(y)
print("Windows per class after down-sample:", {lbl: len(by_class[lbl]) for lbl in by_class})

# ----------------------------
# Shuffle and split
# ----------------------------
perm = np.random.permutation(len(X))
X, y = X[perm], y[perm]
split = int(train_ratio * len(X))
X_train, y_train = X[:split], y[:split]
X_val,   y_val   = X[split:], y[split:]
print(f"Train: {len(X_train)}, Val: {len(X_val)}")

# ----------------------------
# tf.data pipeline
# ----------------------------
train_ds = (tf.data.Dataset.from_tensor_slices((X_train, y_train))
            .shuffle(10000)
            .batch(batch_size)
            .cache()
            .prefetch(tf.data.AUTOTUNE))
val_ds = (tf.data.Dataset.from_tensor_slices((X_val, y_val))
          .batch(batch_size)
          .cache()
          .prefetch(tf.data.AUTOTUNE))

# ----------------------------
# Binary Neural Network using Larq with 1x1 final Conv
# ----------------------------
kwargs = dict(
    input_quantizer="ste_sign",
    kernel_quantizer="ste_sign",
    kernel_constraint="weight_clip"
)
model = tf.keras.Sequential()
model.add(tf.keras.layers.InputLayer(input_shape=(48,48,1)))
model.add(Lambda(lambda x: tf.pad(x, [[0,0],[1,1],[1,1],[0,0]], constant_values=1)))

model.add(
    lq.layers.QuantConv2D(
        48, (3,3),
        kernel_quantizer="ste_sign",
        kernel_constraint="weight_clip",
        padding='valid', strides=(2,2), use_bias=False
    )
)
model.add(tf.keras.layers.BatchNormalization(scale=False))

for filters,stride in [(96,2),(96,2),(192,2)]:
    model.add(Lambda(lambda x: tf.pad(x, [[0,0],[1,1],[1,1],[0,0]], constant_values=1)))
    model.add(
        lq.layers.QuantConv2D(
            filters,(3,3),padding='valid',strides=(stride,stride),use_bias=False,**kwargs
        )
    )
    model.add(tf.keras.layers.BatchNormalization(scale=False))

# Extra 192-channel layer
model.add(Lambda(lambda x: tf.pad(x, [[0,0],[1,1],[1,1],[0,0]], constant_values=1)))
model.add(
    lq.layers.QuantConv2D(
        192,(3,3),padding='valid',strides=(1,1),use_bias=False,**kwargs
    )
)
model.add(tf.keras.layers.BatchNormalization(scale=False))

# Flatten and final 1x1 conv to 4 classes
model.add(tf.keras.layers.Flatten())
model.add(tf.keras.layers.Reshape((1,1,-1)))
model.add(
    lq.layers.QuantConv2D(4,(1,1),use_bias=False,**kwargs)
)
model.add(tf.keras.layers.Reshape((-1,)))
model.add(tf.keras.layers.BatchNormalization(scale=False))
model.add(tf.keras.layers.Activation('softmax'))

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()


# ----------------------------
# Class weights & training
# ----------------------------
classes = np.unique(y_train)
w = compute_class_weight('balanced', classes=classes, y=y_train)
class_weights = dict(zip(classes, w))
print("Class weights:", class_weights)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs,
    class_weight=class_weights,
    callbacks=[tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5)]
)

# ----------------------------
# Evaluation
# ----------------------------
val_preds = np.argmax(model.predict(val_ds),axis=1)
cm = confusion_matrix(y_val, val_preds)
print("Confusion Matrix:\n",cm)
print(classification_report(y_val, val_preds, digits=4))

# ----------------------------
# Save model
# ----------------------------
model.save("bnn_can_ids_model.h5")
print("Saved BNN model to bnn_can_ids_model.h5")

tflite_model = lce.convert_keras_model(model)

with open("bnn_can_ids_model.tflite", "wb") as f:
    f.write(tflite_model)

print("Saved TFLite model to bnn_can_ids_model.tflite")

# ----------------------------
# Plot training curves
# ----------------------------
plt.figure()
plt.plot(history.history['accuracy'],label='Train Acc')
plt.plot(history.history['val_accuracy'],label='Val Acc')
plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend(); plt.grid(True)
plt.savefig('accuracy_plot.png')

plt.figure()
plt.plot(history.history['loss'],label='Train Loss')
plt.plot(history.history['val_loss'],label='Val Loss')
plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.grid(True)
plt.savefig('loss_plot.png')
