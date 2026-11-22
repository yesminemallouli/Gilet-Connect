"""Auto-encodeur 1D léger pour le débruitage de l'ECG (axe 2) : modèle, entraînement, INT8, inférence."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

WIN = 256        # fenêtre : 1 s à 256 Hz
STRIDE = 128     # recouvrement de 50 % : une inférence toutes les 0,5 s
SCALE = 3.0      # mV, mise à l'échelle fixe (pas de normalisation par fenêtre : on garde les amplitudes)


def build_model():
    """Encodeur (3 convolutions stridées) + décodeur (3 suréchantillonnages + convolutions). 3 185 paramètres."""
    inp = keras.Input((WIN, 1))
    x = layers.Conv1D(8, 7, strides=2, padding="same", activation="relu")(inp)    # 128 x 8
    x = layers.Conv1D(16, 5, strides=2, padding="same", activation="relu")(x)     # 64 x 16
    x = layers.Conv1D(8, 5, strides=2, padding="same", activation="relu")(x)      # 32 x 8 (goulot)
    x = layers.UpSampling1D(2)(x)
    x = layers.Conv1D(16, 5, padding="same", activation="relu")(x)                # 64 x 16
    x = layers.UpSampling1D(2)(x)
    x = layers.Conv1D(8, 5, padding="same", activation="relu")(x)                 # 128 x 8
    x = layers.UpSampling1D(2)(x)
    x = layers.Conv1D(8, 7, padding="same", activation="relu")(x)                 # 256 x 8
    out = layers.Conv1D(1, 7, padding="same")(x)                                  # 256 x 1
    return keras.Model(inp, out, name="ae_ecg")


def model_cost(model):
    """Paramètres, MAC par fenêtre et pic de mémoire d'activations (octets en INT8)."""
    macs, peak = 0, 0
    for l in model.layers:
        if isinstance(l, layers.InputLayer):
            continue
        in_el = int(np.prod(l.input.shape[1:]))
        out_el = int(np.prod(l.output.shape[1:]))
        peak = max(peak, in_el + out_el)
        if isinstance(l, layers.Conv1D):
            macs += l.output.shape[1] * l.filters * l.kernel_size[0] * l.input.shape[-1]
    return {"params": int(model.count_params()), "macs": int(macs), "peak_act_bytes": int(peak)}


def make_windows(x, stride=STRIDE):
    starts = list(range(0, len(x) - WIN + 1, stride))
    return np.stack([x[s:s + WIN] for s in starts]), starts


def overlap_add(preds, starts, n):
    """Reconstruction par recouvrement-addition avec pondération triangulaire."""
    out, wsum = np.zeros(n), np.zeros(n)
    tri = np.bartlett(WIN) + 1e-3
    for p, s in zip(preds, starts):
        out[s:s + WIN] += p * tri
        wsum[s:s + WIN] += tri
    wsum[wsum == 0] = 1.0
    return out / wsum


def train(model, x_tr, y_tr, x_va, y_va, epochs=30, batch=128, verbose=0):
    """Entraînement MSE (ECG bruité filtré -> ECG propre filtré)."""
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    cb = [keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True),
          keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5)]
    return model.fit(x_tr[..., None] / SCALE, y_tr[..., None] / SCALE,
                     validation_data=(x_va[..., None] / SCALE, y_va[..., None] / SCALE),
                     epochs=epochs, batch_size=batch, callbacks=cb, verbose=verbose)


class FloatDenoiser:
    def __init__(self, model):
        self.model = model

    def denoise(self, x):
        w, st = make_windows(x)
        p = self.model.predict(w[..., None] / SCALE, batch_size=256, verbose=0)[..., 0] * SCALE
        return overlap_add(p, st, len(x))


def to_tflite_int8(model, rep_windows):
    """Quantification post-entraînement INT8 (poids et activations) avec jeu de calibration."""
    def rep():
        for w in rep_windows[:300]:
            yield [(w.reshape(1, WIN, 1) / SCALE).astype(np.float32)]
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


class Int8Denoiser:
    """Inférence avec l'interpréteur TFLite sur le modèle INT8 (équivalent du firmware)."""

    def __init__(self, tflite_bytes):
        self.it = tf.lite.Interpreter(model_content=tflite_bytes)
        self.it.allocate_tensors()
        self.i = self.it.get_input_details()[0]
        self.o = self.it.get_output_details()[0]
        self.si, self.zi = self.i["quantization"]
        self.so, self.zo = self.o["quantization"]

    def denoise(self, x):
        w, st = make_windows(x)
        preds = []
        for win in w:
            q = np.clip(np.round(win / SCALE / self.si + self.zi), -128, 127).astype(np.int8)
            self.it.set_tensor(self.i["index"], q.reshape(1, WIN, 1))
            self.it.invoke()
            y = self.it.get_tensor(self.o["index"]).reshape(WIN).astype(np.float32)
            preds.append((y - self.zo) * self.so * SCALE)
        return overlap_add(preds, st, len(x))


def export_c_header(tflite_bytes, path, name="g_ae_model"):
    """Écrit le modèle INT8 sous forme de tableau C pour TensorFlow Lite Micro."""
    with open(path, "w") as f:
        f.write(f"// Modèle auto-encodeur INT8 ({len(tflite_bytes)} octets), généré par run_axe2.py\n")
        f.write(f"alignas(16) const unsigned char {name}[] = {{\n")
        for i in range(0, len(tflite_bytes), 12):
            f.write("  " + ", ".join(f"0x{b:02x}" for b in tflite_bytes[i:i + 12]) + ",\n")
        f.write(f"}};\nconst unsigned int {name}_len = {len(tflite_bytes)};\n")
