"""One short forward+backward probe for a 3D ResNet-18 on random data.
Usage: gpu_probe_worker.py <res> <batch> [--amp]
Prints one JSON line. MEASURE ONLY - no data touched, no checkpoints written.
"""
import sys, json, time, os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

RES = int(sys.argv[1]); BATCH = int(sys.argv[2]); AMP = "--amp" in sys.argv
N_TERMS = 489          # GO molecular function; cellular component is 320 (head size barely matters)

for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)
if AMP:
    keras.mixed_precision.set_global_policy("mixed_float16")


def block3d(x, w, stride, name):
    s = x
    x = layers.Conv3D(w, 3, stride, "same", use_bias=False, name=name + "_c1")(x)
    x = layers.BatchNormalization(name=name + "_b1")(x)
    x = layers.Activation("relu", name=name + "_r1")(x)
    x = layers.Conv3D(w, 3, 1, "same", use_bias=False, name=name + "_c2")(x)
    x = layers.BatchNormalization(name=name + "_b2")(x)
    if stride != 1 or s.shape[-1] != w:
        s = layers.Conv3D(w, 1, stride, use_bias=False, name=name + "_sc")(s)
        s = layers.BatchNormalization(name=name + "_sb")(s)
    x = layers.Add(name=name + "_add")([x, s])
    return layers.Activation("relu", name=name + "_r2")(x)


def resnet18_3d(res, n_terms):
    """Same shape as the 2D branches in mf_train_nov3d.py: 7x7x7 stem + max pool,
    2 blocks per stage, widths 64-128-256-512, global average pool, sigmoid head."""
    inp = keras.Input((res, res, res, 1))
    x = layers.Conv3D(64, 7, 2, "same", use_bias=False, name="stem_c")(inp)
    x = layers.BatchNormalization(name="stem_b")(x)
    x = layers.Activation("relu", name="stem_r")(x)
    x = layers.MaxPooling3D(3, 2, "same", name="stem_p")(x)
    for i, (w, st) in enumerate(zip([64, 128, 256, 512], [1, 2, 2, 2])):
        x = block3d(x, w, st, f"s{i}a")
        x = block3d(x, w, 1, f"s{i}b")
    x = layers.GlobalAveragePooling3D(name="gap")(x)
    out = layers.Dense(n_terms, activation="sigmoid", dtype="float32", name="out")(x)
    return keras.Model(inp, out, name=f"resnet18_3d_{res}")


res = {"res": RES, "batch": BATCH, "amp": AMP}
try:
    m = resnet18_3d(RES, N_TERMS)
    res["params"] = int(m.count_params())
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    rng = np.random.default_rng(0)
    x = (rng.random((BATCH, RES, RES, RES, 1)) < 0.003).astype(np.float32)
    y = (rng.random((BATCH, N_TERMS)) < 0.02).astype(np.float32)
    m.train_on_batch(x, y)                      # warm-up / kernel autotune
    tf.config.experimental.reset_memory_stats("GPU:0")
    ts = []
    for _ in range(4):
        t = time.time(); m.train_on_batch(x, y); ts.append(time.time() - t)
    mi = tf.config.experimental.get_memory_info("GPU:0")
    res.update(ok=True, step_s=float(np.median(ts)), steps=[round(v, 4) for v in ts],
               peak_MB=mi["peak"] / 1e6, current_MB=mi["current"] / 1e6)
except Exception as e:
    res.update(ok=False, error=type(e).__name__, msg=str(e)[:200])
print("RESULT " + json.dumps(res))
