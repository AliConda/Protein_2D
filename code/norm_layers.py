"""
norm_layers.py  -  the normalisation layer shared by the 2D and the 3D model
(added 2026-12-18 for the 3D voxel control)

Why this file exists
--------------------
The 3D voxel model cannot put 32 proteins on the GPU at once, so it reaches a batch of 32 by
gradient accumulation: four micro-batches of eight, one weight update. The gradient that comes
out is the same as a batch of 32. Batch normalisation is not: it standardises each channel
using the examples in front of it, so with micro-batches of eight it normalises over eight,
while the 2D runs normalised over 32.

Group normalisation does not use the batch at all. It splits a layer's channels into groups and
standardises each group within each single example, so eight examples or thirty-two makes no
difference, and gradient accumulation becomes exactly equal to a large batch.

If group normalisation is used it must be used in BOTH models, never one. That is the whole
reason the layer lives here instead of in either training file: mf_train_nov3d.py and
train_voxel_3d.py both call make_norm(), so they cannot end up with different layers.

Keras 2.10 (this environment) has no GroupNormalization and tensorflow_addons is not installed,
so it is written out below. It works for any channels-last input - (b, h, w, c) for the 2D model
and (b, x, y, z, c) for the 3D one - which is the other reason to have one copy.
"""
import tensorflow as tf
from tensorflow.keras import layers


class GroupNormalization(layers.Layer):
    """Group normalisation (Wu & He, 2018), channels last, any number of spatial dimensions.

    Channels are split into `groups` groups. Within each example and each group, the values are
    shifted and scaled to mean 0 and variance 1 over the group's channels and all spatial
    positions, then given a learned scale (gamma) and offset (beta) per channel, exactly as
    batch normalisation does. Nothing is averaged across examples, so there is no batch
    dependence, no moving average, and training and inference behave identically.

    groups = 32 is the paper's default. If a layer has fewer than 32 channels, or a number not
    divisible by 32, the largest divisor of the channel count that is <= groups is used, so the
    same call works for the 2D model's 16-32-64-128 widths as well as 64-128-256-512.
    """

    def __init__(self, groups=32, epsilon=1e-5, **kw):
        super().__init__(**kw)
        self.groups = groups
        self.epsilon = epsilon

    def build(self, input_shape):
        c = int(input_shape[-1])
        g = min(self.groups, c)
        while c % g:
            g -= 1
        self.g = g
        self.gamma = self.add_weight("gamma", (c,), initializer="ones", trainable=True)
        self.beta = self.add_weight("beta", (c,), initializer="zeros", trainable=True)
        super().build(input_shape)

    def call(self, x):
        shape = tf.shape(x)
        c = x.shape[-1]
        spatial = len(x.shape) - 2                      # 2 for images, 3 for voxels
        # (b, ...spatial..., c) -> (b, ...spatial..., g, c // g)
        grouped = tf.reshape(x, tf.concat([shape[:-1], [self.g, c // self.g]], axis=0))
        axes = list(range(1, spatial + 1)) + [spatial + 2]   # spatial dims + the within-group axis
        mean, var = tf.nn.moments(grouped, axes=axes, keepdims=True)
        grouped = (grouped - mean) * tf.math.rsqrt(var + self.epsilon)
        x = tf.reshape(grouped, shape)
        return x * self.gamma + self.beta

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        return {**super().get_config(), "groups": self.groups, "epsilon": self.epsilon}


def make_norm(kind="batch", groups=32):
    """Returns a no-argument factory, so a model body can just write norm() wherever it had
    BatchNormalization(). kind is "batch" (unchanged behaviour) or "group"."""
    if kind == "batch":
        return lambda: layers.BatchNormalization()
    if kind == "group":
        return lambda: GroupNormalization(groups=groups)
    raise ValueError(f"normalisation must be 'batch' or 'group', not {kind!r}")
