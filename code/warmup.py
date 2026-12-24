"""Linear learning-rate warm-up, then a constant rate.

Why: at a flat 2e-4 the 3D model sat in the base-rate solution for all ten epochs on the full
task, while the same rate memorised 100 proteins. A higher rate is needed to escape, but starting
high is what made 1e-3 fail outright in the sweeps. The warm-up gives the first few hundred
updates a gentle rate so the early, badly-scaled gradients do not throw the weights somewhere the
optimiser cannot recover from, then holds the target rate once the model is on its feet.

The schedule counts optimiser steps. Under gradient accumulation the optimiser steps once per
effective batch, so `warmup` is counted in updates of 32 proteins, not in micro-batches.
"""
import tensorflow as tf


class LinearWarmup(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, target, warmup, start_frac=0.02, name="linear_warmup"):
        super().__init__()
        self.target = float(target)
        self.warmup = int(warmup)
        self.start = float(target) * float(start_frac)
        self.name = name

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        w = tf.cast(max(self.warmup, 1), tf.float32)
        ramped = self.start + (self.target - self.start) * tf.minimum(step / w, 1.0)
        return tf.where(self.warmup > 0, ramped, tf.constant(self.target))

    def get_config(self):
        return {"target": self.target, "warmup": self.warmup,
                "start_frac": self.start / self.target if self.target else 0.0,
                "name": self.name}
