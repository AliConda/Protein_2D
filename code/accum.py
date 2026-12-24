"""
accum.py  -  the gradient-accumulation step shared by the 2D and the 3D model
(added 2026-12-18 for the 3D voxel control)

Only about 10 of the 3D voxel grids fit in 16 GB of GPU memory, so the 2D runs' batch of 32 is
reached by running four micro-batches of eight and updating the weights once, on the sum of
their gradients. That is the same gradient as one batch of 32.

The 2D model does not need this - 32 maps fit easily - but if the 3D model is run this way and
the 2D model is not, the two differ in how many examples batch normalisation sees (eight
against 32), which is a difference in the comparison that has nothing to do with 2D against 3D.
So both files import this one function, and mf_train_nov3d.py takes the same --micro flag.
Either both models accumulate or neither does.

No accumulation is needed if group normalisation is used (see norm_layers.py), because group
normalisation ignores the batch entirely - but accumulation is still what lets the 3D model
reach an effective batch of 32 at all.
"""
import tensorflow as tf


def make_accum_step(model, optimizer, loss_fn, accum):
    """Returns step(x, y, first, last) -> loss.

    Call it once per micro-batch with first = True on the first micro-batch of a window and
    last = True on the last. Gradients are summed into dedicated variables and, on the last
    micro-batch, averaged over `accum` and handed to the optimiser as a single update.

    With accum = 1 this is an ordinary step, so the same code path serves both models.
    """
    variables = model.trainable_variables
    acc = [tf.Variable(tf.zeros_like(v), trainable=False, name=f"accum_{i}")
           for i, v in enumerate(variables)]
    inv = 1.0 / float(accum)

    # Mixed precision: gradients are computed in float16, where a value below about 6e-8 becomes
    # exactly zero. The cure is to multiply the loss by a large number before differentiating and
    # divide the gradients by the same number afterwards, which TensorFlow manages adaptively
    # through LossScaleOptimizer. It only does so if get_scaled_loss and get_unscaled_gradients
    # are actually called - passing it the raw loss and raw gradients silently skips the scaling
    # and TensorFlow warns that quality will suffer. Each micro-batch is therefore scaled before
    # differentiation and unscaled before it is added to the running total, so what accumulates
    # is always a true, unscaled gradient.
    scaled = isinstance(optimizer, tf.keras.mixed_precision.LossScaleOptimizer)
    # Global norm of the gradient that is actually applied, recorded as a side effect of
    # the step itself. Measuring it with a second tape would double the peak memory and
    # can exhaust the card on the 3D model, so we read it from the accumulator instead.
    norm_var = tf.Variable(0.0, trainable=False, name='applied_grad_norm')

    # Adam's own state (the two moving averages per weight) is created the first time
    # apply_gradients runs. Inside a tf.function that first time is the LAST micro-batch, which
    # is not the function's first call, and TensorFlow refuses to create variables there
    # ("Creating variables on a non-first call to a function decorated with tf.function").
    # So the state is created here, eagerly, before anything is traced.
    (optimizer.inner_optimizer if scaled else optimizer)._create_all_weights(variables)

    # first and last stay python booleans, so TensorFlow traces one small graph per combination
    # (accumulate only / accumulate and update) instead of carrying both branches every step.
    @tf.function(reduce_retracing=True)
    def step(x, y, first, last):
        with tf.GradientTape() as tape:
            p = model(x, training=True)
            loss = tf.reduce_mean(loss_fn(y, p))
            grad_target = optimizer.get_scaled_loss(loss) if scaled else loss
        grads = tape.gradient(grad_target, variables)
        if scaled:
            grads = optimizer.get_unscaled_gradients(grads)
        for a, g in zip(acc, grads):
            if g is not None:
                a.assign(g if first else a + g)
        if last:
            applied = [a * inv for a in acc]
            norm_var.assign(tf.linalg.global_norm([tf.cast(g, tf.float32) for g in applied]))
            optimizer.apply_gradients(zip(applied, variables))
        return loss

    def call(x, y, first=True, last=True):
        return step(x, y, bool(first), bool(last))

    call.applied_grad_norm = norm_var
    call.accumulators = acc

    return call
