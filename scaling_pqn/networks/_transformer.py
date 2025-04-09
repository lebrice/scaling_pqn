"""TODO: This transformer is from the Seqax repo. It isn't yet adapted for RL."""

import math
from dataclasses import dataclass
from functools import partial
from typing import Any

import chex
import einops
import jax
import jax.numpy as jnp
from jax import lax
from jax.tree_util import tree_leaves
from typeguard import typechecked

import shardlib.shardops as shardops
import shardlib.shardtypes as shardtypes
from shardlib.shardtypes import (
    bf16,
    bool_,
    f32,
    make_shardings,
    pytree_dataclass,
    u32,
)


@dataclass(frozen=True)
class TokenBatchParams:
    """The shape of a token batch."""

    len: int
    batch: int


@pytree_dataclass
class TokenBatch:
    """A batch of tokens, which are typically the input to training."""

    targets: u32["batch/d len"]
    is_seq_start: bool_["batch/d len"]


@dataclass(frozen=True)
class Hparams:
    d_model: int
    n_q_per_kv: int
    n_kv: int
    d_head: int
    layers: int
    vocab: int
    d_ff: int
    rope_max_timescale: int


@pytree_dataclass
class TransformerLayer:
    ln1: f32[" d_model/t/d"]
    ln2: f32[" d_model/t/d"]
    w_q: f32["d_model/d n_q_per_kv n_kv/t d_head"]
    w_kv: f32["2 d_model/d n_kv/t d_head"]
    w_o: f32["d_model/d n_q_per_kv n_kv/t d_head"]
    w_gate: f32["d_model/d d_ff/t"]
    w_up: f32["d_model/d d_ff/t"]
    w_down: f32["d_model/d d_ff/t"]


# Transformer = Array["layers", TransformerLayer]


@pytree_dataclass
class Transformer(TransformerLayer):
    ln1: f32["layers d_model/t/d"]
    ln2: f32["layers d_model/t/d"]
    w_q: f32["layers d_model/d n_q_per_kv n_kv/t d_head"]
    w_kv: f32["layers 2 d_model/d n_kv/t d_head"]
    w_o: f32["layers d_model/d n_q_per_kv n_kv/t d_head"]
    w_gate: f32["layers d_model/d d_ff/t"]
    w_up: f32["layers d_model/d d_ff/t"]
    w_down: f32["layers d_model/d d_ff/t"]


@pytree_dataclass
class Model:
    embed: f32["vocab/t d_model/d"]
    unembed: f32["vocab/t d_model/d"]
    transformer: Transformer
    final_layer_norm: f32[" d_model/d/t"]

    @staticmethod
    @typechecked
    def init(h: Hparams, rng: chex.PRNGKey) -> "Model":
        embed = jax.random.normal(
            fold_in_str(rng, "embed"), (h.vocab, h.d_model), dtype=jnp.float32
        )
        # https://github.com/google/jax/issues/20390 for ones_like with sharding.
        ln1 = jnp.ones((h.layers, h.d_model), dtype=jnp.float32)
        ln2 = jnp.ones((h.layers, h.d_model), dtype=jnp.float32)
        final_layer_norm = jnp.ones((h.d_model,), dtype=jnp.float32)

        # All of wi/wq/wo/wo/w_kv use truncated_normal initializers with 'fan_in' scaling,
        # i.e. variance set to 1.0/fan_in.
        # The constant is stddev of standard normal truncated to (-2, 2)
        truncated_normal_stddev = 0.87962566103423978

        # scale for tensors with d_model fan_in and truncated normal truncated to (-2, 2)
        d_model_scale = 1 / (math.sqrt(h.d_model) * truncated_normal_stddev)

        w_kv_scale = d_model_scale
        w_q_scale = d_model_scale / math.sqrt(h.d_head)
        total_head_dim = h.n_q_per_kv * h.n_kv * h.d_head
        w_o_scale = 1 / (math.sqrt(total_head_dim) * truncated_normal_stddev)
        w_up_scale = d_model_scale
        w_down_scale = 1 / (math.sqrt(h.d_ff) * truncated_normal_stddev)
        unembed_scale = d_model_scale

        w_kv_shape = (h.layers, 2, h.d_model, h.n_kv, h.d_head)
        w_kv = w_kv_scale * jax.random.truncated_normal(
            fold_in_str(rng, "w_kv"), -2, 2, w_kv_shape, dtype=jnp.float32
        )
        w_q_shape = (h.layers, h.d_model, h.n_q_per_kv, h.n_kv, h.d_head)
        w_q = w_q_scale * jax.random.truncated_normal(
            fold_in_str(rng, "w_q"), -2, 2, w_q_shape, dtype=jnp.float32
        )
        w_kv_shape = (h.layers, 2, h.d_model, h.n_kv, h.d_head)
        w_kv = w_kv_scale * jax.random.truncated_normal(
            fold_in_str(rng, "w_kv"), -2, 2, w_kv_shape, dtype=jnp.float32
        )
        w_o_shape = w_q_shape
        w_o = w_o_scale * jax.random.truncated_normal(
            fold_in_str(rng, "w_o"), -2, 2, w_o_shape, dtype=jnp.float32
        )

        ff_shape = (h.layers, h.d_model, h.d_ff)
        w_gate = w_up_scale * jax.random.truncated_normal(
            fold_in_str(rng, "w_gate"), -2, 2, ff_shape, dtype=jnp.float32
        )
        w_up = w_up_scale * jax.random.truncated_normal(
            fold_in_str(rng, "w_up"), -2, 2, ff_shape, dtype=jnp.float32
        )
        w_down = w_down_scale * jax.random.truncated_normal(
            fold_in_str(rng, "w_down"), -2, 2, ff_shape, dtype=jnp.float32
        )

        unembed = unembed_scale * jax.random.truncated_normal(
            fold_in_str(rng, "unembed"), -2, 2, (h.vocab, h.d_model), dtype=jnp.float32
        )
        arrays = Model(
            embed=embed,
            unembed=unembed,
            transformer=Transformer(
                ln1=ln1,
                ln2=ln2,
                w_q=w_q,
                w_kv=w_kv,
                w_o=w_o,
                w_gate=w_gate,
                w_up=w_up,
                w_down=w_down,
            ),
            final_layer_norm=final_layer_norm,
        )
        shardings = make_shardings(Model)
        sharded = jax.tree.map(lax.with_sharding_constraint, arrays, shardings)
        assert isinstance(sharded, Model)
        return sharded

    @typechecked
    def forward_pass(
        self, h: Hparams, ids: u32[b"B/d L"], is_seq_start: bool_[b"B/d L"]
    ) -> f32[b"B/d L V/t"]:
        ##### Initial embedding lookup.
        embed = shardops.all_gather("V/t M/d -> V/t M", jnp.bfloat16(self.embed))
        x = shardops.index_unreduced("[V/t] M, B/d L -> B/d L M", embed, ids)
        x = shardops.psum_scatter("B/d L M -> B/d L M/t", x)

        L = ids.shape[1]
        segment_ids = jnp.cumsum(is_seq_start, axis=1)
        segment_mask: bool_[b"B/d L L"] = (
            segment_ids[:, :, jnp.newaxis] == segment_ids[:, jnp.newaxis, :]
        )
        # add axes for q_per_k, num_kv_heads dimensions
        segment_mask: bool_[b"B/d L L 1 1"] = segment_mask[..., jnp.newaxis, jnp.newaxis]
        causal_mask: bool_[b"1 L L 1 1"] = jnp.tril(jnp.ones((L, L), dtype=jnp.bool_), 0)[
            jnp.newaxis, ..., jnp.newaxis, jnp.newaxis
        ]  # type: ignore
        causal_mask: bool_[b"B/d L L 1 1"] = jnp.logical_and(segment_mask, causal_mask)

        rope_table = RopeTable.create(L, h)

        ##### Transformer blocks.
        @explicit_activation_checkpointing
        @typechecked
        def loop_body(
            x: bf16[b"B/d L M/t"], layer_weights: TransformerLayer
        ) -> tuple[bf16[b"B/d L M/t"], tuple[()]]:
            # Pre-attention RMSNorm
            ln1 = shardops.all_gather("M/t/d -> M", jnp.float32(layer_weights.ln1))
            gx = shardops.all_gather("B/d L M/t -> B/d L M", x)
            nx = jnp.bfloat16(rms_norm(gx) * ln1)

            # Attention, using Grouped Query Attention and RoPE position embeddings.
            w_q = shardops.all_gather("M/d Q K/t D -> M Q K/t D", jnp.bfloat16(layer_weights.w_q))
            q = save_for_backward(
                shardops.einsum_unreduced("B/d L M, M Q K/t D -> B/d L Q K/t D", nx, w_q)
            )
            q = rope_table.apply("L D -> 1 L 1 1 D", q)
            w_kv = shardops.all_gather(
                "2 M/d K/t D -> 2 M K/t D", jnp.bfloat16(layer_weights.w_kv)
            )
            k, v = shardops.einsum_unreduced("B/d L M, k_v M K/t D -> k_v B/d L K/t D", nx, w_kv)
            k = save_for_backward(k)
            v = save_for_backward(v)
            k = rope_table.apply("L d -> 1 L 1 d", k)
            logits = shardops.einsum_unreduced(
                "B/d Qlen Q K/t D, B/d Klen K/t D -> B/d Qlen Klen Q K/t",
                q,
                k,
                preferred_element_type=jnp.float32,
            )
            # NOTE: Can be replaced with `jax.nn.softmax(logits, axis=2, where=causal_mask)`
            logits = jnp.where(causal_mask, logits, -1e10)
            probs = jnp.bfloat16(jax.nn.softmax(logits, axis=2))
            attn_out = shardops.einsum_unreduced(
                "B/d Qlen Klen Q K/t, B/d Klen K/t D -> B/d Qlen Q K/t D", probs, v
            )
            w_o = shardops.all_gather("M/d Q K/t D -> M Q K/t D", jnp.bfloat16(layer_weights.w_o))
            attn_out = shardops.einsum_unreduced(
                "B/d Qlen Q K/t D, M Q K/t D -> B/d Qlen M", attn_out, w_o
            )
            attn_out = shardops.psum_scatter("B/d Qlen M -> B/d Qlen M/t", attn_out)
            x = save_for_backward(x + attn_out)

            # Pre-FFN RMSNorm
            ln2 = save_for_backward(
                shardops.all_gather("M/t/d -> M", jnp.float32(layer_weights.ln2))
            )
            gx = shardops.all_gather("B/d L M/t -> B/d L M", x)
            nx = jnp.bfloat16(rms_norm(gx) * ln2)

            # FFN, using SwiGLU
            w_gate = shardops.all_gather("M/d F/t -> M F/t", jnp.bfloat16(layer_weights.w_gate))
            gate_proj = save_for_backward(
                shardops.einsum_unreduced("B/d L M, M F/t -> B/d L F/t", nx, w_gate)
            )
            w_up = shardops.all_gather("M/d F/t -> M F/t", jnp.bfloat16(layer_weights.w_up))
            up_proj = save_for_backward(
                shardops.einsum_unreduced("B/d L M, M F/t -> B/d L F/t", nx, w_up)
            )
            y = jax.nn.swish(gate_proj) * up_proj
            w_down = shardops.all_gather("M/d F/t -> M F/t", jnp.bfloat16(layer_weights.w_down))
            ffn_out = shardops.einsum_unreduced("B/d L F/t, M F/t -> B/d L M", y, w_down)
            ffn_out = shardops.psum_scatter("B/d L M -> B/d L M/t", ffn_out)

            return jnp.bfloat16(x + ffn_out), ()

        x, () = jax.lax.scan(loop_body, jnp.bfloat16(x), self.transformer)

        ##### Final layernorm and output projection.
        x = shardops.all_gather("B/d L M/t -> B/d L M", x)
        ln = shardops.all_gather("M/t/d -> M", jnp.float32(self.final_layer_norm))
        x = jnp.bfloat16(rms_norm(x) * ln)
        unembed = shardops.all_gather("V/t M/d -> V/t M", jnp.bfloat16(self.unembed))
        logits = shardops.einsum_unreduced(
            "B/d L M, V/t M -> B/d L V/t",
            x,
            unembed,
            preferred_element_type=jnp.float32,
        )

        return logits

    @typechecked
    def loss(self, h: Hparams, batch: TokenBatch) -> f32[b""]:
        # Given sequence-packed targets:
        #   [[1, 2], [3, 4, 5], [6, 7, 8, 9]]
        # we want inputs:
        #   [[0, 1], [0, 3, 4], [0, 6, 7, 8]]
        # which we get by shifting the targets right by 1 and
        # masking sequence-start tokens to 0.
        inputs = jnp.pad(batch.targets[:, :-1], pad_width=((0, 0), (1, 0)))
        is_seq_start: bool_[b"batch/d len"] = batch.is_seq_start
        inputs: u32[b"batch/d len"] = jnp.where(is_seq_start, 0, inputs)

        logits: f32[b"batch/d len V/t"] = self.forward_pass(h, inputs, is_seq_start)
        max_logits: f32[b"batch/d len 1"] = lax.pmax(
            jnp.max(lax.stop_gradient(logits), axis=-1, keepdims=True), "t"
        )
        logits = logits - max_logits
        sum_logits = lax.psum(jnp.sum(jnp.exp(logits), axis=-1, keepdims=True), "t")
        logsumexp = jnp.log(sum_logits)
        logprobs: f32[b"batch/d len V/t"] = logits - logsumexp
        logprobs_at_targets = shardops.index_unreduced(
            "batch/d len [V/t], batch/d len -> batch/d len", logprobs, batch.targets
        )
        logprobs_at_targets = shardops.psum_scatter(
            "batch/d len -> batch/d len/t", logprobs_at_targets
        )
        tokens_in_global_batch = logprobs_at_targets.size * jax.lax.psum(1, ("d", "t"))
        return -jnp.sum(logprobs_at_targets) / jnp.float32(tokens_in_global_batch)


@pytree_dataclass
class RopeTable:
    sin: f32["len d_head2"]
    cos: f32["len d_head2"]

    @staticmethod
    def create(max_len: int, hparams: Hparams) -> "RopeTable":
        rope_max_timescale = hparams.rope_max_timescale
        d_head = hparams.d_head
        d = d_head // 2
        # endpoint=False is equivalent to what MaxText does. endpoint=True would be more natural, though.
        timescale = jnp.logspace(0, jnp.log10(jnp.float32(rope_max_timescale)), d, endpoint=False)
        position = jnp.arange(max_len, dtype=jnp.int32)
        sinusoid_inp = jnp.float32(position[:, jnp.newaxis]) / timescale[jnp.newaxis, :]
        sin = jnp.sin(sinusoid_inp)
        cos = jnp.cos(sinusoid_inp)
        return RopeTable(sin=sin, cos=cos)

    def apply(self, rearrange_spec, x):
        x1, x2 = jnp.split(x, 2, axis=-1)
        sin = einops.rearrange(self.sin, rearrange_spec)
        cos = einops.rearrange(self.cos, rearrange_spec)
        r1 = x1 * cos - x2 * sin
        r2 = x2 * cos + x1 * sin
        return jnp.append(r1, r2, axis=-1)


@typechecked
def rms_norm(x: bf16[b"batch/d len M"]) -> bf16[b"batch/d len M"]:
    mean2 = save_for_backward(jnp.mean(jax.lax.square(jnp.float32(x)), axis=-1, keepdims=True))
    return jnp.bfloat16(x * jax.lax.rsqrt(mean2 + 1e-6))


@pytree_dataclass
class Metrics:
    loss: f32[b""]
    learning_rate: f32[b""]
    grad_norm: f32[b""]
    raw_grad_norm: f32[b""]


@dataclass(frozen=True)
class TrainingHparams:
    adam_b1: float
    adam_b2: float
    adam_eps: float
    adam_eps_root: float
    weight_decay: float
    warmup_steps: int
    steps: int
    steps_for_lr: int
    cosine_learning_rate_final_fraction: float
    learning_rate: float
    tokens: TokenBatchParams
    seed: int
    queue: str | None = None


@pytree_dataclass
class State:
    weights: Model
    adam_mu: Model
    adam_nu: Model

    @staticmethod
    def init(hparams: Hparams, rng: PRNGKey) -> "State":
        weights = Model.init(hparams, rng)
        adam_mu = jax.tree.map(lambda p: p * 0.0, weights)
        adam_nu = jax.tree.map(lambda p: p * 0.0, weights)
        return State(weights=weights, adam_mu=adam_mu, adam_nu=adam_nu)


@partial(jax.jit, static_argnums=(2, 3), donate_argnums=(0,))
def training_step(
    state: State,
    step: u32[b""],
    h: Hparams,
    hparams: TrainingHparams,
    batch: TokenBatch,
) -> tuple[Any, Metrics]:
    # check_rep=False for https://github.com/google/jax/issues/20335
    @partial(shardtypes.typed_shard_map, check_rep=False)
    def sharded_step(state: State, step: u32[b""], batch: TokenBatch) -> tuple[State, Metrics]:
        # TODO: Very ugly.
        loss, grad = jax.value_and_grad(lambda weights: weights.loss(h, batch))(state.weights)
        # Gradients have already been reduced across chips because the gradient of the weight `all_gather`
        # is weight-gradient `psum_scatter`. Loss, on the other hand, hasn't been reduced across chips: if we
        # did that inside the autodiff, we'd be double-reducing the loss, effectively multiplying it by the
        # amount of data parallelism.
        #
        # So we reduce the loss across chips _outside_ the autodiff.
        loss = jax.lax.psum(loss, ("d", "t"))

        # Other than global-norm of gradients, no other communication is needed during the weight update,
        # because weights and grads are already fully sharded, as checked below.

        # Calculate learning rate from step number.
        # We use linear warmup then cosine decay. See https://arxiv.org/pdf/2307.09288.pdf section 2.2
        warmup_lr = (jnp.float32(step) / jnp.float32(hparams.warmup_steps)) * hparams.learning_rate
        cosine = jnp.cos(
            jnp.pi
            * (
                jnp.float32(step - hparams.warmup_steps)
                / jnp.float32(hparams.steps_for_lr - hparams.warmup_steps)
            )
        )
        cosine_lr = hparams.learning_rate * (
            hparams.cosine_learning_rate_final_fraction
            + (1 - hparams.cosine_learning_rate_final_fraction) * (cosine * 0.5 + 0.5)
        )
        lr = jnp.where(step < hparams.warmup_steps, warmup_lr, cosine_lr)

        # AdamW optimizer with global gradient clipping.
        grad_leaves, grad_treedef = jax.tree_util.tree_flatten(grad)
        global_norm_square = jnp.float32(0.0)
        for g in grad_leaves:
            assert g.dtype == jnp.float32
            global_norm_square += jnp.sum(jax.lax.square(g))
        global_norm_square = jax.lax.psum(global_norm_square, ("d", "t"))
        global_norm = jnp.sqrt(global_norm_square)
        rescale = jnp.minimum(1.0, 1.0 / global_norm)

        new_ps = []
        new_mus = []
        new_nus = []
        for p, g, mu, nu, spec in zip(
            tree_leaves(state.weights),
            grad_leaves,
            tree_leaves(state.adam_mu),
            tree_leaves(state.adam_nu),
            tree_leaves(shardtypes.make_partition_specs(State)),
        ):
            assert shardtypes.is_fully_sharded(spec), (
                "Weight update is only correctly scaled for fully sharded weights."
            )
            # Gradient clipping
            g = g * rescale
            # Adam scaling
            mu = (1 - hparams.adam_b1) * g + hparams.adam_b1 * mu
            nu = (1 - hparams.adam_b2) * jax.lax.square(g) + hparams.adam_b2 * nu
            # We need step numbers to start at 1, not 0. Otherwise the bias correction produces NaN.
            completed_steps = step + 1
            mu_hat = mu / (1 - jnp.float32(hparams.adam_b1) ** completed_steps)
            nu_hat = nu / (1 - jnp.float32(hparams.adam_b2) ** completed_steps)
            g = mu_hat / (jnp.sqrt(nu_hat + hparams.adam_eps_root) + hparams.adam_eps)
            # Weight decay
            g += hparams.weight_decay * p
            # Learning rate
            g *= lr

            # Apply update
            new_ps.append(p - g)
            new_mus.append(mu)
            new_nus.append(nu)

        new_state = State(
            weights=jax.tree_util.tree_unflatten(grad_treedef, new_ps),
            adam_mu=jax.tree_util.tree_unflatten(grad_treedef, new_mus),
            adam_nu=jax.tree_util.tree_unflatten(grad_treedef, new_nus),
        )
        metrics = Metrics(
            loss=loss,
            learning_rate=lr,
            grad_norm=global_norm * rescale,
            raw_grad_norm=global_norm,
        )
        return new_state, metrics

    return sharded_step(state, step, batch)


"""Extra utilities for JAX and Python."""

import hashlib
from dataclasses import fields, is_dataclass
from typing import Union, get_args

import jax
import jax.ad_checkpoint
import omegaconf


def fold_in_str(key: jax.Array, string: str) -> jax.Array:
    """Returns a PRNG key derived from an initial PRNG key and a string input.

    Args:
      key: The initial PRNG key.
      string: The string input (e.g., 'pretrain', 'query', etc.).

    Returns:
      A PRNG key derived from the initial PRNG key and the string input.
    """
    return jax.random.fold_in(key, int(hashlib.md5(string.encode()).hexdigest()[:8], base=16))


def _convert(value, target_type):
    if value is None and target_type is not type(None):
        raise ValueError(f"Cannot convert None to {target_type}")
    elif value is None and target_type is type(None):
        return None
    elif is_dataclass(target_type):
        return make_dataclass_from_dict(target_type, value)
    else:
        return target_type(value)


def _handle_union(name, field_value, union_types):
    for type_option in union_types:
        try:
            return _convert(field_value, type_option)
        except (TypeError, ValueError, AssertionError):
            continue
    raise ValueError(f"could not convert Union type {name} to any of {union_types}.")


def make_dataclass_from_dict[D](cls: type[D], data: dict | omegaconf.DictConfig) -> D:
    """Recursively instantiate a dataclass from a dictionary."""
    if data is None:
        raise ValueError(f"Expected a {cls.__name__}, got None instead.")
    field_data = {}
    for field in fields(cls):
        field_value = data.get(field.name)
        if hasattr(field.type, "__origin__") and field.type.__origin__ is Union:
            field_data[field.name] = _handle_union(field.name, field_value, get_args(field.type))
        else:
            try:
                field_data[field.name] = _convert(field_value, field.type)
            except (TypeError, ValueError, AssertionError) as err:
                raise ValueError(
                    f"Expected {field.type} for {cls.__name__}.{field.name}, got {type(field_value)} instead."
                ) from err
    return cls(**field_data)


def explicit_activation_checkpointing(f):
    """Annotates a function f to be used with save_for_backward().

    Example:

    ```
    @explicit_activation_checkpointing
    def foo(W1, W2, W3, x):
      x = jax.nn.relu(save_for_backward(W1 @ x))
      x = jax.nn.relu(save_for_backward(W2 @ x))
      x = W3 @ x
    ```

    This causes the pre-ReLU activations to be saved for the backwards pass.
    """
    # We save everything that is named.
    return jax.ad_checkpoint.checkpoint(
        f, policy=jax.checkpoint_policies.save_any_names_but_these()
    )


def save_for_backward[T: jax.Array](x: T) -> T:
    """Saves a value for the backwards pass in a function annotated with explicit_activation_checkpointing()."""
    # The actual name isn't important, just the fact that it _is_ named, so that
    # the save_any_names_but_these() policy causes it to be saved.
    return jax.ad_checkpoint.checkpoint_name(x, name="seqax_save_for_backward")
