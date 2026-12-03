# Copyright 2026 The kauldron Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Partial checkpoint utils."""

from __future__ import annotations

import abc
from collections.abc import MutableMapping
import dataclasses
import functools
import typing
from typing import Any, Iterable, Self, TypeVar

from absl import logging
from etils import epath
from etils import epy
import flax
import jax
from kauldron import kontext
from kauldron.checkpoints import checkpoint_items
from kauldron.checkpoints import checkpointer
from kauldron.utils import from_xid
import orbax.checkpoint as ocp

with epy.lazy_imports():
  from orbax.checkpoint.experimental.model_surgery import standard_checkpoint_handler  # pylint: disable=g-import-not-at-top

_StrDict = MutableMapping[str, str]
FrozenDict = dict if typing.TYPE_CHECKING else flax.core.FrozenDict
_T = TypeVar('_T')


class InitTransform(abc.ABC):
  """Abstract class for partial checkpoint loaders.

  During state initialization, order is as follow:

  1. Initialize the model params (`model.init()`)
  2. Apply the `init_transform.transform()` to the state
  3. Initialize the optimizer
  4. Apply the `init_transform.transform_after_optimizer()` to the state

  This order allows:

  * To have the optimizer depend on the pre-trained values (e.g. when using
    optax `decay_to_init` and `ema_weight_wrapper` transforms).
  * To restore the optimizer state from a pre-trained checkpoint.
  """

  @abc.abstractmethod
  def transform(self, state: _T) -> _T:
    """Transform the state by updating it with pre-trained values.

    Notes:

    * `transform` functions can modify the `state` values but should NOT
      modify its structure, shape or dtypes.
    * `transform` should correctly propagate the sharding information from the
      given state.

    Args:
      state: The `state` object to transform

    Returns:
      The updated `state`
    """
    raise NotImplementedError

  def transform_after_optimizer(self, state: _T) -> _T:
    """Transformation applied after the optimizer has been restored.

    The `transform` method is called before the optimizer has been restored.
    This allows the optimizer to depend on the pre-trained values (e.g. when
    using optax `decay_to_init` and `ema_weight_wrapper` transforms).

    However sometimes, optimizer state also need to be restored from a
    pre-trained checkpoint. This can be done by this method.

    Args:
      state: The `state` object to transform

    Returns:
      The updated `state`
    """
    # No-op by default.
    return state


class NoopTransform(InitTransform):
  """`init_transform` that does nothing."""

  def transform(self, state):
    return state


class MultiTransform(InitTransform):
  """Transform which applies multiple transformations sequentially."""

  def __init__(self, **transforms: InitTransform):
    self._transforms = transforms

  def transform(self, state):
    for k, tr in self._transforms.items():
      try:
        state = tr.transform(state)
      except Exception as e:  # pylint: disable=broad-exception-caught
        epy.reraise(e, prefix=f'init_transform {k!r} failed: ')
    return state

  def transform_after_optimizer(self, state: _T) -> _T:
    for k, tr in self._transforms.items():
      try:
        state = tr.transform_after_optimizer(state)
      except Exception as e:  # pylint: disable=broad-exception-caught
        epy.reraise(e, prefix=f'init_transform {k!r} failed: ')
    return state


@dataclasses.dataclass(frozen=True, kw_only=True)
class PartialKauldronLoader(epy.ContextManager, InitTransform):
  """Partial loader for Kauldron checkpoints.

  Allow to use pretrained weights from another Kauldron checkpoint.

  Usage:

  ```python
  cfg.init_transform = kd.ckpts.PartialKauldronLoader(
      workdir='/path/to/original/work_unit/',
      new_to_old={  # Mapping params
          # '<new_path>':            '<source_path>'
          'params.decoder.layers_0': 'params.encoder',
      },
  )

  trainer = konfig.resolve(cfg)

  # When initializing the weights, the `init_transform` is applied
  init_state = trainer.init_state()

  # `init_state.params['decoder']['layers_0']` now contain the previous encoder
  # weights
  ```

  Attributes:
    workdir: The work directory from which the checkpoint should be loaded ( can
      be created from `kd.ckpts.workdir_from_xid`).
    new_to_old: Mapping the pytree to copy to the new state from the original
      checkpoint. By default, copy all model `params` and `collections`
    step: Which step to load (default to last one)
    ignore_model_keys: Glob patterns for keys not found in the checkpoint that
      should be ignored.
    ignore_restored_keys: Glob patterns for extra keys in restored checkpoint to
      ignore.
    lightweight_initialize: If True, the checkpoint manager will skip
      loading metadata which saves time when initializing but will cause
      problems with time-based checkpoint saving and selecting the best metric
      from the previous checkpoints. See orbax documentation for more details.
  """

  workdir: epath.PathLike
  new_to_old: _StrDict = dataclasses.field(
      default_factory=lambda: FrozenDict({
          'params': 'params',
          'collections': 'collections',
      })
  )
  ignore_model_keys: tuple[str, ...] = ()
  ignore_restored_keys: tuple[str, ...] = ()
  step: int = -1
  lightweight_initialize: bool = False

  def transform(self, state: _T) -> _T:
    # Before the optimizer, restore everything except the `opt_state` (i.e.,
    # params, collections,...)
    new_to_old, _ = _split_new_to_old(self.new_to_old)
    return self._partial_restore(state, new_to_old)

  def transform_after_optimizer(self, state: _T) -> _T:
    _, new_to_old = _split_new_to_old(self.new_to_old)
    if not new_to_old:  # No need to restore anything.
      return state

    # After the optimizer is initialized, only restore the `opt_state`
    return self._partial_restore(state, new_to_old)

  def _partial_restore(
      self,
      state: _T,
      new_to_old: _StrDict,
  ) -> _T:
    # This could potentially be extended to non-Kauldron checkpoints (like
    # `kd.ckpts.PartialOrbaxLoader`)
    return self._ckpt_mgr.restore(  # pyrefly: ignore[bad-return]
        _PartialRestoreCheckpointItem(
            state,
            new_to_old=new_to_old,
            ignore_model_keys=self.ignore_model_keys,
            ignore_restored_keys=self.ignore_restored_keys,
        ),
        step=self.step,
    )

  @functools.cached_property
  def _ckpt_mgr(self) -> checkpointer.Checkpointer:
    return checkpointer.Checkpointer(
        workdir=self.workdir,
        save_interval_steps=1,
        lightweight_initialize=self.lightweight_initialize,
    )

  def close(self) -> None:
    self._ckpt_mgr.close()

  def __contextmanager__(
      self,
  ) -> Iterable[Self]:
    try:
      yield self
    finally:
      self.close()


@dataclasses.dataclass(frozen=True)
class _PartialRestoreCheckpointItem(checkpoint_items.CheckpointItem):
  """Restore a partial checkpoint."""

  state: Any
  _: dataclasses.KW_ONLY
  new_to_old: _StrDict
  ignore_model_keys: tuple[str, ...] = ()
  ignore_restored_keys: tuple[str, ...] = ()

  @property
  def _should_use_placeholders(self) -> bool:
    return bool(self.ignore_model_keys or self.ignore_restored_keys)

  def __kd_ocp_handlers__(self) -> ocp.CheckpointHandler:
    return standard_checkpoint_handler.StandardCheckpointHandler()

  def __kd_ocp_save_args__(self) -> ocp.args.CheckpointArgs:
    raise ValueError('Partial checkpoint do not support save.')

  def __kd_ocp_restore_args__(self) -> ocp.args.CheckpointArgs:
    # Extract the sub-tree from the new state
    sub_state = {}
    for new_path, _ in self.new_to_old.items():
      sub_state[new_path] = kontext.get_by_path(self.state, new_path)
    return standard_checkpoint_handler.StandardRestoreArgs(
        sub_state,
        transform_fn=self._transform_fn,
        allow_placeholders=self._should_use_placeholders,
    )

  def __kd_ocp_restore_post__(self, partial_restore: Any):
    """Post-processing after `ocp.CheckpointManager.restore(args=)`."""
    if self._should_use_placeholders or isinstance(
        partial_restore, standard_checkpoint_handler.PartsOf
    ):
      orig_sub_state = {
          new_path: kontext.get_by_path(self.state, new_path)
          for new_path in self.new_to_old
      }
      if not isinstance(partial_restore, standard_checkpoint_handler.PartsOf):
        partial_restore = standard_checkpoint_handler.PartsOf(
            orig_sub_state, partial_restore
        )
      partial_restore = (
          standard_checkpoint_handler.PartsOf.from_structure(orig_sub_state)
          .overlay(partial_restore)
          .full_structure
      )

    # Mutate the state to overwrite the sub-tree with the partially restored
    # checkpoint.

    # Deep copy (mutable)
    # `orbax` uses nested `dict`, rather than PyTree
    state = ocp.utils.serialize_tree(self.state, keep_empty_nodes=True)

    for new_path, _ in self.new_to_old.items():
      new_partial_restore = ocp.utils.serialize_tree(
          partial_restore[new_path], keep_empty_nodes=True
      )
      kontext.set_by_path(state, new_path, new_partial_restore)

    state = ocp.utils.deserialize_tree(
        state, target=self.state, keep_empty_nodes=True
    )
    return state

  def _transform_fn(self, restored):
    sub_state = {}

    for new_path, old_path in self.new_to_old.items():
      target = kontext.get_by_path(self.state, new_path)
      if self._should_use_placeholders:
        # Use placeholders so eval_fragments skips live FSDP arrays;
        # __kd_ocp_restore_post__ overlays original `state` leaves for
        # ignored keys.
        target = jax.tree.map(
            lambda _: standard_checkpoint_handler.PLACEHOLDER, target
        )
      # Reconcile structure: handle extra/missing keys within the sub-tree
      sub_state[new_path] = _reconcile_sub_state(
          target=target,
          restored_val=kontext.get_by_path(restored, old_path),
          new_path=new_path,
          ignore_restored_keys=self.ignore_restored_keys,
          ignore_model_keys=self.ignore_model_keys,
      )
    return sub_state


def _reconcile_sub_state(
    *,
    target: Any,
    restored_val: Any,
    new_path: str,
    ignore_restored_keys: tuple[str, ...],
    ignore_model_keys: tuple[str, ...],
) -> Any:
  """Reconcile structure differences between restored and target sub-trees.

  Args:
    target: The target sub-tree from `self.state`.
    restored_val: The restored sub-tree from the checkpoint.
    new_path: The path prefix for log messages and pattern matching.
    ignore_restored_keys: Glob patterns for extra keys to ignore.
    ignore_model_keys: Glob patterns for missing keys to fill from target.

  Returns:
    The reconciled sub-tree matching `target`'s structure.

  Raises:
    KeyError: If there are unmatched extra or missing keys.
  """
  if not ignore_restored_keys and not ignore_model_keys:
    return restored_val

  # copy target
  target = ocp.utils.serialize_tree(target, keep_empty_nodes=True)

  restored_flat = kontext.flatten_with_path(restored_val)
  target_flat = kontext.flatten_with_path(target)

  if '' in restored_flat:
    if any(_pattern_match('', pattern) for pattern in ignore_restored_keys):
      logging.info('Ignoring extra key in restored checkpoint: %s', new_path)
      if '' in target_flat:
        return target
    elif '' in target_flat:
      return restored_val
    else:
      raise ValueError(
          f"Unexpected key in restored checkpoint: {new_path}. If you don't"
          ' want to load this key, please use a matching pattern in the'
          ' `ignore_restored_keys` argument.'
      )
  else:
    for k, v in restored_flat.items():
      if any(_pattern_match(k, pattern) for pattern in ignore_restored_keys):
        logging.info(
            'Ignoring extra key in restored checkpoint: %s.%s', new_path, k
        )
        continue
      try:
        kontext.get_by_path(target, k)  # to check that the key exists
        kontext.set_by_path(target, k, v)
      except KeyError as e:
        raise ValueError(
            f"Unexpected key in restored checkpoint: {k}. If you don't want to"
            ' load this key, please use a matching pattern in the'
            ' `ignore_restored_keys` argument.'
        ) from e

  # now check that all keys that were not loaded are in ignore_model_keys
  missing_keys = set(target_flat.keys()) - set(restored_flat.keys())
  for key in missing_keys:
    if any(_pattern_match(key, pattern) for pattern in ignore_model_keys):
      logging.info(
          'Ignoring missing key in restored checkpoint: %s.%s', new_path, key
      )
    else:
      raise ValueError(
          f"Missing key in restored checkpoint: {key}. If you don't want to"
          ' load this key, please use a matching pattern in the'
          ' `ignore_model_keys` argument.'
      )

  return target


def _pattern_match(key: str, pattern: str) -> bool:
  """Check if `key` matches `pattern` using kontext glob semantics.

  Delegates to `kontext.filter_by_path` so all kontext glob syntax is
  supported: `**` matches zero or more segments, `*` matches exactly one.

  Args:
    key: A dot-separated leaf path (e.g. `'layer.bias'`).
    pattern: A dot-separated glob pattern (e.g. `'**.bias'`).

  Returns:
    Whether `key` matches `pattern`.
  """
  # Build a single-leaf nested dict from the key path, then use
  # kontext.filter_by_path to check if the pattern matches.
  tree: dict[str, Any] = {}
  d = tree
  parts = key.split('.')
  for part in parts[:-1]:
    d[part] = {}
    d = d[part]
  d[parts[-1]] = True  # dummy leaf

  filtered = kontext.filter_by_path(tree, pattern)
  # filtered is a a dict if there is a match, otherwise it's object().
  return isinstance(filtered, dict)


def _split_new_to_old(new_to_old: _StrDict) -> tuple[_StrDict, _StrDict]:
  """Split the `new_to_old` mapping between non-`opt_state` and `opt_state`."""
  new_to_old_other = {}
  new_to_old_opt_state = {}
  for new_path, old_path in new_to_old.items():
    if new_path == 'opt_state' or new_path.startswith('opt_state.'):
      new_to_old_opt_state[new_path] = old_path
    else:
      new_to_old_other[new_path] = old_path
  return new_to_old_other, new_to_old_opt_state


# TODO(epot): Deprecate the alias and migrate everyone to
# `kd.from_xid.get_workdir`
def workdir_from_xid(xid: int, wid: int = 1) -> epath.Path:
  return from_xid.get_workdir(xid=xid, wid=wid)


@dataclasses.dataclass(frozen=True)
class _SimpleRestoreCheckpointItem(checkpoint_items.CheckpointItem):
  """Helper item to restore specific components of TrainState with correct sharding."""

  state: Any
  restore_keys: tuple[str, ...]

  def __kd_ocp_handlers__(self) -> ocp.CheckpointHandler:
    return ocp.PyTreeCheckpointHandler()

  def __kd_ocp_save_args__(self) -> ocp.args.CheckpointArgs:
    raise ValueError('Simple checkpoint loader does not support save.')

  def __kd_ocp_restore_args__(self) -> ocp.args.CheckpointArgs:
    # Build restore arguments targeting the active subtrees.
    # This maps the sharding and shape specs from the active state.
    sub_state = {}
    for key in self.restore_keys:
      val = getattr(self.state, key, None)
      if val is not None:
        sub_state[key] = val
    return ocp.args.PyTreeRestore(item=sub_state, partial_restore=True)

  def __kd_ocp_restore_post__(self, restored_sub: Any) -> Any:
    # Merge the restored subtrees back into the active training state.
    updates = {}
    for key in self.restore_keys:
      if key in restored_sub:
        updates[key] = restored_sub[key]
    return self.state.replace(**updates)


@dataclasses.dataclass(frozen=True, kw_only=True)
class SimpleCheckpointLoader(epy.ContextManager, InitTransform):
  """Simple loader for Kauldron checkpoints.

  Allows loading pre-trained `params` and `collections` (and optionally
  `opt_state`) from another Kauldron checkpoint workdir as is, without path
  transformations or model surgery.

  Attributes:
    workdir: The work directory from which the checkpoint should be loaded.
    step: Which step to load (default to last one, -1).
    load_opt_state: Whether to load the optimizer state (`opt_state`) as well.
  """

  workdir: epath.PathLike
  step: int = -1
  load_opt_state: bool = False

  def transform(self, state: _T) -> _T:
    # Before optimizer is initialized, only restore params and collections
    return self._partial_restore(state, ('params', 'collections'))

  def transform_after_optimizer(self, state: _T) -> _T:
    # After optimizer is initialized, optionally restore opt_state
    if not self.load_opt_state:
      return state
    return self._partial_restore(state, ('opt_state',))

  def _partial_restore(self, state: _T, restore_keys: tuple[str, ...]) -> _T:
    item = _SimpleRestoreCheckpointItem(state=state, restore_keys=restore_keys)
    return self._ckpt_mgr.restore(item, step=self.step)  # pyrefly: ignore[bad-return]

  @functools.cached_property
  def _ckpt_mgr(self) -> checkpointer.Checkpointer:
    return checkpointer.Checkpointer(
        workdir=self.workdir,
        save_interval_steps=1,
    )

  def close(self) -> None:
    self._ckpt_mgr.close()

  def __contextmanager__(self) -> Iterable[Self]:
    try:
      yield self
    finally:
      self.close()
