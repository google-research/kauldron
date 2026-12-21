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

"""Utils."""

from __future__ import annotations

import ast
from collections.abc import Collection, Mapping, Sequence
import dataclasses
import enum
import functools
import inspect
import itertools
import os
import sys
import types
import typing
from typing import Any, Generic, TypeVar

import ml_collections

_T = TypeVar('_T')
# No-op annotation to indicate the object should be a ConfigDict object:
# * `x: MyObj`: Resolved object
# * `x: ConfigDictLike[MyObj]`: ConfigDict object, but allow auto-complete
if not typing.TYPE_CHECKING:
  ConfigDictLike = typing.Annotated[_T, None]
else:
  # TODO(b/254514368): Remove hack to make the alias work with PyType

  class _ConfigDictLikeMeta(type):

    def __getitem__(cls, obj):
      return obj

  class ConfigDictLike(metaclass=_ConfigDictLikeMeta):
    pass


# Wrapper around `placeholder` which accept any default
# Returns `Any` as it can be assigned to every attribute
@functools.wraps(ml_collections.config_dict.placeholder)
def placeholder(
    field_type: Any = object,
    *,
    required: bool = False,  # pylint: disable=redefined-outer-name
    default: Any = None,
) -> Any:
  """Defines an entry in a ConfigDict that has no value yet.

  Args:
    field_type: type of value.
    required: If `True`, the placeholder will raise an error on access if the
      underlying value hasn't been set.
    default: Can specify the default value.

  Returns:
    A `FieldReference` with value None and the given type.
  """
  return ml_collections.FieldReference(
      default, field_type=field_type, required=required
  )


# TODO(epot): konfig should raise error if `_required` field is not set. This
# could be done by having resolve check for the presence of any placeholder
# not set.
def required(field_type: type[Any] = object) -> Any:
  """Defines a required attribute in the config that has no value yet."""
  return placeholder(field_type)


@typing.runtime_checkable
class ConfigDictConvertible(typing.Protocol):
  """Protocol to convert a Python object into it's `konfig.ConfigDict`."""

  def __as_konfig__(self) -> Any:
    raise NotImplementedError()


def to_json(obj: Any) -> str:
  """Convert a ConfigDict to JSON."""
  return _ToJson().convert(obj)


@dataclasses.dataclass(slots=True, kw_only=True)
class CachedObj(Generic[_T]):
  """Keep track of the config with its associated resolved value.

  Keeps a reference to the config object so that Python's garbage collector
  doesn't clear the object from memory. As otherwise its `id(config)` could be
  taken by another unrelated config2 object. This can be the case with ref_fn
  where the config object is dynamically created every time (thus is not kept
  alive).
  """

  ref: Any
  value: _T


class _ToJson:
  """Convert a ConfigDict to JSON."""

  def __init__(self):
    self._id_to_json: dict[int, CachedObj[Any]] = {}
    self._counter = itertools.count()

  def convert(self, obj: Any) -> Any:
    """Convert a ConfigDict to JSON nested dict."""
    # Object already encountered: Cycles & support shared references
    if id(obj) in self._id_to_json:
      json_ = self._id_to_json[id(obj)].value
      # Eventually assign the `__id__` so deserializing conserve the shared
      # objects.
      if isinstance(json_, dict) and '__id__' not in json_:
        json_['__id__'] = next(self._counter)
      return json_

    # New object: Convert it to json
    json_ = self._convert_inner(obj)
    self._id_to_json[id(obj)] = CachedObj(ref=obj, value=json_)
    return json_

  def _convert_inner(self, obj: Any) -> Any:
    """Convert an object to JSON."""

    match obj:
      case ml_collections.ConfigDict():
        return {_encode_key(k): self.convert(v) for k, v in obj._fields.items()}
      case dict():
        return {_encode_key(k): self.convert(v) for k, v in obj.items()}
      case ml_collections.FieldReference():
        # TODO(epot): Support field-ref (at least with identity), so
        # deserialization restore the ref.
        return self.convert(obj.get())
      case list() | tuple():
        return [self.convert(v) for v in obj]
      case os.PathLike():  # For convenience, allow `pathlib`-like objects
        return os.fspath(obj)
      case int() | float() | bool() | str() | None:
        return obj
      case _:
        raise TypeError(f'{type(obj)} is not JSON serializable.')


# Json exports only support `str` keys. To allow restoring json configs,
# non-str keys are encoded/decoded to str.
_JSON_RAW_PREFIX = '__raw__='


def _encode_key(key: Any) -> str:
  """Encode a key to a JSON-compatible string."""
  if isinstance(key, str):
    return key
  elif isinstance(key, (int, bool, float)):
    return f'{_JSON_RAW_PREFIX}{key!r}'
  else:
    raise TypeError(
        f'Key {key!r} is not (yet) JSON serializable. Please open an issue if'
        ' you need this.'
    )


def maybe_decode_json_key(key: Any) -> Any:
  """Decode a key from a JSON-compatible string."""
  if isinstance(key, str) and key.startswith(_JSON_RAW_PREFIX):
    return ast.literal_eval(key.removeprefix(_JSON_RAW_PREFIX))
  else:
    return key


@dataclasses.dataclass(slots=True, kw_only=True)
class FrameInfo:
  frame: types.FrameType
  lasti: int
  lineno: int


class FrameStack(list[FrameInfo]):
  """A list of FrameInfo objects.

  Allow to reraise the stack trace from the current frame later on.

  Note: This keep the frame objects alive.
  """

  @classmethod
  def from_current(cls, depth: int = 0) -> FrameStack:
    """Returns the current frame stack."""
    stack = cls()
    frame = sys._getframe(depth + 1)  # pylint: disable=protected-access
    while frame:
      # Do not capture internals IPython frames.
      if frame.f_code.co_filename.endswith('IPython/core/interactiveshell.py'):
        break
      # Skip the konfig frames.
      if '/kauldron/konfig/' in frame.f_code.co_filename:
        frame = frame.f_back
        continue

      # Capture the current f_lasti and f_lineno as those values get updated
      # as execution continues.
      info = FrameInfo(frame=frame, lasti=frame.f_lasti, lineno=frame.f_lineno)
      stack.append(info)
      frame = frame.f_back
    return stack

  def as_traceback(self) -> types.TracebackType:
    """Returns a traceback object for the current stack."""
    tb = None
    for info in self:
      tb = types.TracebackType(tb, info.frame, info.lasti, info.lineno)
    return tb  # pyrefly: ignore[bad-return]

  # We want this class to be picklable so that configs that include it can be
  # picklable, but the frames themselves are not picklable and we don't actually
  # care about the contents being preserved through pickling. Just produce an
  # empty instance when unpickling.
  def __reduce__(self):
    return (self.__class__, ())


def filter_traceback(tb: types.TracebackType) -> None:
  """Returns a filtered version of the traceback."""
  # TODO(epot): Should also actually remove the tb for non-IPython frames.
  while tb:
    if '/kauldron/konfig/' in tb.tb_frame.f_code.co_filename:
      tb.tb_frame.f_locals['__tracebackhide__'] = True
    tb = tb.tb_next  # pyrefly: ignore[bad-assignment]


def _is_castable_primitive(value: Any) -> bool:
  """Returns True for raw `str`/`int` values eligible for Enum casting."""
  # Exclude Enum (which may inherit from str/int) and bool (which subclasses
  # int) so foreign enums and booleans are not coerced.
  return not isinstance(value, (enum.Enum, bool)) and isinstance(
      value, (str, int)
  )


def maybe_cast_enum_value(enum_type: Any, value: Any) -> Any:
  """Casts a compatible primitive `str`/`int` value to `enum_type`."""
  if not _is_castable_primitive(value):
    return value
  if not (isinstance(enum_type, type) and issubclass(enum_type, enum.Enum)):
    return value
  if (issubclass(enum_type, str) and isinstance(value, str)) or (
      issubclass(enum_type, int) and isinstance(value, int)
  ):
    return enum_type(value)
  return value


def _extract_enum_type(
    annotation: Any, prim_type: type[str | int]
) -> type[enum.Enum] | None:
  """Extracts a unique compatible `Enum` from `T`, `T | None`, or `Annotated`."""
  if typing.get_origin(annotation) is typing.Annotated:
    annotation = typing.get_args(annotation)[0]
  if typing.get_origin(annotation) in (typing.Union, types.UnionType):
    members = typing.get_args(annotation)
  else:
    members = (annotation,)

  enum_types: list[type[enum.Enum]] = []
  for member in members:
    if member is types.NoneType:
      continue
    if (
        member in (Any, object, prim_type)
        or (prim_type is int and member in (float, complex))
        or typing.get_origin(member) is typing.Literal
    ):
      return None
    if (
        isinstance(member, type)
        and issubclass(member, enum.Enum)
        and issubclass(member, prim_type)
    ):
      enum_types.append(member)
  return enum_types[0] if len(enum_types) == 1 else None


def _get_type_hints_safe(constructor: Any) -> Mapping[str, Any]:
  """Resolves parameter type hints for `constructor`, or `{}` on failure."""
  while isinstance(constructor, functools.partial):
    constructor = constructor.func
  target = (
      constructor.__init__ if isinstance(constructor, type) else constructor
  )
  # Evaluating stringified or TYPE_CHECKING forward references can fail.
  try:
    return typing.get_type_hints(target)
  except Exception:  # pylint: disable=broad-exception-caught
    return {}


def _cast_param_value(
    param: inspect.Parameter,
    value: Any,
    type_hints: Mapping[str, Any],
) -> Any:
  """Casts `value` against `param`'s type hint or Enum default."""
  if not _is_castable_primitive(value):
    return value
  prim_type = str if isinstance(value, str) else int
  annotation = type_hints.get(param.name, param.annotation)
  if annotation is not inspect.Parameter.empty and not isinstance(
      annotation, str
  ):
    target_enum = _extract_enum_type(annotation, prim_type)
    return maybe_cast_enum_value(target_enum, value) if target_enum else value
  if isinstance(param.default, enum.Enum):
    return maybe_cast_enum_value(type(param.default), value)
  return value


def cast_enum_args_and_kwargs(
    constructor: Any,
    args: Sequence[Any],
    kwargs: Mapping[str, Any],
    *,
    exclude_fields: Collection[str] = (),
) -> tuple[Sequence[Any], Mapping[str, Any]]:
  """Casts compatible `str`/`int` constructor arguments to `Enum` parameters."""
  has_pos = any(_is_castable_primitive(v) for v in args)
  has_kw = any(
      k not in exclude_fields and _is_castable_primitive(v)
      for k, v in kwargs.items()
  )
  if not has_pos and not has_kw:
    return args, kwargs

  if constructor is functools.partial and args:
    func, *partial_args = args
    target_exclude = frozenset(exclude_fields) | frozenset(
        getattr(func, '__konfig_resolve_exclude_fields__', ())
    )
    bound_args, bound_kwargs = cast_enum_args_and_kwargs(
        func, partial_args, kwargs, exclude_fields=target_exclude
    )
    return [func, *bound_args], bound_kwargs

  try:
    sig = inspect.signature(constructor)
  except (ValueError, TypeError):
    return args, kwargs

  type_hints = _get_type_hints_safe(constructor)
  new_args = args
  if has_pos:
    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    new_args = [
        _cast_param_value(pos_params[i], v, type_hints)
        if i < len(pos_params) and pos_params[i].name not in exclude_fields
        else v
        for i, v in enumerate(args)
    ]

  new_kwargs = kwargs
  if has_kw:
    new_kwargs = dict(kwargs)
    for key, val in kwargs.items():
      if key in exclude_fields:
        continue
      param = sig.parameters.get(key)
      if param is not None and param.kind in (
          inspect.Parameter.POSITIONAL_OR_KEYWORD,
          inspect.Parameter.KEYWORD_ONLY,
      ):
        new_kwargs[key] = _cast_param_value(param, val, type_hints)
  return new_args, new_kwargs


def cast_enum_kwargs(
    constructor: Any,
    kwargs: Mapping[str, Any],
    *,
    exclude_fields: Collection[str] = (),
) -> Mapping[str, Any]:
  """Casts compatible `str`/`int` keyword arguments to `Enum` parameters."""
  _, new_kwargs = cast_enum_args_and_kwargs(
      constructor, (), kwargs, exclude_fields=exclude_fields
  )
  return new_kwargs
