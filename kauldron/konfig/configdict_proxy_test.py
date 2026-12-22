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

"""Tests for configdict_proxy."""

import dataclasses
import enum
import functools
import json
import pathlib
import types
from typing import Annotated, Literal
from unittest import mock

from etils import epy
from kauldron import konfig
import numpy as np
import pytest


@konfig.set_lazy_imported_modules(lazy_import=["*"])
def test_configdict():
  with konfig.imports():
    import abc.edf as some_module  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  assert some_module.MyClass(
      x=123,
      y=some_module.Other(
          None,
          123,
          a=[
              some_module.X(),
              some_module.X(),
          ],
      ),
  ) == konfig.ConfigDict({
      "__qualname__": "abc.edf:MyClass",
      "x": 123,
      "y": konfig.ConfigDict({
          "__qualname__": "abc.edf:Other",
          "0": None,
          "1": 123,
          "a": [
              konfig.ConfigDict({"__qualname__": "abc.edf:X"}),
              konfig.ConfigDict({"__qualname__": "abc.edf:X"}),
          ],
      }),
  })


def test_configdict_resolve_constructor():
  with konfig.imports():
    import types as fake_types  # pylint: disable=reimported,g-import-not-at-top
    import pathlib as fake_pathlib  # pylint: disable=reimported,g-import-not-at-top

  cfg = fake_types.SimpleNamespace(
      x=123,
      const=fake_pathlib.Path,
      y=fake_types.SimpleNamespace(
          elems=[
              fake_types.SimpleNamespace(),
              fake_types.SimpleNamespace(),
          ],
      ),
  )
  expected_cfg = konfig.ConfigDict({
      "__qualname__": "types:SimpleNamespace",
      "x": 123,
      "const": {"__const__": "pathlib:Path"},
      "y": konfig.ConfigDict({
          "__qualname__": "types:SimpleNamespace",
          "elems": [
              konfig.ConfigDict({"__qualname__": "types:SimpleNamespace"}),
              konfig.ConfigDict({"__qualname__": "types:SimpleNamespace"}),
          ],
      }),
  })

  assert cfg == expected_cfg
  assert repr(cfg) == epy.dedent("""
      <ConfigDict[types.SimpleNamespace(
          x=123,
          const=pathlib.Path,
          y=types.SimpleNamespace(
              elems=[
                  types.SimpleNamespace(),
                  types.SimpleNamespace(),
              ],
          ),
      )]>
      """)

  obj = konfig.resolve(expected_cfg)
  assert isinstance(obj, types.SimpleNamespace)
  assert obj.x == 123
  assert obj.const is pathlib.Path
  assert obj.y == types.SimpleNamespace(
      elems=(types.SimpleNamespace(), types.SimpleNamespace())
  )

  obj = konfig.resolve(fake_pathlib.Path("a", "b"))
  expected_obj = pathlib.Path("a", "b")
  assert obj == expected_obj

  obj = konfig.resolve(
      fake_pathlib.Path(
          "a",
          fake_pathlib.Path("b"),
          "c",
      )
  )
  expected_obj = pathlib.Path("a", pathlib.Path("b"), "c")
  assert obj == expected_obj


def test_configdict_args_mutation():
  with konfig.imports():
    import pathlib as fake_pathlib  # pylint: disable=reimported,g-import-not-at-top

  obj = fake_pathlib.Path("a", "b")
  assert obj[0] == "a"  # pyrefly: ignore[bad-index]
  assert obj[1] == "b"  # pyrefly: ignore[bad-index]
  assert obj[-1] == "b"  # pyrefly: ignore[bad-index]
  obj[-1] = "b2"  # pylint: disable=unsupported-assignment-operation  # pyrefly: ignore[unsupported-operation]
  assert obj[-1] == "b2"  # pyrefly: ignore[bad-index]

  with pytest.raises(IndexError):
    _ = obj[-3]  # pyrefly: ignore[bad-index]

  with pytest.raises(IndexError):
    _ = obj[2]  # pyrefly: ignore[bad-index]

  obj[2] = "c1"  # pylint: disable=unsupported-assignment-operation  # pyrefly: ignore[unsupported-operation]

  expected_obj = pathlib.Path("a", "b2", "c1")
  assert konfig.resolve(obj) == expected_obj


def test_configdict_shared():
  with konfig.imports():
    import types as fake_types  # pylint: disable=reimported,g-import-not-at-top

  model = fake_types.SimpleNamespace(num_layers=4)
  model2 = fake_types.SimpleNamespace(num_layers=4)
  cfg = fake_types.SimpleNamespace(
      model=model,
      sub=fake_types.SimpleNamespace(
          elems=[
              model,
              model,
              model2,
              model2,
              fake_types.SimpleNamespace(num_layers=4),
          ],
      ),
  )
  ns = konfig.resolve(cfg)

  assert ns.model is ns.sub.elems[0]
  assert ns.model is ns.sub.elems[1]
  assert ns.model is not ns.sub.elems[2]
  assert ns.sub.elems[2] is ns.sub.elems[3]

  # Ids are preserved after serialization/deserialization.
  data = json.loads(cfg.to_json())
  assert data == {
      "__qualname__": "types:SimpleNamespace",
      "model": {
          "__qualname__": "types:SimpleNamespace",
          "num_layers": 4,
          "__id__": 0,
      },
      "sub": {
          "__qualname__": "types:SimpleNamespace",
          "elems": [
              {
                  "__qualname__": "types:SimpleNamespace",
                  "num_layers": 4,
                  "__id__": 0,
              },
              {
                  "__qualname__": "types:SimpleNamespace",
                  "num_layers": 4,
                  "__id__": 0,
              },
              {
                  "__qualname__": "types:SimpleNamespace",
                  "num_layers": 4,
                  "__id__": 1,
              },
              {
                  "__qualname__": "types:SimpleNamespace",
                  "num_layers": 4,
                  "__id__": 1,
              },
              {"__qualname__": "types:SimpleNamespace", "num_layers": 4},
          ],
      },
  }
  new_cfg = konfig.ConfigDict(data)
  new_ns = konfig.resolve(new_cfg)
  assert new_ns.model is new_ns.sub.elems[0]
  assert new_ns.model is new_ns.sub.elems[1]
  assert new_ns.model is not new_ns.sub.elems[2]


def test_configdict_partial():
  with konfig.imports():
    import types as fake_types  # pylint: disable=reimported,g-import-not-at-top
    import pathlib as fake_pathlib  # pylint: disable=reimported,g-import-not-at-top

  cfg = konfig.ConfigDict({
      "ns": functools.partial(fake_types.SimpleNamespace, num_layers=4),
      "path": functools.partial(fake_pathlib.Path, "a", "b"),
  })
  cfg = konfig.resolve(cfg)
  assert isinstance(cfg.ns, functools.partial)
  assert isinstance(cfg.path, functools.partial)
  assert cfg.ns() == types.SimpleNamespace(num_layers=4)
  assert cfg.path() == pathlib.Path("a", "b")


def test_configdict_not_freeze():
  with konfig.imports():
    import builtins as fake_builtins  # pylint: disable=reimported,g-import-not-at-top
    import numpy as fake_np  # pylint: disable=reimported,g-import-not-at-top
  c = fake_builtins.dict(schedules={"learning_rate": fake_np.array([1, 2, 3])})

  c = konfig.resolve(c, freeze=False)
  assert isinstance(c, dict)
  assert isinstance(c["schedules"]["learning_rate"], np.ndarray)


def test_resolve_plain_dict_no_frame_crash():
  with pytest.raises(TypeError):
    konfig.resolve({"__qualname__": "builtins:int", "bad_kwarg": "x"})


class _TestMode(enum.StrEnum):
  FOO = "foo"
  BAR = "bar"


class _OtherMode(enum.StrEnum):
  FOO = "foo"
  BAZ = "baz"


class _TestLevel(enum.IntEnum):
  LOW = 1
  HIGH = 2


class _PlainEnum(enum.Enum):
  ALPHA = "alpha"


@dataclasses.dataclass(frozen=True)
class _EnumHolder:
  mode: _TestMode = _TestMode.FOO
  opt_mode: _TestMode | None = None
  annotated_mode: Annotated[_TestMode, "meta"] = _TestMode.FOO
  level: _TestLevel = _TestLevel.LOW
  mode_or_str: _TestMode | str = _TestMode.FOO
  mode_or_literal: _TestMode | Literal["auto"] = _TestMode.FOO
  level_or_float: _TestLevel | float = _TestLevel.LOW
  ambiguous: _TestMode | _OtherMode = _TestMode.FOO
  plain: _PlainEnum = _PlainEnum.ALPHA
  excluded: _TestMode = _TestMode.FOO

  __konfig_resolve_exclude_fields__ = ("excluded",)


def _fn_with_default_only(mode=_TestMode.FOO, level=_TestLevel.LOW):
  return mode, level


def _fn_posonly_and_kwargs(mode: _TestMode, /, **kwargs):
  return mode, kwargs


def test_resolve_casts_enum_omitted_defaults_and_json_roundtrip():
  # Omitted default overridden as a new attribute (simulating CLI override).
  cfg = konfig.ConfigDict({
      "__qualname__": f"{__name__}:_EnumHolder",
  })
  with cfg.ignore_type():
    cfg.mode = "bar"
    cfg.opt_mode = "bar"
    cfg.annotated_mode = "bar"
    cfg.level = 2

  resolved = konfig.resolve(cfg)
  assert resolved.mode is _TestMode.BAR
  assert resolved.opt_mode is _TestMode.BAR
  assert resolved.annotated_mode is _TestMode.BAR
  assert resolved.level is _TestLevel.HIGH

  # JSON serialization converts StrEnum/IntEnum to plain primitives; reload must
  # restore the exact Enum instances for keyword, positional, and partial args.
  explicit_cfg = konfig.ConfigDict({
      "__qualname__": f"{__name__}:_EnumHolder",
      "mode": _TestMode.BAR,
      "opt_mode": _TestMode.FOO,
      "level": _TestLevel.HIGH,
  })
  reloaded = konfig.resolve(json.loads(explicit_cfg.to_json()))
  assert reloaded.mode is _TestMode.BAR
  assert reloaded.opt_mode is _TestMode.FOO
  assert reloaded.level is _TestLevel.HIGH

  pos_cfg = konfig.ConfigDict({
      "__qualname__": f"{__name__}:_fn_with_default_only",
      "0": _TestMode.BAR,
      "1": _TestLevel.HIGH,
  })
  pos_reloaded = konfig.resolve(json.loads(pos_cfg.to_json()))
  assert pos_reloaded == (_TestMode.BAR, _TestLevel.HIGH)
  assert pos_reloaded[0] is _TestMode.BAR
  assert pos_reloaded[1] is _TestLevel.HIGH

  partial_cfg = konfig.ConfigDict({
      "__qualname__": "functools:partial",
      "0": {"__const__": f"{__name__}:_EnumHolder"},
      "mode": _TestMode.BAR,
      "excluded": "bar",
  })
  partial_reloaded = konfig.resolve(json.loads(partial_cfg.to_json()))()
  assert partial_reloaded.mode is _TestMode.BAR
  assert isinstance(partial_reloaded.excluded, str)
  assert not isinstance(partial_reloaded.excluded, enum.Enum)
  assert partial_reloaded.excluded == "bar"


@pytest.mark.parametrize(
    ("field", "value", "expected_type"),
    [
        ("mode_or_str", "custom_string", str),
        ("mode_or_literal", "auto", str),
        ("level_or_float", 10, int),
        ("ambiguous", "foo", str),
        ("plain", "alpha", str),
        ("excluded", "bar", str),
    ],
)
def test_resolve_enum_non_coercion_fields(field, value, expected_type):
  cfg = konfig.ConfigDict({
      "__qualname__": f"{__name__}:_EnumHolder",
      field: value,
  })
  resolved = konfig.resolve(cfg)
  actual = getattr(resolved, field)
  assert isinstance(actual, expected_type)
  assert not isinstance(actual, enum.Enum)
  assert actual == value


def test_resolve_enum_non_coercion_special_inputs():
  resolved = konfig.resolve(
      konfig.ConfigDict({
          "__qualname__": f"{__name__}:_EnumHolder",
          "level": True,
          "mode": _OtherMode.FOO,
      })
  )
  assert isinstance(resolved.level, bool) and resolved.level
  assert resolved.mode is _OtherMode.FOO

  pos_mode, extra_kw = konfig.resolve(
      konfig.ConfigDict({
          "__qualname__": f"{__name__}:_fn_posonly_and_kwargs",
          "0": "bar",
          "mode": "custom_kwarg",
      })
  )
  assert pos_mode is _TestMode.BAR
  assert extra_kw == {"mode": "custom_kwarg"}


def test_resolve_invalid_enum_raises():
  bad_cfg = konfig.ConfigDict({
      "__qualname__": f"{__name__}:_EnumHolder",
      "mode": "not_a_mode",
  })
  with pytest.raises(ValueError, match="not_a_mode"):
    konfig.resolve(bad_cfg)
