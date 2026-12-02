"""The server's msgpack codec: arrays, numpy scalars and nested containers survive a round trip,
and the tagged maps that numpy-aware clients send decode to numpy values."""
from __future__ import annotations

import msgpack
import numpy as np
import pytest

from vera.server.protocol import _msgpack_numpy as codec

ARRAYS = [
    np.arange(12, dtype=np.float32).reshape(3, 4),
    np.arange(6, dtype=np.uint8).reshape(1, 2, 3),
    np.array([True, False]),
    np.array(2.5, dtype=np.float64),
    np.zeros((0, 3), dtype=np.int16),
    np.arange(4, dtype=">i4"),
]
SCALARS = [np.float32(1.5), np.float16(0.5), np.int64(7), np.uint8(200), np.bool_(True)]


@pytest.mark.parametrize("array", ARRAYS, ids=lambda a: f"{a.dtype.str}{a.shape}")
def test_array_round_trip(array):
    out = codec.unpackb(codec.packb(array))
    assert isinstance(out, np.ndarray)
    assert out.dtype == array.dtype and out.shape == array.shape
    np.testing.assert_array_equal(out, array)
    assert out.flags.writeable


@pytest.mark.parametrize("scalar", SCALARS, ids=lambda s: type(s).__name__)
def test_scalar_round_trip(scalar):
    out = codec.unpackb(codec.packb(scalar))
    assert type(out) is type(scalar)
    assert out == scalar


def test_float64_scalars_travel_as_python_floats():
    # np.float64 subclasses float, so msgpack writes it as a plain float.
    out = codec.unpackb(codec.packb({"x": np.float64(-2.25)}))["x"]
    assert type(out) is float and out == -2.25


def test_nested_containers_round_trip():
    msg = {
        "context_rgb": np.full((2, 4, 4, 3), 9, dtype=np.uint8),
        "q_robot": np.linspace(0, 1, 7, dtype=np.float32),
        "meta": {"step": np.int64(3), "names": ["a", "b"], "gain": 0.5, "none": None},
        "chunks": [np.ones(2, dtype=np.float16), {"inner": np.float32(4.0)}],
    }
    out = codec.unpackb(codec.packb(msg))
    assert set(out) == set(msg)
    np.testing.assert_array_equal(out["context_rgb"], msg["context_rgb"])
    np.testing.assert_array_equal(out["q_robot"], msg["q_robot"])
    assert out["meta"] == {"step": 3, "names": ["a", "b"], "gain": 0.5, "none": None}
    assert type(out["meta"]["step"]) is np.int64
    assert out["chunks"][0].dtype == np.float16
    assert type(out["chunks"][1]["inner"]) is np.float32


def test_packer_matches_packb():
    msg = {"a": np.arange(3), "b": np.float32(2.0)}
    assert codec.Packer().pack(msg) == codec.packb(msg)


def test_object_arrays_are_refused():
    with pytest.raises(ValueError, match="cannot serialize"):
        codec.packb(np.array([object()], dtype=object))


def _raw(obj):
    return msgpack.packb(obj, use_bin_type=True)


def test_tagged_array_map_decodes():
    array = np.arange(6, dtype="<f4").reshape(2, 3)
    payload = _raw({b"__ndarray__": True, b"data": array.tobytes(), b"dtype": "<f4", b"shape": [2, 3]})
    np.testing.assert_array_equal(codec.unpackb(payload), array)


def test_npscalar_tag_decodes():
    payload = _raw({"x": {b"__npscalar__": True, b"data": 1.5, b"dtype": "<f4"}})
    out = codec.unpackb(payload)["x"]
    assert type(out) is np.float32 and out == 1.5


def test_npgeneric_tag_decodes():
    payload = _raw({"x": {b"__npgeneric__": True, b"data": 1.5, b"dtype": "<f4"}})
    out = codec.unpackb(payload)["x"]
    assert type(out) is np.float32 and out == 1.5


def _tagged(obj, scalar_tag):
    """A message as a numpy-aware client writes it, with ``scalar_tag`` on numpy scalars."""
    if isinstance(obj, dict):
        return {k: _tagged(v, scalar_tag) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_tagged(v, scalar_tag) for v in obj]
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": list(obj.shape)}
    if isinstance(obj, np.generic) and not isinstance(obj, float):
        return {scalar_tag: True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


@pytest.mark.parametrize("scalar_tag", [b"__npgeneric__", b"__npscalar__"])
def test_messages_with_either_scalar_tag_decode(scalar_tag):
    msg = {
        "q_robot": np.linspace(0, 1, 7, dtype=np.float32),
        "step": np.int64(3),
        "meta": {"gain": np.float32(0.25), "flag": np.bool_(False), "views": [np.uint8(2), "hand"]},
        "chunks": [np.ones((2, 2), dtype=np.float16), {"inner": np.int16(-4)}],
    }
    out = codec.unpackb(_raw(_tagged(msg, scalar_tag)))
    np.testing.assert_array_equal(out["q_robot"], msg["q_robot"])
    assert out["q_robot"].dtype == np.float32
    assert type(out["step"]) is np.int64 and out["step"] == 3
    assert type(out["meta"]["gain"]) is np.float32 and out["meta"]["gain"] == 0.25
    assert type(out["meta"]["flag"]) is np.bool_ and not out["meta"]["flag"]
    assert type(out["meta"]["views"][0]) is np.uint8 and out["meta"]["views"] == [2, "hand"]
    np.testing.assert_array_equal(out["chunks"][0], msg["chunks"][0])
    assert type(out["chunks"][1]["inner"]) is np.int16 and out["chunks"][1]["inner"] == -4


def test_scalars_are_written_with_the_openpi_client_tag():
    raw = msgpack.unpackb(codec.packb({"x": np.float32(1.5)}), raw=False, strict_map_key=False)
    assert raw["x"] == {b"__npgeneric__": True, b"data": 1.5, b"dtype": "<f4"}


def test_example_client_uses_the_server_codec():
    from vera.server import example_client

    assert example_client.unpackb is codec.unpackb and example_client.Packer is codec.Packer


def test_openpi_client_messages_decode():
    client = pytest.importorskip("openpi_client.msgpack_numpy")
    msg = {"rgb": np.ones((2, 3), dtype=np.uint8), "step": np.int64(4), "gain": np.float32(0.5)}
    out = codec.unpackb(client.packb(msg))
    np.testing.assert_array_equal(out["rgb"], msg["rgb"])
    assert type(out["step"]) is np.int64 and out["step"] == 4
    assert type(out["gain"]) is np.float32 and out["gain"] == 0.5
