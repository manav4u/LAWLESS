from __future__ import annotations


import base64
import math
import torch


from lawless.optimization.ga import GA
from lawless.optimization.es import OpenAIES
from lawless.optimization.cmaes import CMAES


_COMMON = ("generator", "best_vector", "best_fitness")


_FIELDS = {
    GA: ("center", "population_size", "sigma", "pending"),
    OpenAIES: (
        "center", "population_size", "sigma",
        "learning_rate", "pending_eps",
    ),
    CMAES: (
        "center", "dim", "sigma", "population_size", "mu",
        "weights", "mueff", "cc", "cs", "c1", "cmu",
        "damps", "chi_n", "pc", "ps", "cov",
        "eigenvalues", "basis", "generation", "pending",
    ),
}

def _encode_tensor_compact(value):
    if value.device.type != "cpu":
        raise ValueError("Only CPU tensors may be checkpointed")

    tensor = value.detach().contiguous()
    raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()

    return {
        "type": "tensor_b64",
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "shape": list(tensor.shape),
        "data": base64.b64encode(raw).decode("ascii"),
    }


def _decode_tensor_compact(value):
    dtype_name = value["dtype"]
    dtype = getattr(torch, dtype_name, None)

    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unsupported checkpoint tensor dtype: {dtype_name}")

    shape = value["shape"]
    if (
        not isinstance(shape, list)
        or any(
            isinstance(dim, bool)
            or not isinstance(dim, int)
            or dim < 0
            for dim in shape
        )
    ):
        raise ValueError("Invalid checkpoint tensor shape")

    try:
        raw = base64.b64decode(value["data"], validate=True)
    except Exception as exc:
        raise ValueError("Invalid checkpoint tensor Base64") from exc

    element_size = torch.empty((), dtype=dtype).element_size()
    element_count = 1
    for dim in shape:
        element_count *= dim

    expected_bytes = element_count * element_size
    if len(raw) != expected_bytes:
        raise ValueError("Checkpoint tensor byte length mismatch")

    if not raw:
        return torch.empty(shape, dtype=dtype, device="cpu")

    byte_tensor = torch.frombuffer(
        bytearray(raw), dtype=torch.uint8
    )
    tensor = byte_tensor.view(dtype).reshape(shape)
    return tensor.clone()


def _encode(value):
    if isinstance(value, torch.Generator):
        if value.device.type != "cpu":
            raise ValueError("optimizer generator must be CPU")
        return {
            "type": "generator",
            "device": "cpu",
            "state": _encode(value.get_state()),
        }
    if isinstance(value, torch.Tensor):
        return _encode_tensor_compact(value)
    if isinstance(value, float):
        if math.isnan(value):
            raise ValueError("NaN optimizer state is not checkpointable")
        if math.isinf(value):
            return {"type": "float", "value": "-inf" if value < 0 else "inf"}
        return {"type": "float", "value": value}
    if value is None or isinstance(value, (str, int, bool)):
        return {"type": "scalar", "value": value}

    if isinstance(value, list):
        return {"type": "list", "items": [_encode(v) for v in value]}
    if isinstance(value, tuple):
        return {"type": "tuple", "items": [_encode(v) for v in value]}
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise ValueError("optimizer state dict keys must be strings")
        return {
            "type": "dict",
            "items": {k: _encode(v) for k, v in value.items()},
        }
    raise TypeError(f"unsupported optimizer state: {type(value).__name__}")

def _decode(value):
    kind = value["type"]
    if kind == "scalar":
        return value["value"]
    if kind == "float":
        number = value["value"]
        return {"-inf": float("-inf"), "inf": float("inf")}.get(
            number, number
        )
    if kind == "tensor_b64":
        return _decode_tensor_compact(value)

    if kind == "tensor":
        dtype = getattr(torch, value["dtype"], None)
        if not isinstance(dtype, torch.dtype):
            raise ValueError("unsupported checkpoint tensor dtype")
        tensor = torch.tensor(value["data"], dtype=dtype, device="cpu")
        return tensor.reshape(tuple(value["shape"]))

    if kind == "generator":
        if value.get("device") != "cpu":
            raise ValueError("unsupported generator device")
        generator = torch.Generator(device="cpu")
        generator.set_state(_decode(value["state"]))
        return generator
    if kind == "list":
        return [_decode(v) for v in value["items"]]
    if kind == "tuple":
        return tuple(_decode(v) for v in value["items"])
    if kind == "dict":
        return {k: _decode(v) for k, v in value["items"].items()}
    raise ValueError(f"unknown optimizer state type: {kind}")

def snapshot_optimizer(optimizer):
    cls = type(optimizer)
    if cls not in _FIELDS:
        raise TypeError(f"unsupported optimizer class: {cls.__name__}")
    names = _COMMON + _FIELDS[cls]
    state = {}
    for name in names:
        if not hasattr(optimizer, name):
            raise ValueError(f"optimizer missing required field: {name}")
        state[name] = _encode(getattr(optimizer, name))
    return {
        "schema_version": 2,
        "optimizer_class": cls.__name__,
        "fields": list(names),
        "state": state,
    }

def restore_optimizer(optimizer, snapshot):
    cls = type(optimizer)
    if cls not in _FIELDS or snapshot.get("schema_version") != 2:
        raise ValueError("optimizer checkpoint class/schema mismatch")
    names = _COMMON + _FIELDS[cls]
    if snapshot.get("optimizer_class") != cls.__name__:
        raise ValueError("optimizer checkpoint class mismatch")
    if snapshot.get("fields") != list(names):
        raise ValueError("optimizer checkpoint field inventory mismatch")
    state = snapshot.get("state")
    if not isinstance(state, dict) or set(state) != set(names):
        raise ValueError("optimizer checkpoint state inventory mismatch")
    restored = {name: _decode(state[name]) for name in names}
    for name, value in restored.items():
        setattr(optimizer, name, value)
    return optimizer
