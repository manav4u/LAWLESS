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
    OpenAIES: ("center", "population_size", "sigma",
               "learning_rate", "pending_eps"),
    CMAES: ("center", "dim", "sigma", "population_size", "mu",
            "weights", "mueff", "cc", "cs", "c1", "cmu",
            "damps", "chi_n", "pc", "ps", "cov",
            "eigenvalues", "basis", "generation", "pending"),
}

def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _mapping(value, message):
    _require(isinstance(value, dict), message)
    return value


def _keys(value, required, optional=()):
    _mapping(value, "Invalid optimizer checkpoint node")
    _require(set(required).issubset(value), "Missing checkpoint node fields")
    _require(set(value).issubset(set(required) | set(optional)),
             "Unexpected checkpoint node fields")


def _encode_tensor_compact(value):
    if value.device.type != "cpu":
        raise ValueError("Only CPU tensors may be checkpointed")
    tensor = value.detach().contiguous()
    raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
    return {"type": "tensor_b64",
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "shape": list(tensor.shape),
            "data": base64.b64encode(raw).decode("ascii")}

def _decode_tensor_compact(value):
    _keys(value, ("type", "dtype", "shape", "data"))
    _require(value["type"] == "tensor_b64", "Invalid tensor kind")
    name = value["dtype"]
    _require(isinstance(name, str), "Invalid checkpoint tensor dtype")
    dtype = getattr(torch, name, None)
    _require(isinstance(dtype, torch.dtype),
             f"Unsupported checkpoint tensor dtype: {name}")
    shape = value["shape"]
    _require(isinstance(shape, list), "Invalid checkpoint tensor shape")
    _require(all(type(d) is int and d >= 0 for d in shape),
             "Invalid checkpoint tensor shape")
    _require(isinstance(value["data"], str), "Invalid tensor Base64")
    try:
        raw = base64.b64decode(value["data"], validate=True)
    except Exception as exc:
        raise ValueError("Invalid checkpoint tensor Base64") from exc
    count = math.prod(shape)
    expected = count * torch.empty((), dtype=dtype).element_size()
    _require(len(raw) == expected, "Checkpoint tensor byte length mismatch")
    if not raw:
        return torch.empty(shape, dtype=dtype, device="cpu")
    tensor = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    return tensor.view(dtype).reshape(shape).clone()

def _encode(value):
    if isinstance(value, torch.Generator):
        if value.device.type != "cpu":
            raise ValueError("optimizer generator must be CPU")
        return {"type": "generator", "device": "cpu",
                "state": _encode(value.get_state())}
    if isinstance(value, torch.Tensor):
        return _encode_tensor_compact(value)
    if isinstance(value, float):
        if math.isnan(value):
            raise ValueError("NaN optimizer state is not checkpointable")
        if math.isinf(value):
            return {"type": "float", "value": "-inf" if value < 0 else "inf"}
        return {"type": "float", "value": value}
    if value is None or type(value) in (str, int, bool):
        return {"type": "scalar", "value": value}
    if isinstance(value, (list, tuple)):
        return {"type": "list" if isinstance(value, list) else "tuple",
                "items": [_encode(v) for v in value]}
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise ValueError("optimizer state dict keys must be strings")
        return {"type": "dict", "items": {k: _encode(v) for k, v in value.items()}}
    raise ValueError(f"unsupported optimizer state: {type(value).__name__}")

def _decode(value):
    _mapping(value, "Invalid optimizer checkpoint node")
    _require(isinstance(value.get("type"), str), "Missing checkpoint node type")
    kind = value["type"]

    if kind == "scalar":
        _keys(value, ("type", "value"))
        result = value["value"]
        _require(result is None or type(result) in (str, int, bool),
                 "Invalid checkpoint scalar")
        return result

    if kind == "float":
        _keys(value, ("type", "value"))
        number = value["value"]
        if number in ("inf", "-inf") and isinstance(number, str):
            return float(number)
        _require(type(number) is float and math.isfinite(number),
                 "Invalid checkpoint float")
        return number

    if kind == "tensor_b64":
        return _decode_tensor_compact(value)

    if kind == "tensor":
        _keys(value, ("type", "dtype", "data", "shape"))
        name = value["dtype"]
        _require(isinstance(name, str), "Invalid checkpoint tensor dtype")
        dtype = getattr(torch, name, None)
        _require(isinstance(dtype, torch.dtype),
                 "Unsupported checkpoint tensor dtype")
        shape = value["shape"]
        _require(isinstance(shape, (list, tuple)), "Invalid tensor shape")
        _require(all(type(d) is int and d >= 0 for d in shape),
                 "Invalid tensor shape")
        try:
            tensor = torch.tensor(value["data"], dtype=dtype, device="cpu")
            return tensor.reshape(tuple(shape))
        except Exception as exc:
            raise ValueError("Invalid checkpoint tensor") from exc

    if kind == "generator":
        _keys(value, ("type", "device", "state"))
        _require(value["device"] == "cpu", "Unsupported generator device")
        state = _decode(value["state"])
        _require(isinstance(state, torch.Tensor) and state.device.type == "cpu"
                 and state.dtype == torch.uint8 and state.ndim == 1,
                 "Invalid checkpoint generator state")
        try:
            generator = torch.Generator(device="cpu")
            generator.set_state(state)
            return generator
        except Exception as exc:
            raise ValueError("Invalid checkpoint generator state") from exc

    if kind in ("list", "tuple"):
        _keys(value, ("type", "items"))
        _require(isinstance(value["items"], list), "Invalid checkpoint items")
        items = [_decode(v) for v in value["items"]]
        return items if kind == "list" else tuple(items)

    if kind == "dict":
        _keys(value, ("type", "items"))
        items = _mapping(value["items"], "Invalid checkpoint dictionary")
        _require(all(isinstance(k, str) for k in items),
                 "Invalid checkpoint dictionary key")
        return {k: _decode(v) for k, v in items.items()}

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

    return {"schema_version": 2, "optimizer_class": cls.__name__,
            "fields": list(names), "state": state}


def _matches_template(value, template, name):
    if template is None:
        return
    if isinstance(template, torch.Generator):
        _require(isinstance(value, torch.Generator)
                 and value.device.type == template.device.type,
                 f"Invalid optimizer field type: {name}")
    elif isinstance(template, torch.Tensor):
        _require(isinstance(value, torch.Tensor)
                 and value.device.type == "cpu"
                 and value.dtype == template.dtype
                 and tuple(value.shape) == tuple(template.shape),
                 f"Invalid optimizer tensor field: {name}")
    else:
        _require(type(value) is type(template),
                 f"Invalid optimizer field type: {name}")


def restore_optimizer(optimizer, snapshot):
    cls = type(optimizer)
    _mapping(snapshot, "Invalid optimizer checkpoint")
    _require(cls in _FIELDS and snapshot.get("schema_version") == 2,
             "optimizer checkpoint class/schema mismatch")
    names = _COMMON + _FIELDS[cls]
    _require(snapshot.get("optimizer_class") == cls.__name__,
             "optimizer checkpoint class mismatch")
    _require(snapshot.get("fields") == list(names),
             "optimizer checkpoint field inventory mismatch")
    state = _mapping(snapshot.get("state"),
                     "Invalid optimizer checkpoint state")
    _require(set(state) == set(names),
             "optimizer checkpoint state inventory mismatch")

    restored = {}
    for name in names:
        _require(hasattr(optimizer, name),
                 f"optimizer missing required field: {name}")
        value = _decode(state[name])
        _matches_template(value, getattr(optimizer, name), name)
        if name in ("sigma", "best_fitness", "learning_rate",
                    "mueff", "cc", "cs", "c1", "cmu",
                    "damps", "chi_n"):
            _require(type(value) is float,
                     f"Invalid optimizer float field: {name}")
        restored[name] = value

    for name, value in restored.items():
        setattr(optimizer, name, value)
    return optimizer
# ---
