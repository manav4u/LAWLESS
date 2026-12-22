import pytest
import torch

from lawless.optimization.compare import build_optimizer
from lawless.optimization.pilot_optimizer_state import (
    snapshot_optimizer,
    restore_optimizer,
)


@pytest.fixture
def initial():
    return torch.zeros(8)


def make_optimizer(name, initial):
    return build_optimizer(name, initial.clone(), 6, 0.1, 7)


def make_midrun_snapshot(name, initial):
    optimizer = make_optimizer(name, initial)
    optimizer.ask()
    return optimizer, snapshot_optimizer(optimizer)

def assert_value_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        assert torch.equal(actual, expected)
    elif isinstance(expected, torch.Generator):
        assert torch.equal(actual.get_state(), expected.get_state())
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected)
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            assert_value_equal(left, right)
    elif isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_value_equal(actual[key], expected[key])
    else:
        assert actual == expected

@pytest.mark.parametrize("name", ["GA", "OpenAI-ES", "CMA-ES"])
def test_generator_state_roundtrip(name, initial):
    original, snapshot = make_midrun_snapshot(name, initial)
    expected = original.generator.get_state().clone()
    restored = make_optimizer(name, initial)

    restore_optimizer(restored, snapshot)

    assert torch.equal(expected, restored.generator.get_state())
    for field in snapshot["fields"]:
        assert_value_equal(
            getattr(restored, field),
            getattr(original, field),
        )

@pytest.mark.parametrize(
    "corrupt",
    [
        lambda s: s["state"].update(
            sigma={"type": "float", "value": "abc"}
        ),
        lambda s: s["state"].update(
            best_fitness={"type": "scalar", "value": {"a": 1}}
        ),
        lambda s: s["state"].update(
            center={"type": "scalar", "value": None}
        ),
        lambda s: s["state"]["center"].update(shape=[8, 1]),
        lambda s: s["state"].update(sigma={"value": 0.1}),
        lambda s: s["state"].update(sigma=["float", 0.1]),
    ],
    ids=[
        "invalid-float",
        "wrong-scalar-type",
        "none-center",
        "wrong-tensor-shape",
        "missing-node-type",
        "non-dict-node",
    ],
)
def test_rejects_corrupt_checkpoint(corrupt, initial):
    optimizer, snapshot = make_midrun_snapshot("GA", initial)
    corrupt(snapshot)

    with pytest.raises(ValueError):
        restore_optimizer(make_optimizer("GA", initial), snapshot)

@pytest.mark.parametrize("name", ["GA", "OpenAI-ES", "CMA-ES"])
def test_none_destination_accepts_checkpoint_value(name, initial):
    original, snapshot = make_midrun_snapshot(name, initial)
    restored = make_optimizer(name, initial)

    field = "pending_eps" if name == "OpenAI-ES" else "pending"
    assert getattr(restored, field) is None

    expected = getattr(original, field)
    assert expected is not None

    restore_optimizer(restored, snapshot)

    assert_value_equal(getattr(restored, field), expected)


def test_rejected_checkpoint_does_not_mutate_destination(initial):
    original, snapshot = make_midrun_snapshot("GA", initial)
    restored = make_optimizer("GA", initial)
    before = restored.center.clone()

    snapshot["state"]["center"] = {
        "type": "scalar",
        "value": None,
    }

    with pytest.raises(ValueError):
        restore_optimizer(restored, snapshot)

    assert torch.equal(restored.center, before)
