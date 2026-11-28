def test_generator_state_roundtrip():
    import torch
    from lawless.optimization.compare import build_optimizer
    from lawless.optimization.pilot_optimizer_state import (
        snapshot_optimizer, restore_optimizer,
    )


    initial = torch.zeros(8)
    for name in ("GA", "OpenAI-ES", "CMA-ES"):
        original = build_optimizer(name, initial.clone(), 6, 0.1, 7)
        original.ask()
        snapshot = snapshot_optimizer(original)


        expected = original.generator.get_state().clone()
        restored = build_optimizer(name, initial.clone(), 6, 0.1, 7)
        restore_optimizer(restored, snapshot)


        assert torch.equal(expected, restored.generator.get_state())
