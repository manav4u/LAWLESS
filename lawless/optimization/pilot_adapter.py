from lawless.world.config import EnvironmentConfig
from lawless.environment import reset, step
from lawless.controllers.memory import MemoryController
from lawless.optimization.evaluator import load_parameters




class PilotTimeout(TimeoutError):
    pass

class PilotAdapter:
    def __init__(self, deadline, max_steps=2400):
        self.deadline = deadline
        self.max_steps = int(max_steps)


    def check(self):
        if hasattr(self.deadline, "check"):
            self.deadline.check()
        elif self.deadline is not None:
            import time
            if time.time() >= float(self.deadline):
                raise PilotTimeout("UTC wall-clock deadline exceeded")

    def run_episode(self, vector, seed):
        self.check()
        config = EnvironmentConfig(seed=int(seed))
        config.validate()
        state, obs, _ = reset(config, num_worlds=1, num_agents=1)
        controller = MemoryController(seed=7)
        load_parameters(controller, vector)
        controller.reset_episode()
        success, steps = False, 0
        for _ in range(self.max_steps):
            self.check()
            actions = controller.act(obs)
            state, obs, reward, terminated, truncated, info = step(state, actions)
            steps += 1
            success |= bool(reward.reshape(-1)[0].item())

            if (bool(terminated.reshape(-1)[0].item())
                    or bool(truncated.reshape(-1)[0].item())):
                break
        self.check()
        return {
            "seed": int(seed),
            "success": bool(success),
            "steps": int(steps),
        }

    def evaluate(self, vector, seeds, accounting, completed_results,
                 on_episode_complete):
        expected = tuple(int(seed) for seed in seeds)
        completed = {
            int(item["seed"]): dict(item)
            for item in completed_results
        }
        if len(completed) != len(completed_results):
            raise ValueError("duplicate completed seed receipt")
        if not set(completed).issubset(expected):
            raise ValueError("checkpoint contains unexpected seed")

        details = []
        for seed in expected:
            self.check()
            if seed in completed:
                details.append(completed[seed])
                continue
            accounting.episode_start(seed)
            try:
                result = self.run_episode(vector, seed)
            except BaseException:
                accounting.abandon_interrupted_episode()
                raise
            receipt = accounting.episode_complete(result)
            on_episode_complete(receipt)
            details.append(result)

        if len(details) != len(expected):
            raise RuntimeError("candidate evaluation is incomplete")
        if {item["seed"] for item in details} != set(expected):
            raise RuntimeError("candidate seed coverage mismatch")
        score = sum(float(item["success"]) for item in details) / len(details)
        if not 0.0 <= score <= 1.0:
            raise ValueError("candidate fitness outside [0, 1]")
        return float(score), details




from lawless.optimization.pilot_accounting import (
    PilotAccounting, RecoveryAccounting,
)
