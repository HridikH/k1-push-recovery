"""Curriculum terms mjlab doesn't provide (it has reward and termination curricula only)."""
import warnings
import torch


class event_param_curriculum:
    """Set an event term's params in stages, by training steps counted from start_step.

    Checkpoints restore env.common_step_counter, so a fine-tune from HW3 starts at HW3's total
    steps. start_step is the parent checkpoint's counter: every job in a run (including 4 h
    wall-time resumes) shares it, so the ramp starts at 0 on the fine-tune and continues on
    resumes. One step = one env step (24 per PPO iteration).
    """

    def __init__(self, cfg, env):
        self._term_cfg = env.event_manager.get_term_cfg(cfg.params["event_name"])
        stages, start = cfg.params["stages"], cfg.params.get("start_step", 0)
        steps = [s["step"] for s in stages]
        assert steps == sorted(steps) and steps[0] == 0, "stages must start at 0 and increase"
        for stage in stages:
            unknown = stage["params"].keys() - self._term_cfg.params.keys()
            assert not unknown, f"unknown event params {unknown}"
        self._warned = start != 0

    def __call__(self, env, env_ids, event_name, stages, start_step=0):
        del env_ids
        steps = max(env.common_step_counter - start_step, 0)
        stage = max(i for i, s in enumerate(stages) if steps >= s["step"])
        # Counter is 0 before the checkpoint loads; a big jump on the first real call with
        # start_step unset means the ramp would skip straight to the last stage.
        if not self._warned and env.common_step_counter > 0:
            self._warned = True
            if stage == len(stages) - 1:
                warnings.warn(f"{event_name} curriculum starts at its last stage: set start_step "
                              "to the parent checkpoint's common_step_counter")
        self._term_cfg.params.update(stages[stage]["params"])
        return {"stage": torch.tensor(stage), "steps": torch.tensor(steps)}  # wrap ints as tensors for W&B
