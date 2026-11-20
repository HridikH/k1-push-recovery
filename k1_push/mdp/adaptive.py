"""Readiness-based push curriculum: the push only gets stronger once the robot survives it.

Two pieces work together:
- tracked_trunk_impulse: the same push as trunk_impulse, but it also counts, for every push,
  whether the robot survived it (no fall_over / illegal_contact within WINDOW_S after the push
  starts; time-outs don't count as falls).
- adaptive_push_curriculum: every dwell_steps, if at least min_pushes were counted, it moves the
  push one level up the ladder when survival >= up, one level down when survival < down, and
  otherwise stays. The level is saved to a JSON state file so 4 h job resumes continue from it.
"""
import json
from pathlib import Path
import torch
from .events import trunk_impulse

WINDOW_S = 2.0  # a fall this soon after a push counts against the push (same as the eval)


class tracked_trunk_impulse(trunk_impulse):
    """trunk_impulse plus per-push survival counts (n_survived, n_fell) for the curriculum."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._env = env
        n, dev = self._num_envs, self._device
        self._pending = torch.zeros(n, dtype=torch.bool, device=dev)  # pushed, outcome not known yet
        self._since = torch.zeros(n, device=dev)  # seconds since this env's last push started
        self.n_survived = torch.zeros((), device=dev)
        self.n_fell = torch.zeros((), device=dev)

    def clear_counts(self):
        self.n_survived.zero_()
        self.n_fell.zero_()

    def __call__(self, env, env_ids, *args, **kwargs):
        was_active = self._active.clone()
        super().__call__(env, env_ids, *args, **kwargs)
        self._since += self._step_dt
        survived = self._pending & (self._since > WINDOW_S)  # window over, still standing
        self.n_survived += survived.sum()
        self._pending &= ~survived
        new = self._active & ~was_active  # pushes that started this step
        self.n_survived += (new & self._pending).sum()  # previous push still pending: it survived
        self._pending |= new
        self._since[new] = 0.0

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        pending = self._pending[ids]
        if pending.any():
            fell = pending & self._env.termination_manager.terminated[ids] & (self._since[ids] <= WINDOW_S)
            self.n_fell += fell.sum()
            self.n_survived += (pending & ~fell).sum()
        self._pending[ids] = False
        super().reset(env_ids)


class adaptive_push_curriculum:
    """Move the push impulse range up/down a ladder based on measured push survival."""

    def __init__(self, cfg, env):
        p = cfg.params
        self._event_cfg = env.event_manager.get_term_cfg(p["event_name"])
        self._term = self._event_cfg.func
        assert isinstance(self._term, tracked_trunk_impulse), "needs tracked_trunk_impulse"
        self._ladder = [tuple(r) for r in p["ladder"]]
        self._path = Path(p["state_file"]) if p.get("state_file") else None
        self.level, self.history = int(p.get("start_level", 0)), []
        if self._path is not None and self._path.is_file():
            state = json.loads(self._path.read_text())
            self.level, self.history = int(state["level"]), list(state["history"])
        self._mark = None
        self._apply()

    def _apply(self):
        self._event_cfg.params["impulse_range"] = self._ladder[self.level]

    def _save(self):
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"level": self.level, "ladder": self._ladder,
                                   "history": self.history}, indent=1))
        tmp.replace(self._path)

    def __call__(self, env, env_ids, event_name, ladder, up, down, min_pushes, dwell_steps,
                 state_file="", start_level=0):
        del env_ids, event_name, ladder, state_file, start_level
        now = env.common_step_counter
        term = self._term
        # First call, or the step counter jumped (checkpoint loaded): start a fresh window.
        if self._mark is None or now < self._mark or now - self._mark > 100 * dwell_steps:
            self._mark = now
            term.clear_counts()
        total = term.n_survived + term.n_fell
        survival = term.n_survived / total.clamp(min=1)
        if now - self._mark >= dwell_steps and int(total.item()) >= min_pushes:
            rate, old = float(survival.item()), self.level
            if rate >= up and self.level < len(self._ladder) - 1:
                self.level += 1
            elif rate < down and self.level > 0:
                self.level -= 1
            self.history.append([int(now), old, self.level, round(rate, 4), int(total.item())])
            self._apply()
            self._save()
            self._mark = now
            term.clear_counts()
        lo, hi = self._ladder[self.level]
        return {"level": torch.tensor(float(self.level)), "impulse_hi": torch.tensor(float(hi)),
                "survival": survival.detach().clone()}
