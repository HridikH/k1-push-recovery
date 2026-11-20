"""Push events for the push-trained tasks."""
import math
import torch
from mjlab.envs.mdp.events import apply_body_impulse
from mjlab.utils.lab_api.math import quat_apply, sample_uniform, yaw_quat

ARROW_M_PER_NS = 0.02  # viewer arrow length per N·s of impulse (50 N·s = 1 m)
CONTACT_RGBA = (1.0, 0.85, 0.1, 1.0)  # yellow dot where the push lands
PUSH_LOGS = ("push_size", "push_impulse", "push_direction", "push_height", "push_side")


class trunk_impulse(apply_body_impulse):
    """Stick-like push on the trunk: one force arrow held for a short time, then a cooldown.

    Each push samples an impulse (N·s) and a duration, and pushes with force = impulse /
    duration, so the impulse (what decides a fall) is what's ramped and reported. Direction is
    relative to the robot's heading, tilt is up/down, and the contact point is above and
    beside the trunk CoM. Timers and reset come from mjlab's apply_body_impulse. impulse_range
    is read on every call, so a curriculum can ramp it; cooldown_s is fixed at init (parent).

    The current push is kept per env for the metrics in metrics.py (0 between pushes):
    push_size (N), push_impulse (N·s), push_direction (deg the force points, 0 = forward,
    90 = left), push_height and push_side (cm from the trunk CoM, side + = left of the push).
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        for name in PUSH_LOGS:
            setattr(self, name, torch.zeros(self._num_envs, device=self._device))  # one 0 per env
        self._contact_w = torch.zeros((self._num_envs, 3), device=self._device)  # offset from CoM

    def _clear(self, ids):
        for name in PUSH_LOGS:
            getattr(self, name)[ids] = 0.0

    def __call__(self, env, env_ids, impulse_range, duration_s, cooldown_s, asset_cfg,
                 tilt_deg=(-20.0, 20.0), height_range=(0.0, 0.12), lateral_range=(-0.07, 0.07)):
        del env, env_ids, asset_cfg, cooldown_s  # unused at call time, as in the parent
        dev, dt = self._device, self._step_dt

        # Timers, same as the parent: end finished pushes, then find envs due for a new one.
        self._time_remaining[self._active] -= dt
        expired = self._active & (self._time_remaining <= 0)
        if expired.any():  # True if at least one env's push just ended
            ids = expired.nonzero(as_tuple=False).squeeze(-1)  # indices of those envs, as a 1D list
            zeros = torch.zeros((len(ids), self._num_bodies, 3), device=dev)  # all-zero force/torque
            self._asset.write_external_wrench_to_sim(zeros, zeros, env_ids=ids, body_ids=self._body_ids)
            self._active[ids] = False
            self._time_remaining[ids] = 0.0
            self._interval_time_left[ids] = self._sample_cooldown(len(ids))
            self._clear(ids)
        self._interval_time_left -= dt
        due = (~self._active) & (self._interval_time_left <= 0)
        if not due.any():  # nobody is due for a push this step
            return
        ids = due.nonzero(as_tuple=False).squeeze(-1)  # indices of envs that get pushed now
        n = len(ids)

        # Size: impulse and duration, then force = impulse / duration.
        impulse = sample_uniform(*impulse_range, n, dev)  # one random impulse per env (N·s)
        duration = sample_uniform(*duration_s, n, dev)  # random push length (s)
        size = impulse / duration  # force (N)

        # Direction around the robot, and tilt.
        direction = torch.rand(n, device=dev) * 2 * math.pi  # random angle 0-2π (0-360°) per env
        tilt = torch.deg2rad(sample_uniform(*tilt_deg, n, dev))  # random tilt, degrees -> radians
        unit = torch.stack(  # glue x, y, z into one (n, 3) array of length-1 arrows
            (tilt.cos() * direction.cos(), tilt.cos() * direction.sin(), tilt.sin()), dim=-1)
        heading = yaw_quat(self._asset.data.root_link_quat_w[ids])  # robot's facing, ignoring lean
        force_w = quat_apply(heading, unit) * size[:, None]  # rotate to world frame, scale by size

        # Contact point: height above the CoM, plus a sideways shift perpendicular to the push.
        side = torch.stack(  # flat length-1 arrow, 90° left of the push direction
            (-direction.sin(), direction.cos(), torch.zeros_like(direction)), dim=-1)
        up = torch.tensor((0.0, 0.0, 1.0), device=dev).expand(n, 3)  # "straight up" arrow, one per env
        height = sample_uniform(*height_range, n, dev)  # random height above trunk CoM (m)
        lateral = sample_uniform(*lateral_range, n, dev)  # random sideways shift (m)
        offset = height[:, None] * up + lateral[:, None] * side  # contact point, robot frame
        offset_w = quat_apply(heading, offset)  # contact point, rotated to world frame
        torque_w = torch.cross(offset_w, force_w, dim=-1)  # twist = offset × force

        # Apply (MuJoCo applies it at the body CoM, plus the torque), then start the timers.
        self._asset.write_external_wrench_to_sim(
            force_w[:, None], torque_w[:, None], env_ids=ids, body_ids=self._body_ids)  # add body axis
        self._time_remaining[ids] = duration
        self._active[ids] = True
        self._interval_time_left[ids] = self._sample_cooldown(n)
        self.push_size[ids] = size
        self.push_impulse[ids] = impulse
        self.push_direction[ids] = torch.rad2deg(direction)  # radians -> degrees
        self.push_height[ids] = height * 100  # m -> cm
        self.push_side[ids] = lateral * 100
        self._contact_w[ids] = offset_w

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self._clear(slice(None) if env_ids is None else env_ids)

    def debug_vis(self, visualizer):
        """Viewer arrow for each active push, ending at a yellow dot where it lands.

        Arrow length is the impulse, 2 cm per N·s (50 N·s = 1 m).
        """
        if not self._active.any():  # no push on anywhere
            return
        viz = self._viz_cfg
        wrench = self._asset.data.body_external_wrench  # (envs, bodies, 6): force, torque
        com = self._asset.data.body_com_pos_w  # (envs, bodies, 3) CoM positions
        body = self._body_ids[0]
        for i in visualizer.get_env_indices(self._num_envs):
            if not self._active[i]:
                continue
            force = wrench[i, body, :3]
            arrow = force / force.norm() * self.push_impulse[i] * ARROW_M_PER_NS  # unit arrow × length
            tip = com[i, body] + self._contact_w[i]  # contact point
            visualizer.add_arrow(start=(tip - arrow).cpu().numpy(), end=tip.cpu().numpy(),
                                 color=viz.rgba, width=viz.width)  # .cpu().numpy(): to plain numbers
            visualizer.add_sphere(center=tip.cpu().numpy(), radius=0.02, color=CONTACT_RGBA)
