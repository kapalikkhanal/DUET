"""Command terms specific to the loco-manipulation task."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
  import viser

  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["BaseHeightCommandCfg", "BaseHeightCommand"]


@dataclass(kw_only=True)
class BaseHeightCommandCfg(CommandTermCfg):
  """Command for a target base (pelvis) height above the feet.

  Lets the policy squat to reach low objects while staying balanced. The target
  is an absolute height in meters, sampled uniformly within ``height_range`` and
  held until resampled. In the viewer it can be driven interactively with a
  slider (the sim analog of a gamepad squat/stand control).
  """

  entity_name: str = "robot"
  height_range: tuple[float, float] = (0.20, 0.78)

  # HOMIE-style velocity/height decoupling: a squat is only commanded while the
  # robot is (near) standing still. When a walking velocity is commanded the
  # height target is forced to the standing height. This keeps the task in the
  # feasible/intended regime (walk -> stop -> squat -> pick) instead of asking
  # the robot to walk while deep-squatting.
  velocity_command_name: str = "twist"
  velocity_threshold: float = 0.1

  # Squat-depth curriculum: the squat floor starts shallow and deepens to the
  # full height_range[0] over ``floor_curriculum_steps`` policy steps. This is
  # essential when the floor is near the kinematic limit (e.g. 0.18 m) -- the
  # policy masters easy/shallow squats first, then progressively deeper ones,
  # instead of facing the hardest depth from iteration 0. Set the start equal to
  # height_range[0] to disable the curriculum.
  floor_curriculum_start: float = 0.45
  floor_curriculum_steps: int = 100_000

  def build(self, env: ManagerBasedRlEnv) -> BaseHeightCommand:
    return BaseHeightCommand(self, env)


class BaseHeightCommand(CommandTerm):
  cfg: BaseHeightCommandCfg

  def __init__(self, cfg: BaseHeightCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._height = torch.zeros(self.num_envs, 1, device=self.device)
    # Per-env sampled squat target (applied only while standing still).
    self._squat_target = torch.full(
      (self.num_envs, 1), cfg.height_range[1], device=self.device
    )
    # Policy-step counter driving the squat-depth curriculum.
    self._step_count = 0
    # GUI state (set in create_gui, used in compute).
    self._gui_enabled = None
    self._gui_slider = None
    self._gui_get_env_idx: Callable[[], int] | None = None

  @property
  def command(self) -> torch.Tensor:
    return self._height

  @property
  def current_floor(self) -> float:
    """Squat floor at the current training step (ramps start -> height_range[0])."""
    lo = self.cfg.height_range[0]
    start = self.cfg.floor_curriculum_start
    frac = min(1.0, self._step_count / max(self.cfg.floor_curriculum_steps, 1))
    return start + frac * (lo - start)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    lo = self.current_floor
    hi = self.cfg.height_range[1]
    self._squat_target[env_ids] = torch.empty(
      len(env_ids), 1, device=self.device
    ).uniform_(lo, hi)

  def _update_command(self) -> None:
    # Squat only when (near) standing still; otherwise command standing height.
    standing_height = self.cfg.height_range[1]
    twist = self._env.command_manager.get_command(self.cfg.velocity_command_name)
    if twist is None:
      self._height[:] = self._squat_target
      return
    speed = torch.norm(twist[:, :3], dim=1, keepdim=True)
    moving = speed > self.cfg.velocity_threshold
    self._height = torch.where(
      moving, torch.full_like(self._squat_target, standing_height), self._squat_target
    )

  def _update_metrics(self) -> None:
    pass

  # GUI: interactive squat/stand control (mirrors the velocity joystick).

  def create_gui(
    self,
    name: str,
    server: "viser.ViserServer",
    get_env_idx: Callable[[], int],
  ) -> None:
    lo, hi = self.cfg.height_range
    with server.gui.add_folder(name.capitalize()):
      enabled = server.gui.add_checkbox("Enable", initial_value=False)
      slider = server.gui.add_slider(
        "height",
        min=lo,
        max=hi,
        step=0.01,
        initial_value=hi,
      )
    self._gui_enabled = enabled
    self._gui_slider = slider
    self._gui_get_env_idx = get_env_idx

  def compute(self, dt: float) -> None:
    self._step_count += 1
    super().compute(dt)
    if self._gui_enabled is not None and self._gui_enabled.value:
      assert self._gui_get_env_idx is not None and self._gui_slider is not None
      idx = self._gui_get_env_idx()
      self._height[idx, 0] = self._gui_slider.value
