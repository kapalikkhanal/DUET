import copy
import os

import wandb

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import (
  attach_metadata_to_onnx,
  get_base_metadata,
)
from mjlab.rl.runner import MjlabOnPolicyRunner


class VelocityOnPolicyRunner(MjlabOnPolicyRunner):
  env: RslRlVecEnvWrapper

  def __init__(self, env, train_cfg: dict, log_dir=None, device: str = "cpu"):
    # Enable left-right mirror symmetry augmentation (symmetric, non-limping gait).
    # mjlab's RslRlPpoAlgorithmCfg doesn't expose symmetry, so inject it into the
    # algorithm cfg dict here; rsl_rl's construct_algorithm picks it up.
    # Deep-copy first: rsl_rl stores the live env in symmetry_cfg["_env"], and the
    # caller's dict is later dumped to agent.yaml -- mutating it would make that
    # dump fail (cannot serialize the MjSpec).
    train_cfg = copy.deepcopy(train_cfg)
    train_cfg.setdefault("algorithm", {})["symmetry_cfg"] = {
      "use_data_augmentation": True,
      "use_mirror_loss": False,
      "data_augmentation_func": (
        "src.tasks.loco_manip.mdp.symmetry:mirror_g1_obs_actions"
      ),
    }
    super().__init__(env, train_cfg, log_dir, device)

  def save(self, path: str, infos=None):
    super().save(path, infos)
    policy_path = path.split("model")[0]
    filename = "policy.onnx"
    self.export_policy_to_onnx(policy_path, filename)
    run_name: str = (
      wandb.run.name if self.logger.logger_type == "wandb" and wandb.run else "local"
    )  # type: ignore[assignment]
    onnx_path = os.path.join(policy_path, filename)
    metadata = get_base_metadata(self.env.unwrapped, run_name)
    attach_metadata_to_onnx(onnx_path, metadata)
    if self.logger.logger_type in ["wandb"]:
      wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))
