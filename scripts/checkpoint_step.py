"""Print a checkpoint's iteration and common_step_counter (for PUSH_PARENT_STEP)."""
import sys
import torch

ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=False)  # read the .pt file on CPU
state = (ckpt.get("infos") or {}).get("env_state", {})
print(f"iter={ckpt.get('iter')} common_step_counter={state.get('common_step_counter')}")
