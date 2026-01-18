"""
Patch to allow loading optimizer state with different number of parameter groups
"""
import torch
from torch.optim import Optimizer

original_load_state_dict = Optimizer.load_state_dict

def flexible_load_state_dict(self, state_dict):
    """
    Modified load_state_dict that tries to match parameter groups flexibly
    """
    groups = self.param_groups
    saved_groups = state_dict['param_groups']

    # If the number of groups matches, use original method
    if len(groups) == len(saved_groups):
        return original_load_state_dict(self, state_dict)

    print(f"[WARNING] Parameter group count mismatch: "
          f"current={len(groups)}, saved={len(saved_groups)}")
    print("[INFO] Attempting flexible parameter group matching...")

    # Try to match groups by layer ID if available
    current_groups_by_layer = {}
    for i, group in enumerate(groups):
        layer_id = group.get('layer', f'_no_layer_{i}')
        param_group_id = group.get('param_group_id', i)
        key = (layer_id, group.get('weight_decay', 0.0))
        current_groups_by_layer[key] = (i, group)

    saved_groups_by_layer = {}
    for i, group in enumerate(saved_groups):
        layer_id = group.get('layer', f'_no_layer_{i}')
        param_group_id = group.get('param_group_id', i)
        key = (layer_id, group.get('weight_decay', 0.0))
        saved_groups_by_layer[key] = (i, group)

    # Create mapping
    param_mapping = {}
    matched = 0
    for key, (curr_idx, curr_group) in current_groups_by_layer.items():
        if key in saved_groups_by_layer:
            saved_idx, saved_group = saved_groups_by_layer[key]
            # Map params from saved group to current group
            for p_curr, p_saved in zip(curr_group['params'], saved_group['params']):
                param_mapping[id(p_curr)] = p_saved
            matched += 1

    print(f"[INFO] Matched {matched}/{len(groups)} parameter groups")

    # Load state for matched parameters
    if 'state' in state_dict:
        for param_id, param_state in state_dict['state'].items():
            # Find the parameter in current optimizer
            for group in groups:
                for p in group['params']:
                    if id(p) in param_mapping and param_mapping[id(p)] == param_id:
                        self.state[p] = param_state
                        break

    print("[INFO] Optimizer state loaded with flexible matching")
    return

def apply_optimizer_load_patch():
    """Apply the flexible load_state_dict patch"""
    Optimizer.load_state_dict = flexible_load_state_dict
    print("[INFO] Applied flexible optimizer load_state_dict patch")
