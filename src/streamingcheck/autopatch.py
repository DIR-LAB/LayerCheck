
import importlib.util, sys, types
from packaging import version

def _load_module_from_path(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def enable_autopatch(*, expected_ds:str|None=None,
                     patch_ds:bool=False, verbose:bool=True):
    # Version guards
    import torch, transformers
    assert version.parse(torch.__version__).base_version == expected_torch,         f"torch {torch.__version__} != {expected_torch}"
    # assert version.parse(transformers.__version__).base_version == expected_hf,         f"transformers {transformers.__version__} != {expected_hf}"

    # # Patch Trainer.save_model
    # try:
    #     from transformers import Trainer
    #     from importlib import resources
    #     import os
    #     base = os.path.dirname(__file__)
    #     vendor = os.path.join(base, "vendor")
    #     user_trainer = _load_module_from_path(os.path.join(vendor, "user_transformers_trainer.py"),
    #                                           "streamingcheck.vendor.user_trainer")
    #     if hasattr(user_trainer, "Trainer") and hasattr(user_trainer.Trainer, "save_model"):
    #         Trainer.save_model = user_trainer.Trainer.save_model
    #         if verbose: print("[StreamingCheck] Patched transformers.Trainer.save_model from vendor.")
    # except Exception as e:
    #     if verbose: print("[StreamingCheck] Trainer patch skipped:", e)

    # # Patch TrainerCallback.on_step_end (best-effort)
    # try:
    #     from transformers import TrainerCallback
    #     user_tc = _load_module_from_path(os.path.join(vendor, "user_transformers_trainer_callback.py"),
    #                                      "streamingcheck.vendor.user_trainer_callback")
    #     if hasattr(user_tc, "TrainerCallback") and hasattr(user_tc.TrainerCallback, "on_step_end"):
    #         TrainerCallback.on_step_end = user_tc.TrainerCallback.on_step_end
    #         if verbose: print("[StreamingCheck] Patched transformers.TrainerCallback.on_step_end from vendor.")
    # except Exception as e:
    #     if verbose: print("[StreamingCheck] TrainerCallback patch skipped:", e)

    # # Optional: patch torch.optim.Adam globally
    # if patch_adam:
    #     try:
    #         import torch.optim as optim
    #         user_adam = _load_module_from_path(os.path.join(vendor, "user_torch_adam.py"),
    #                                            "streamingcheck.vendor.user_adam")
    #         if hasattr(user_adam, "Adam"):
    #             optim.Adam = user_adam.Adam
    #             if verbose: print("[StreamingCheck] Replaced torch.optim.Adam with vendor.Adam.")
    #     except Exception as e:
    #         if verbose: print("[StreamingCheck] Adam patch skipped:", e)

    # Optional: DeepSpeed patch
    if patch_ds and expected_ds is not None:
        try:
            import deepspeed
            assert version.parse(deepspeed.__version__).base_version == expected_ds,                 f"deepspeed {deepspeed.__version__} != {expected_ds}"
            try:
                from deepspeed.runtime.engine import DeepSpeedEngine as _DSE
            except Exception:
                from deepspeed import DeepSpeedEngine as _DSE
            user_eng = _load_module_from_path(os.path.join(vendor, "user_deepspeed_engine.py"),
                                              "streamingcheck.vendor.user_deepspeed_engine")
            if hasattr(user_eng, "DeepSpeedEngine") and hasattr(user_eng.DeepSpeedEngine, "_save_zero_checkpoint"):
                _DSE._save_zero_checkpoint = user_eng.DeepSpeedEngine._save_zero_checkpoint
                if verbose: print("[StreamingCheck] Patched DeepSpeedEngine._save_zero_checkpoint from vendor.")
        except Exception as e:
            if verbose: print("[StreamingCheck] DeepSpeed patch skipped:", e)
