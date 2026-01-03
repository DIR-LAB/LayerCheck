import importlib.util
import os
import sys
import types
from packaging import version


def _load_module_from_path(path, name):
    """Load a Python module from a file path."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def enable_autopatch(
    *,
    expected_torch: str | None = None,
    expected_ds: str | None = None,
    patch_ds: bool = False,
    verbose: bool = True,
):
    """
    Enable autopatch for DeepSpeed integration.

    Args:
        expected_torch: Expected PyTorch version (e.g., "2.1.0"). If None, skip version check.
        expected_ds: Expected DeepSpeed version (e.g., "0.12.0"). Required if patch_ds=True.
        patch_ds: Whether to patch DeepSpeed engine.
        verbose: Whether to print patch status messages.
    """
    import torch

    # Version guards
    if expected_torch is not None:
        actual_torch = version.parse(torch.__version__).base_version
        if actual_torch != expected_torch:
            msg = f"torch {torch.__version__} != {expected_torch}"
            if verbose:
                print(f"[StreamingCheck] Warning: {msg}")
            # Don't assert, just warn - version mismatches may still work

    # Optional: DeepSpeed patch
    if patch_ds:
        if expected_ds is None:
            if verbose:
                print("[StreamingCheck] DeepSpeed patch skipped: expected_ds not specified")
            return False

        try:
            import deepspeed

            # Check DeepSpeed version
            actual_ds = version.parse(deepspeed.__version__).base_version
            if actual_ds != expected_ds:
                if verbose:
                    print(f"[StreamingCheck] Warning: deepspeed {deepspeed.__version__} != {expected_ds}")

            # Import DeepSpeedEngine
            try:
                from deepspeed.runtime.engine import DeepSpeedEngine as _DSE
            except Exception:
                from deepspeed import DeepSpeedEngine as _DSE

            # Load vendor module
            base = os.path.dirname(__file__)
            vendor = os.path.join(base, "vendor")
            user_eng = _load_module_from_path(
                os.path.join(vendor, "user_deepspeed_engine.py"),
                "streamingcheck.vendor.user_deepspeed_engine",
            )

            # Apply patch
            if hasattr(user_eng, "DeepSpeedEngine") and hasattr(
                user_eng.DeepSpeedEngine, "_save_zero_checkpoint"
            ):
                _DSE._save_zero_checkpoint = user_eng.DeepSpeedEngine._save_zero_checkpoint
                if verbose:
                    print("[StreamingCheck] Patched DeepSpeedEngine._save_zero_checkpoint from vendor.")
                return True
            else:
                if verbose:
                    print("[StreamingCheck] DeepSpeed patch skipped: method not found in vendor module")
                return False

        except Exception as e:
            if verbose:
                print(f"[StreamingCheck] DeepSpeed patch skipped: {e}")
            return False

    return True
