"""Throttle upstream resume snapshots without changing training or named checkpoints."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import time


@contextmanager
def checkpoint_cadence(train_utils, every=10):
    if every < 1:
        raise ValueError("Checkpoint interval must be positive")
    original_save, original_copy = train_utils.save_model, shutil.copyfile
    skipped_pair = None

    def save(*args, **kwargs):
        nonlocal skipped_pair
        # The pinned upstream trainer invokes save_model with keyword arguments.
        path = Path(kwargs["ckpt_path"])
        epoch = kwargs["variable_state"]["epoch"]
        final = kwargs["config"].train.num_epochs
        if path.name == "last.pth":
            skipped_pair = (str(path), str(path.with_name("last_bak.pth")))
            if epoch != 1 and epoch != final and epoch % every:
                print(f"GAP: skip resume snapshot at epoch {epoch} (interval={every})", flush=True)
                return
            skipped_pair = None
        start = time.perf_counter()
        result = original_save(*args, **kwargs)
        print(f"GAP: checkpoint {path.name}, epoch={epoch}, seconds={time.perf_counter()-start:.3f}", flush=True)
        return result

    def copy(src, dst, *args, **kwargs):
        if skipped_pair == (str(src), str(dst)):
            return dst
        return original_copy(src, dst, *args, **kwargs)

    train_utils.save_model, shutil.copyfile = save, copy
    try:
        yield
    finally:
        train_utils.save_model, shutil.copyfile = original_save, original_copy
