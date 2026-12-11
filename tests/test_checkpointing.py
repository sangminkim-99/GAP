import shutil
from types import SimpleNamespace
import pytest
from gap.checkpointing import checkpoint_cadence


def test_skip_only_resume_snapshot_and_its_matching_backup(tmp_path):
    writes = []
    def save(**kwargs):
        writes.append(kwargs["ckpt_path"])
        kwargs["ckpt_path"].write_text(str(kwargs["variable_state"]["epoch"]))
    utils = SimpleNamespace(save_model=save)
    original_copy = shutil.copyfile
    config = SimpleNamespace(train=SimpleNamespace(num_epochs=23))
    last, backup = tmp_path / "last.pth", tmp_path / "last_bak.pth"
    with checkpoint_cadence(utils, every=10):
        for epoch in [1, 2, 9, 10, 11, 23]:
            utils.save_model(ckpt_path=last, variable_state={"epoch": epoch}, config=config)
            shutil.copyfile(str(last), str(backup))
            expected = 1 if epoch < 10 else 10 if epoch < 23 else 23
            assert last.read_text() == backup.read_text() == str(expected)
        named = tmp_path / "model_epoch_11.pth"
        utils.save_model(ckpt_path=named, variable_state={"epoch": 11}, config=config)
        assert named.read_text() == "11"
        source = tmp_path / "unrelated"; source.write_text("copy normally")
        shutil.copyfile(source, tmp_path / "other")
        assert (tmp_path / "other").read_text() == "copy normally"
    assert utils.save_model is save and shutil.copyfile is original_copy
    assert len(writes) == 4


def test_restore_hooks_on_error():
    utils = SimpleNamespace(save_model=lambda **kwargs: None)
    save, copy = utils.save_model, shutil.copyfile
    with pytest.raises(RuntimeError), checkpoint_cadence(utils):
        raise RuntimeError("test")
    assert utils.save_model is save and shutil.copyfile is copy
