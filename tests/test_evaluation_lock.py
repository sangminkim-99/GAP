from gap.locking import try_file_lock
from scripts.eval_queue import complete


def test_condition_can_be_owned_by_only_one_worker(tmp_path):
    path = tmp_path / "condition.lock"
    with try_file_lock(path) as first:
        assert first
        with try_file_lock(path) as second:
            assert not second
    with try_file_lock(path) as third:
        assert third


def test_incomplete_result_cannot_be_mistaken_for_finished(tmp_path):
    path = tmp_path / "result.json"
    assert not complete(path)
    path.write_text('{"complete":')
    assert not complete(path)
    path.write_text('{"complete": false}')
    assert not complete(path)
    path.write_text('{"complete": true}')
    assert complete(path)
