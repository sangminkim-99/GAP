import json
from scripts.export_dashboard import read_history


def test_history_uses_last_epoch_record_and_tolerates_partial_write(tmp_path):
    path = tmp_path/'logs.json.txt'
    rows = [dict(epoch=0, global_step=0, train_loss=1.0, lr=0.001),
            dict(epoch=0, global_step=112, train_loss=0.5, lr=0.0009),
            dict(epoch=1, global_step=113, train_loss=0.3, lr=0.0008)]
    path.write_text('\n'.join(map(json.dumps, rows))+'\n{"epoch":')
    points = read_history(path)
    assert [(p['epoch'], p['step'], p['loss']) for p in points] == [(1,113,0.5),(2,114,0.3)]
    assert read_history(tmp_path/'not-yet-started.jsonl') == []
