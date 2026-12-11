import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from scripts.sweep_worker import claim


def test_concurrent_workers_never_claim_the_same_job(tmp_path):
    jobs = []
    for i in range(12):
        status = tmp_path / f"job{i}.json"
        status.write_text(json.dumps({"state": "completed" if i == 0 else "queued"}))
        jobs.append({"name": str(i), "status": str(status)})
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(jobs))
    with ThreadPoolExecutor(max_workers=4) as pool:
        claimed = list(pool.map(lambda gpu: claim(plan, gpu % 4), range(15)))
    names = [j["name"] for j in claimed if j]
    assert len(names) == 11 and len(set(names)) == 11
    assert "0" not in names
    assert claim(plan, 0) is None
