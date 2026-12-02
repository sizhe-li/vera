"""is_rank_zero reads the process rank each time it is checked."""
import os
import subprocess
import sys


def test_is_rank_zero_follows_the_lightning_rank(monkeypatch):
    from lightning.pytorch.utilities.rank_zero import rank_zero_only
    from vera.utils.distributed_utils import is_rank_zero

    monkeypatch.setattr(rank_zero_only, "rank", 1)
    assert not is_rank_zero and not is_rank_zero()
    monkeypatch.setattr(rank_zero_only, "rank", 0)
    assert is_rank_zero and is_rank_zero()


def test_is_rank_zero_follows_the_rank_environment_variable():
    code = "from vera.utils.distributed_utils import is_rank_zero; print(bool(is_rank_zero))"
    for rank, expected in (("0", "True"), ("1", "False")):
        env = {**os.environ, "RANK": rank}
        out = subprocess.run([sys.executable, "-c", code], check=True, env=env, capture_output=True, text=True)
        assert out.stdout.strip().splitlines()[-1] == expected
