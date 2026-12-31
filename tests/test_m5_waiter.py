from __future__ import annotations

import pytest

from metattt.scripts.wait_and_run_m5_registered_study import selected_gpu_ids


def test_m5_waiter_accepts_only_the_requested_gpu_count() -> None:
    assert selected_gpu_ids(5, "3,4,5,6,7") == (3, 4, 5, 6, 7)


@pytest.mark.parametrize("gpu_ids", ["", "3,3", "-1,3", "3,8", "3"])
def test_m5_waiter_rejects_unsafe_gpu_id_lists(gpu_ids: str) -> None:
    with pytest.raises(ValueError):
        selected_gpu_ids(2, gpu_ids)
