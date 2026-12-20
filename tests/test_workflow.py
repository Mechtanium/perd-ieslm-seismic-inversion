"""The operations of workflow.py, called as PERD calls them."""

import asyncio

import pytest

import workflow


def collect(stream):
    async def run():
        return [item async for item in stream]

    return asyncio.run(run())


def test_the_operations_are_registered():
    assert sorted(workflow.workflow.ops) == ["battery", "compare", "example", "forward", "invert"]


def test_compare_streams_scores_profiles_and_misfits():
    rows = collect(workflow.compare(target="well", prior="reference", ensemble_size=500, seed=42))
    types = workflow.workflow.ops["compare"].output_item_types
    assert all(tuple(type(v) for v in row) == types for row in rows)
    scores = {(r[1], r[2]): r for r in rows if r[0] == "score"}
    assert len(scores) == 12
    assert scores[("ES-MDA", "Vp")][4] == pytest.approx(0.14962876155318466, rel=1e-8)
    assert scores[("iES-LM", "Vp")][4] == pytest.approx(0.15576652976051078, rel=1e-8)
    assert sum(r[0] == "profile" for r in rows) == 3 * 99
    assert rows[-1][0] == "done" and rows[-1][3] == 1


def test_battery_streams_progress_and_a_summary():
    rows = collect(workflow.battery(seeds=3, ensemble_size=100))
    types = workflow.workflow.ops["battery"].output_item_types
    assert all(tuple(type(v) for v in row) == types for row in rows)
    assert [r[3] for r in rows if r[0] == "progress"] == [1, 2, 3]
    summary = [r for r in rows if r[0] == "summary"]
    assert len(summary) == 12 and all(r[5] <= r[4] <= r[6] for r in summary)


def test_invert_runs_on_the_bundled_example():
    text = asyncio.run(workflow.invert(ensemble_size=200))
    lines = text.splitlines()
    assert lines[0].startswith("time,Vp_mean") and len(lines) == 100


def test_forward_and_example_return_tables():
    traces = asyncio.run(workflow.forward())
    assert traces.splitlines()[0] == "time,15,30,45" and len(traces.splitlines()) == 99
    assert workflow.example("prior").startswith("time,vp,vs,rho")
    assert workflow.example("seismic").startswith("time,15,30,45")
    with pytest.raises(ValueError, match="kind"):
        workflow.example("nothing")


def test_bad_arguments_raise_value_errors():
    with pytest.raises(ValueError, match="seeds"):
        collect(workflow.battery(seeds=0))
    with pytest.raises(ValueError, match="target"):
        collect(workflow.compare(target="moon"))
    with pytest.raises(ValueError, match="angles"):
        collect(workflow.compare(angles="a,b"))
