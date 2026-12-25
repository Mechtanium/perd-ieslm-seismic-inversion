"""A file of the user's, from the button on the page to the answers of the operation."""

import asyncio
import inspect
import json

import pytest
from perd_worker import WorkflowData
from perdlit._context import RunTable, Session, UploadedFile
from perdlit._script import ScriptRunner

import workflow
import ensemble_inversion as ei
from user_files import records_of

def files():
    return {"prior_data": records_of(ei.example_prior_csv()), "seismic_data": records_of(ei.example_seismic_csv())}


def arguments():
    return files()


def answers(call, count=6):
    """The first answers of an operation."""

    async def collect():
        found = call()
        if inspect.isawaitable(found):
            found = await found
        if hasattr(found, "__aiter__"):
            out = []
            async for item in found:
                out.append(item)
                if len(out) == count:
                    await found.aclose()
                    break
            return out
        return found

    return asyncio.run(collect())


def render(files, clicked=None):
    """The page with these files chosen, and its operations started by a click."""
    session = Session(id="s", values={})
    session.uploads = {f"k_{key}": UploadedFile(f"{key}.json", "application/json", json.dumps(content).encode()) for key, content in files.items()}
    page = ScriptRunner("page").run(session, RunTable(), clicked=clicked)
    text = json.dumps(page.tree(), default=str)
    assert '"error"' not in text, text[text.index('"error"') - 200 :][:1500]
    return page, text


@pytest.mark.parametrize("button", ['invert'])
def test_the_page_hands_the_chosen_file_to_the_operation(button):
    page, _ = render(files(), clicked=f"k_{button}")
    ((_, _, operation, args, kwargs, _),) = page.dispatches
    chosen = [v for v in [*args, *kwargs.values()] if isinstance(v, WorkflowData)]
    assert len(chosen) == 2 and operation.__name__ in workflow.workflow.ops


def test_a_file_gives_the_answers_of_the_same_table():
    given = {name: WorkflowData.from_bytes(json.dumps(content).encode(), name="mine.json") for name, content in arguments().items()}
    assert repr(answers(lambda: workflow.invert(**given, ensemble_size=20))) == repr(answers(lambda: workflow.invert(ei.example_prior_csv(), ei.example_seismic_csv(), ensemble_size=20)))
