"""A verifier must not score a timed-out check as a wrong answer """

import pytest

from delta_world.simulator.base import ExecResult
from delta_world.tasks.checks import CheckFailed, VerifierTimeout, query
from delta_world.tasks.generators.family_b_merge import tonight_is_right

TIMEOUT = ExecResult(ok=False, error_class="STATEMENT_TIMEOUT", error_message="Execution was cancelled after 60 seconds.")
SQL_ERROR = ExecResult(ok=False, error_class="TABLE_OR_VIEW_NOT_FOUND", error_message="The table cannot be found.")


class Backend:
    def __init__(self, result: ExecResult):
        self.result = result

    def run_sql(self, h, sql):
        return self.result


STATE = {"target": "workspace.s.t", "setup_version": 3, "staging": "workspace.s.staging", "view": "workspace.s.v",
         "keys": ["id"], "columns": ["id"], "held_out": "(1)", "job": "MERGE ..."}


def test_a_timed_out_query_is_not_a_failed_check():
    with pytest.raises(VerifierTimeout):
        query(Backend(TIMEOUT), None, "SELECT 1")
    with pytest.raises(CheckFailed):
        query(Backend(SQL_ERROR), None, "SELECT 1")


def test_a_verifier_lets_the_timeout_through_but_fails_on_an_error():
    with pytest.raises(VerifierTimeout):
        tonight_is_right(Backend(TIMEOUT), None, STATE)
    assert tonight_is_right(Backend(SQL_ERROR), None, STATE) is False
