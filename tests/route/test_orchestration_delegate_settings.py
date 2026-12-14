"""Sub-agents keep their own settings when an orchestration runs them."""

import json
import uuid

import pytest
from sqlalchemy import text

from agentic_project_service.db import db
from agentic_project_service.services.orchestration import build_orchestration
from agentic_project_service.services.tool_caller import ToolCaller

SETTINGS = {
    "temperature": 0.2,
    "max_tokens": 900,
    "max_steps": 6,
    "fallback_model": "gpt-4o",
    "timeout_seconds": 45,
}


def _built_entity(app, settings, entity_config):
    agent_id, orch_id = str(uuid.uuid4()), str(uuid.uuid4())
    with app.app_context():
        db.session.execute(
            text(
                """
                INSERT INTO "ai".agents (id, name, model, system_prompt, settings)
                VALUES (:id, 'Alpha', 'gpt-4o-mini', 'You are helpful.', CAST(:s AS jsonb))
                """
            ),
            {"id": agent_id, "s": json.dumps(settings)},
        )
        db.session.execute(
            text(
                """
                INSERT INTO "ai".orchestrations
                    (id, name, description, strategy, orchestrator_config, settings)
                VALUES (:id, 'o', 'd', 'supervisor', '{}', '{}')
                """
            ),
            {"id": orch_id},
        )
        db.session.execute(
            text(
                """
                INSERT INTO "ai".orchestration_entities
                    (id, orchestration_id, entity_type, entity_ref_id, position, config)
                VALUES (:id, :orch, 'agent', :agent, 0, CAST(:c AS jsonb))
                """
            ),
            {
                "id": str(uuid.uuid4()),
                "orch": orch_id,
                "agent": agent_id,
                "c": json.dumps(entity_config),
            },
        )
        db.session.commit()
        _, orchestration = build_orchestration(orch_id, caller=ToolCaller.service())
    [entity] = orchestration.entities
    return entity


class TestDelegateSettings:
    def test_the_agents_settings_reach_the_delegate(self, app):
        entity = _built_entity(app, SETTINGS, {})

        assert (entity.agent.temperature, entity.agent.max_tokens) == (0.2, 900)
        assert entity.config["max_steps"] == 6
        assert entity.run_options == {"fallback_model": "gpt-4o", "timeout_seconds": 45}

    def test_the_orchestrations_step_limit_for_the_entity_wins(self, app):
        entity = _built_entity(app, SETTINGS, {"max_steps": 3})

        assert entity.config["max_steps"] == 3

    @pytest.mark.parametrize("settings", [{}, {"max_steps": True, "fallback_model": None}])
    def test_unset_settings_keep_the_defaults(self, app, settings):
        entity = _built_entity(app, settings, {})

        assert (entity.agent.temperature, entity.agent.max_tokens) == (None, None)
        # No step limit of its own: the engine's limit for a delegated run stays
        # (10), not the 25 the agent gets when run alone.
        assert "max_steps" not in entity.config
        assert entity.run_options == {}

    def test_a_sub_agents_timeout_cannot_abort_the_run(self):
        """`timeout_seconds` is passed to every sub-agent that has one, and the route
        always gives the run an abort signal. The engine must give a sub-agent with a
        timeout its own signal (parent to child only), or one slow sub-agent would
        cancel the supervisor and its siblings. Pins the engine release this needs."""
        import threading

        from agentic.execution.context import ExecutionContext

        run = ExecutionContext(abort_signal=threading.Event())
        sub_agent = run.child_context(agent_name="Alpha", own_abort_signal=True)
        sub_agent.abort_signal.set()  # what the sub-agent's timeout timer does
        assert sub_agent.is_aborted and not run.is_aborted

        other = run.child_context(agent_name="Beta", own_abort_signal=True)
        run.abort_signal.set()  # cancelling the run still stops every sub-agent
        assert other.is_aborted
