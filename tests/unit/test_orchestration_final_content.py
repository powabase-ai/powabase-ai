from agentic_project_service.routes.orchestrations import _preresponse_edited


class TestPreResponseEdited:
    def test_true_when_preresponse_modified(self):
        events = [
            {"type": "delegation_started"},
            {
                "type": "hook_result",
                "hook_event": "PreResponse",
                "modified": True,
                "blocked": False,
            },
        ]
        assert _preresponse_edited(events, supervised=True) is True

    def test_true_when_preresponse_blocked(self):
        events = [
            {
                "type": "hook_result",
                "hook_event": "PreResponse",
                "modified": False,
                "blocked": True,
            },
        ]
        assert _preresponse_edited(events, supervised=True) is True

    def test_false_when_no_modification(self):
        events = [
            {
                "type": "hook_result",
                "hook_event": "PreResponse",
                "modified": False,
                "blocked": False,
            },
            # A modification at a DIFFERENT event must not count as a
            # PreResponse edit. Uses `hook_event` (the real key) — with the
            # pre-rename `event` key this decoy was inert.
            {"type": "hook_result", "hook_event": "PreToolUse", "modified": True, "blocked": False},
        ]
        assert _preresponse_edited(events, supervised=True) is False

    def test_false_when_no_hook_results(self):
        assert _preresponse_edited([{"type": "delegation_started"}], supervised=True) is False


class TestWhoseHookItWas:
    """A sub-agent's own PreResponse hook edits that agent's answer. Under the
    supervisor strategy that is not the run's answer; under the others it is
    part of it."""

    @staticmethod
    def _blocked(depth=None):
        event = {"type": "hook_result", "hook_event": "PreResponse", "blocked": True}
        if depth is not None:
            event["depth"] = depth
        return [event]

    def test_a_sub_agents_hook_does_not_count_under_a_supervisor(self):
        assert _preresponse_edited(self._blocked(depth=1), supervised=True) is False
        assert _preresponse_edited(self._blocked(depth=2), supervised=True) is False

    def test_the_supervisors_own_hook_counts(self):
        assert _preresponse_edited(self._blocked(depth=0), supervised=True) is True

    def test_an_event_without_a_depth_counts(self):
        assert _preresponse_edited(self._blocked(), supervised=True) is True

    def test_every_agents_hook_counts_under_the_other_strategies(self):
        assert _preresponse_edited(self._blocked(depth=1), supervised=False) is True
        assert _preresponse_edited(self._blocked(depth=0), supervised=False) is True
