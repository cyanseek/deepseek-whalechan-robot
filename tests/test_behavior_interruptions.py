"""Intent lifecycle checks without character assets or provider requests."""
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from opendafeiyu.behaviors import BehaviorController
from opendafeiyu.dialogue import command_task
from opendafeiyu.tasks import Detection


@pytest.mark.parametrize('followup', ['direct', 'queued_then_direct', 'interpreted'])
def test_repeated_pause_keeps_interrupted_intentions(followup):
    release = threading.Event()
    started = threading.Event()

    def translator(text):
        if text == '稍等，先别动了':
            started.set()
            release.wait(5)
            return {'task': command_task('摆尾'), 'mode': 'delayed_test_fixture'}
        return {'task': command_task('停一下'), 'mode': 'test_fixture'}

    low = SimpleNamespace(phase='ready', contacts=lambda: (True, True), cancel=lambda: None,
                          interaction_gestures=('nod',))
    control = BehaviorController(low, translator)
    try:
        control.submit_sequence(['wave', 'nod'], 0)
        control.submit('稍等，先别动了', .1)
        control.poll(.1)
        assert started.wait(2)
        stale = control.pending[0][1]
        if followup != 'direct':
            control.submit('再等我一会', .2)
        if followup == 'interpreted':
            control.poll(.2)
            control.pending[-1][1].result(timeout=2)
            control.poll(.3)
        else:
            control.submit('停一下', .3)
            control.submit('停一下', .4)
        assert control.saved == ['wave', 'nod']
        assert control.behavior_state()['can_resume'] and control.queued is None
        release.set()
        stale.result(timeout=2)
        control.poll(.5)
        assert control.saved == ['wave', 'nod'] and control.action is None
        assert any(e['event'] == 'stale_response_rejected' for e in control.events)
        control.submit('继续', .6)
        assert control.plan == ['wave', 'nod'] and control.action == 'wave'
        assert not control.saved and not control._pending_resume
    finally:
        release.set()
        control.close()


def straight_controller():
    low = SimpleNamespace(phase='ready', contacts=lambda: (True, True), cancel=lambda: None,
                          navigation_bearing_limit=.25, data=SimpleNamespace(qvel=np.zeros(6)),
                          set_precision_motion=lambda enabled: None, update=lambda command, status: None)
    return BehaviorController(low)


@pytest.mark.parametrize('sequence', [False, True])
def test_declined_approach_cannot_be_resumed_or_time_out_later(sequence):
    control = straight_controller()
    if sequence:
        control.submit_sequence(['approach:green', 'wave'], 0)
    else:
        control.submit('去绿色标记', 0)
    control.tick({}, 0)
    control.tick({}, .16)  # Finish the initial supported stop.
    command = control.tick({'green': Detection('green', -.4, .7, 60)}, .18)
    np.testing.assert_array_equal(command, np.zeros(7))
    assert control.status == 'stopping' and control.action is None
    assert control.behavior_state() == {
        'status': 'failed', 'remaining': [], 'paused_actions': [],
        'can_resume': False, 'deadline_sim_s': None,
    }
    control.tick({}, .35)
    assert control.status == 'stopped' and control.behavior_status == 'failed'
    control.tick({}, 61.)
    assert not any(e['event'] == 'behavior_timeout' for e in control.events)
    control.submit('停一下', 62.)
    control.submit('继续', 63.)
    assert control.events[-1]['event'] == 'resume_unavailable'
    assert control.action is None and not control.behavior_state()['remaining']


@pytest.mark.parametrize('bearing', [-.25, .25])
def test_approach_at_bearing_limit_still_pauses_and_resumes(bearing):
    control = straight_controller()
    plan = ['approach:red', 'wave']
    control.submit_sequence(plan, 0)
    control.tick({}, 0)
    control.tick({}, .16)
    command = control.tick({'red': Detection('red', bearing, .7, 60)}, .18)
    assert command[0] > 0 and control.behavior_status == 'running'
    control.submit('停一下', .2)
    assert control.behavior_state()['paused_actions'] == plan
    control.submit('继续', .4)
    assert control.behavior_state()['remaining'] == plan and control.action == 'approach'
