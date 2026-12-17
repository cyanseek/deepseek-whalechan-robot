"""Intent lifecycle checks without character assets or provider requests."""
import json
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


def straight_controller(translator=None):
    low = SimpleNamespace(phase='ready', contacts=lambda: (True, True), cancel=lambda: None,
                          navigation_bearing_limit=.25, data=SimpleNamespace(qvel=np.zeros(6)),
                          set_precision_motion=lambda enabled: None, update=lambda command, status: None)
    return BehaviorController(low, translator)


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
    assert '正前方' in control.reply and '停稳' in control.reply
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


def test_stop_retries_keep_the_first_request_and_only_resume_once():
    control = straight_controller()
    plan = ['approach:red', 'wave']
    control.submit_sequence(plan, 0)
    control.tick({}, 0)
    control.tick({}, .16)
    control.submit('停一下', 1.)
    for offset in range(0, 310, 10):
        now = 1. + offset / 1000
        if offset and offset % 50 == 0:
            control.submit('暂停', now)
        control.tick({}, now)
        if offset != 150:  # Allow one tick of rounding at the exact boundary.
            assert control.status == ('stopping' if offset < 150 else 'stopped')
        assert control.saved == plan
    confirmations = [e for e in control.events if e['event'] == 'supported_stop' and e['sim_s'] >= 1.]
    assert len(confirmations) == 1
    assert confirmations[0]['latency_sim_s'] == pytest.approx(confirmations[0]['sim_s'] - 1.)
    control.submit('继续', 1.4)
    assert control.action == 'approach' and control.plan == plan
    assert not control.saved


@pytest.mark.parametrize('feet', [(False, True), (True, False), (True, True)])
def test_pause_motion_keeps_first_sample_and_peak_after_return(feet):
    control = straight_controller()
    low = control.low
    low.phase = 'shift' if all(feet) else 'swing'
    low.contacts = lambda: feet
    low.data.qpos = np.array([1., 2., .3])
    low.data.qvel[:2] = [.03, -.04]
    low.data.qvel[4] = .15
    generation = control.submit('停一下', 1.)
    low.data.qpos[:] = [1.03, 1.96, .5]
    control.tick({}, 1.1)
    control.submit('暂停', 1.15)
    low.phase = 'ready'
    low.contacts = lambda: (True, True)
    low.data.qpos[:] = [1.01, 2., .3]
    low.data.qvel[:2] = [.001, 0.]
    low.data.qvel[4] = 0.
    control.tick({}, 1.2)
    control.tick({}, 1.36)
    control.submit('停止', 1.4)
    control.tick({}, 1.6)

    events = json.loads(json.dumps(control.events, allow_nan=False))
    stop, = [e for e in events if e['event'] == 'supported_stop']
    motion = stop['stop_motion']
    assert motion['request_generation'] == generation < stop['generation']
    assert motion['request_sim_s'] == 1. and motion['stable_since_sim_s'] == 1.2
    assert motion['phase_at_request'] == ('shift' if all(feet) else 'swing')
    assert motion['feet_contact_at_request'] == list(feet)
    assert motion['initial_speed_xy_m_s'] == pytest.approx(.05)
    assert motion['final_speed_xy_m_s'] == pytest.approx(.001)
    assert motion['displacement_xy_m'] == pytest.approx([.01, 0.])
    assert motion['peak_distance_xy_m'] == pytest.approx(.05)
    assert 'request_forward_xy' not in motion  # No heading from this controller.
    assert 'last_unmet_angular_velocity_rad_s' not in motion  # No body axes available.
    expected = {'phase_ready': 1.1, 'linear_speed': 1.1, 'angular_speed': 1.1}
    if not all(feet):
        expected['feet_contact'] = 1.1
    assert motion['last_unmet_sim_s'] == expected


def test_stop_records_overlapping_checks_and_a_late_speed_spike_across_retries():
    control = straight_controller()
    low = control.low
    low.data.qpos = np.zeros(3)
    low.phase = 'swing'
    low.contacts = lambda: (False, True)
    low.feedback_settled = lambda: np.bool_(False)
    low.base_angular_velocity = lambda: low.data.qvel[3:6]
    low.data.qvel[[2, 4]] = [.03, .15]  # Vertical and pitch speeds at the limits.
    control.submit('停一下', 1.)
    control.tick({}, 1.)
    low.contacts = lambda: (True, True)
    low.data.qvel[:] = 0.
    control.tick({}, 1.1)
    low.phase = 'ready'
    control.tick({}, 1.2)
    low.feedback_settled = lambda: True
    control.tick({}, 1.3)
    control.submit('暂停', 1.35)
    low.data.qvel[3:6] = [.12, -.09, .04]  # Only the combined speed exceeds the limit.
    control.tick({}, 1.4)
    low.data.qvel[:] = 0.
    control.tick({}, 1.5)
    assert control.status == 'stopping'
    control.tick({}, 1.66)

    events = json.loads(json.dumps(control.events, allow_nan=False))
    stop, = [e for e in events if e['event'] == 'supported_stop']
    motion = stop['stop_motion']
    assert motion['stable_since_sim_s'] == 1.5
    assert motion['last_unmet_angular_velocity_rad_s'] == {
        'roll': .12, 'pitch': -.09, 'yaw': .04,
    }
    assert motion['last_unmet_sim_s'] == {
        'phase_ready': 1.1, 'feet_contact': 1., 'feedback_settled': 1.2,
        'linear_speed': 1., 'angular_speed': 1.4,
    }

    control.submit('挥手', 2.)
    control.submit('停一下', 2.1)
    control.tick({}, 2.1)
    control.tick({}, 2.26)
    first, second = [e['stop_motion'] for e in control.events if e['event'] == 'supported_stop']
    assert first == motion
    assert second['last_unmet_sim_s'] == {}
    assert 'last_unmet_angular_velocity_rad_s' not in second


def test_stop_offsets_keep_the_first_heading_through_turn_and_retry():
    control = straight_controller()
    low = control.low
    low.data.qpos = np.array([1., 2., .3])
    axis = np.array([0., .7])  # Forward is world +Y, left is world -X.
    low.base_forward_xy = lambda: axis
    control.submit('停一下', 1.)
    low.data.qvel[0] = .1
    low.data.qpos[:2] = [1.03, 2.04]
    control.tick({}, 1.05)
    axis[:] = [1., 0.]
    control.submit('暂停', 1.08)
    low.data.qpos[:2] = [.99, 1.98]
    low.data.qvel[:] = 0.
    control.tick({}, 1.1)
    control.tick({}, 1.26)

    events = json.loads(json.dumps(control.events, allow_nan=False))
    stop, = [e for e in events if e['event'] == 'supported_stop']
    motion = stop['stop_motion']
    assert motion['request_forward_xy'] == [0., 1.]
    assert motion['displacement_xy_m'] == pytest.approx([-.01, -.02])
    assert motion['forward_displacement_m'] == pytest.approx(-.02)
    assert motion['lateral_displacement_m'] == pytest.approx(.01)
    assert motion['peak_forward_m'] == pytest.approx(.04)
    assert motion['peak_backward_m'] == pytest.approx(.02)
    assert motion['peak_abs_lateral_m'] == pytest.approx(.03)
    assert motion['peak_distance_xy_m'] == pytest.approx(.05)


@pytest.mark.parametrize('axis', [[0., 0.], [1e-12, 0.], [np.nan, 1.]])
def test_invalid_stop_heading_still_reports_world_displacement(axis):
    control = straight_controller()
    control.low.data.qpos = np.zeros(3)
    control.low.base_forward_xy = lambda: axis
    control.submit('停一下', 0.)
    control.tick({}, 0.)
    control.low.data.qpos[0] = .01
    control.tick({}, .16)
    events = json.loads(json.dumps(control.events, allow_nan=False))
    stop, = [e for e in events if e['event'] == 'supported_stop']
    motion = stop['stop_motion']
    assert motion['displacement_xy_m'] == [.01, 0.]
    assert 'request_forward_xy' not in motion and 'peak_forward_m' not in motion


def test_replaced_stop_does_not_label_the_next_support_check():
    control = straight_controller()
    control.low.data.qpos = np.zeros(3)
    control.submit('停一下', 0.)
    control.tick({}, 0.)
    control.submit('过来', .1)
    control.tick({}, .1)
    control.tick({}, .26)
    stop, = [e for e in control.events if e['event'] == 'supported_stop']
    assert 'stop_motion' not in stop


def test_interpreted_pause_starts_measurement_when_accepted():
    def translator(text):
        return {'task': command_task('停一下'), 'mode': 'test_translator'}

    control = straight_controller(translator)
    try:
        control.low.data.qpos = np.zeros(3)
        control.submit('先别走了', 1.)
        control.poll(1.)
        control.pending[0][1].result(timeout=2)
        control.low.data.qpos[0] = .12
        control.tick({}, 1.3)
        control.tick({}, 1.46)
        stop, = [e for e in control.events if e['event'] == 'supported_stop']
        assert stop['stop_motion']['request_sim_s'] == 1.3
        assert stop['stop_motion']['displacement_xy_m'] == [0., 0.]
    finally:
        control.close()


def test_stop_after_measured_head_settling_keeps_events_json_serializable():
    control = straight_controller()
    control.low.feedback_settled = lambda: np.bool_(True)
    control.submit('停一下', 0.)
    control.tick({}, 0.)
    control.tick({}, .16)
    control.submit('暂停', .2)
    events = json.loads(json.dumps(control.events, allow_nan=False))
    assert [e['repeated'] for e in events if e['event'] == 'stop_requested'] == [False, True]


@pytest.mark.parametrize('interruption', ['contact', 'speed', 'head'])
def test_stop_retries_never_skip_a_fresh_stability_window(interruption):
    control = straight_controller()
    low = control.low
    control.submit('停一下', 0.)
    control.tick({}, 0.)
    control.tick({}, .16)
    assert control.status == 'stopped'
    low.contacts = lambda: (True, interruption != 'contact')
    low.data.qvel[0] = .04 if interruption == 'speed' else 0.
    low.feedback_settled = lambda: interruption != 'head'
    control.tick({}, .20)
    if interruption == 'speed':
        assert control.status == 'stopped'
    else:
        assert control.status == 'stopping' and control.events[-1]['event'] == 'stop_confirmation_lost'
    control.submit('停止', .21)
    control.tick({}, .21)
    assert control.status == 'stopping'
    low.contacts = lambda: (True, True)
    low.data.qvel[:] = 0
    low.feedback_settled = lambda: True
    control.tick({}, .22)
    control.submit('暂停', .30)
    control.tick({}, .36)
    assert control.status == 'stopping'
    control.tick({}, .38)
    assert control.status == 'stopped'


def test_confirmed_stop_ignores_isolated_speed_spikes_but_not_sustained_motion():
    control = straight_controller()
    velocity = control.low.data.qvel
    control.submit('停一下', 0.)
    control.tick({}, 0.)
    velocity[3] = .20
    control.tick({}, .14)
    velocity[3] = 0.
    control.tick({}, .16)
    control.tick({}, .30)
    assert control.status == 'stopping'  # No debounce during initial confirmation.
    control.tick({}, .32)
    assert control.status == 'stopped'
    velocity[3] = .20
    control.tick({}, .33)
    velocity[3] = 0.
    control.tick({}, .34)
    velocity[3] = .20
    control.tick({}, .40)
    control.tick({}, .44)
    assert control.status == 'stopped'
    control.tick({}, .46)
    assert control.status == 'stopping' and control.events[-1]['event'] == 'stop_confirmation_lost'
    velocity[3] = 0.
    control.tick({}, .47)
    control.tick({}, .63)
    assert control.status == 'stopped'


@pytest.mark.parametrize('paused', [False, True])
def test_unavailable_named_routine_preserves_current_intent(paused):
    control = straight_controller()
    control.submit_sequence(['wave', 'tail'], 0.)
    if paused:
        control.submit('停一下', .1)
    previous = control.generation, control.behavior_state(), control.action
    for text in ('打个招呼！', '看看左右'):
        control.submit(text, .2)
        assert (control.generation, control.behavior_state(), control.action) == previous
        assert 'VD29' in control.reply
        assert control.events[-1]['event'] == 'unsupported_profile_routine'
    with pytest.raises(ValueError):
        control.submit_sequence(['nod'], .3)
    if paused:
        control.submit('继续', .4)
    assert control.action == 'wave' and control.plan == ['wave', 'tail']


def test_timeout_explanation_survives_settling_but_not_the_next_task():
    control = straight_controller()
    control.submit_sequence(['approach:red', 'wave'], 0.)
    control.tick({}, 60.)
    assert control.status == 'stopping' and control.behavior_status == 'timed_out'
    control.tick({}, 60.16)
    assert control.status == 'stopped' and '超时' in control.reply
    assert not control.behavior_state()['can_resume']
    control.submit('挥手', 61.)
    control.submit('停一下', 61.1)
    control.tick({}, 61.1)
    control.tick({}, 61.26)
    assert '超时' not in control.reply and control.saved == ['wave']


def test_sequence_receipt_and_first_intent_share_a_generation():
    control = straight_controller()
    generation = control.submit_sequence(['wave'], 0.)
    assert {e['generation'] for e in control.events} == {generation}
    control.submit('停一下', .1)
    resumed = control.submit('继续', .2)
    assert resumed > generation
    assert {e['generation'] for e in control.events if e['sim_s'] == .2} == {resumed}


@pytest.mark.parametrize('reason', ['unsupported_profile_bearing', 'behavior_timeout'])
def test_next_language_request_gets_the_stop_reason_only_once(reason):
    control = straight_controller()
    control.submit_sequence(['approach:red', 'wave'], 0.)
    control.tick({}, 0.)
    control.tick({}, .16)
    if reason == 'unsupported_profile_bearing':
        control.tick({'red': Detection('red', .4, .7, 60)}, .18)
    else:
        control.tick({}, 60.)
    control.tick({}, 60.2)
    # Inspect the actual request snapshot without starting a provider worker.
    control.translator = object()
    control.submit('怎么停了？', 61.)
    context = control.queued[2]
    assert context['previous_status'] == 'stopped'
    assert context['previous_stop_reason'] == reason
    control.submit('新对话', 62.)
    control.submit('你好', 63.)
    assert 'previous_stop_reason' not in control.queued[2]
