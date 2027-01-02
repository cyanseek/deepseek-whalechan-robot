"""Offline camera-clock and intent tests. Native motion is validated separately."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest

from opendafeiyu.green_light import GreenLightController
from opendafeiyu.tasks import Detection, detect_targets


@pytest.fixture(scope='module')
def demo():
    return runpy.run_path(str(Path(__file__).resolve().parents[1]/'tools/run_behavior_demo.py'))


def markers(distance=.5, bearing=.03):
    return {'red': Detection('red', bearing, distance, 800),
            'green': Detection('green', -.29, distance+.05, 700)}


@pytest.fixture
def control():
    low = SimpleNamespace(phase='ready', contacts=lambda: (True, True),
                          data=SimpleNamespace(qvel=np.zeros(6)),
                          navigation_bearing_limit=.25, interaction_gestures=('nod',),
                          feedback_settled=lambda: True, cancel=lambda: None,
                          set_precision_motion=lambda _: None, update=lambda *_: None,
                          head_done=False, request_gesture=lambda _: True)
    return GreenLightController(low)


def tick(c, now, frame=None, lag=0.):
    return c.tick(markers() if frame is None else frame, now, captured_at=now-lag)


def start(c):
    c.submit('过来', 0.)
    tick(c, .01)
    tick(c, .11)
    assert np.all(tick(c, .21) == 0)
    assert c.status == 'stopped'
    assert tick(c, .22, lag=.01)[0] > 0
    assert c.gate == 'walking'


def events(c, name):
    return [e for e in c.events if e['event'] == name]


def test_counts_new_exposures_not_ticks_or_pre_request_images(control):
    c = control
    c.submit('绿灯过来！', .5)
    for t in (.51, .55, .61):
        c.tick(markers(), t, captured_at=.49)
    assert c.streak == 0
    for t in (.62, .66, .72, .74):
        assert not c.tick(markers(), t, captured_at=.62).any()
    assert c.streak == 1
    tick(c, .75)
    assert c.streak == 2
    assert tick(c, .85)[0] > 0
    assert len(events(c, 'green_light_go')) == 1


def test_actual_rgb_switch_waits_for_all_three_frames(control):
    c = control
    # RGB fixtures exercise the real detector, independent of the scene endpoint.
    rgb = np.zeros((240,320,3), dtype=np.uint8)
    rgb[95:128,144:176,0] = 255
    dark = detect_targets(rgb)
    rgb[95:128,204:236,1] = 255
    lit = detect_targets(rgb)
    assert set(dark) == {'red'} and set(lit) == {'red','green'}
    c.submit('red', 0)
    for j,frame in enumerate([dark, dark, lit, lit, dark, lit, lit]):
        assert not tick(c, .1*(j+1), frame).any()
    assert tick(c, .8, lit)[0] > 0
    assert not tick(c, .9, dark).any()
    assert c.gate == 'waiting' and c.status == 'stopping'


@pytest.mark.parametrize('bad,reason', [
    ({}, 'missing_green'),
    ({'green': markers()['green']}, 'missing_red'),
    ({**markers(), 'green': Detection('green', .3, .5, 600)}, 'marker_order'),
    ({**markers(), 'green': Detection('green', -.3, .5, 39)}, 'missing_green'),
    ({**markers(), 'red': Detection('red', float('nan'), .5, 600)}, 'missing_red'),
    ({**markers(), 'red': Detection('red', 0., float('inf'), 600)}, 'missing_red'),
])
def test_loss_or_bad_measurement_stops_at_next_tick(control, bad, reason):
    c = control
    start(c)
    c.low.phase = 'swing'
    assert not tick(c, .31, bad).any()
    assert c.gate == 'waiting' and c.status == 'stopping'
    assert events(c, 'green_light_hold')[-1]['reason'] == reason
    for now in (.4, .5, .6, .7):
        assert not tick(c, now).any()
    c.low.phase = 'ready'
    c.low.data.qvel[0] = .08
    for now in (.8, .9, 1.):
        assert not tick(c, now).any()
    c.low.data.qvel[0] = 0
    tick(c, 1.1)
    tick(c, 1.2)
    tick(c, 1.3)
    assert tick(c, 1.31)[0] > 0
    assert c.deadline == 60
    assert len(events(c, 'supported_stop')) == 2


@pytest.mark.parametrize('stamp', [None, -.1, .2, .48, float('nan')])
def test_absent_stale_reordered_future_and_nonfinite_exposures(control, stamp):
    c = control
    start(c)
    assert not c.tick(markers(), .32, captured_at=stamp).any()
    assert c.gate == 'waiting' and c.streak == 0
    assert not c.saved and not c.behavior_state()['can_resume']


def test_frame_gap_is_not_three_fresh_frames(control):
    c = control
    start(c)
    assert not tick(c, .49).any()
    assert events(c, 'green_light_hold')[-1]['reason'] == 'frame_gap'
    assert c.streak == 0


@pytest.mark.parametrize('blocked', ['red', 'green'])
@pytest.mark.parametrize('late', [.30, .31])
def test_replayed_clear_image_cannot_precede_or_replace_an_occlusion(control, blocked, late):
    c = control
    c.submit('过来', 0.)
    tick(c, .11)
    tick(c, .21)
    obscured = markers()
    del obscured[blocked]
    assert not tick(c, .31, obscured).any()
    # Even a recent image can predate the most recent missing marker.
    assert not c.tick(markers(), .32, captured_at=late).any()
    assert not tick(c, .41).any()
    assert not tick(c, .51).any()
    assert c.streak == 2
    assert tick(c, .61)[0] > 0
    assert [e['captured_at'] for e in events(c, 'green_light_go')] == [.61]


def test_frozen_camera_expires_and_cannot_override_a_human_pause(control):
    c = control
    start(c)
    c.low.phase = 'swing'
    assert c.tick(markers(), .35, captured_at=.21)[0] > 0
    assert not c.tick(markers(), .37, captured_at=.21).any()
    assert c.reason == 'stale_frame' and c.gate == 'waiting'
    c.submit('暂停', .38)
    c.low.phase = 'ready'
    for t in (.41, .51, .61, .71):
        assert not tick(c, t).any()
    assert c.status == 'stopped' and c.gate == 'paused'
    c.submit('继续', .72)
    assert not c.tick(markers(), .73, captured_at=.71).any()
    for t in (.81, .91):
        assert not tick(c, t).any()
    assert tick(c, 1.01)[0] > 0
    assert [e['reason'] for e in events(c, 'green_light_hold')] == [
        'armed', 'stale_frame', 'human_pause', 'rearmed']


def test_human_stop_survives_green_and_resume_needs_new_frames(control):
    c = control
    start(c)
    c.submit('停一下', .3)
    tick(c, .31)
    c.submit('stop', .4)
    assert c.stop_requested == .3
    tick(c, .42, {})
    for now in (.51, .61, .71, .81):
        assert not tick(c, now).any()
    assert c.status == 'stopped'
    assert c.behavior_state()['can_resume'] and not c.saved
    assert c.behavior_state()['paused_actions'] == ['green_light_approach']
    c.submit('继续', .85)
    assert not c.tick(markers(), .86, captured_at=.81).any()
    assert not tick(c, .91).any()
    assert not tick(c, 1.01).any()
    assert tick(c, 1.11)[0] > 0
    assert [e['generation'] for e in events(c,'green_light_go')] == [1,4]


@pytest.mark.parametrize('intent', ['取消任务','cancel','新对话','点头','去绿色标记'])
def test_replacement_never_resurrects_a_paused_walk(control, intent):
    c = control
    start(c)
    c.submit('暂停', .25)
    c.submit(intent, .3)
    for now in (.4, .5, .6, .7, .8):
        tick(c, now)
    c.submit('继续', .9)
    assert c.gate == 'idle' and c.action != 'approach'
    assert len(events(c,'green_light_go')) == 1


def test_rejected_input_preserves_intent_valid_replacement_clears_it(control):
    c = control
    c.submit('过来', 0)
    for seq in (['wave','approach:red'], ['approach:green'], ['unknown']):
        with pytest.raises(ValueError):
            c.submit_sequence(seq, .01)
    with pytest.raises(ValueError):
        c.submit(' ',.02)
    assert c.gate == 'waiting' and c.generation == 1
    c.submit_sequence(['nod'], .1)
    assert c.gate == 'idle' and c.action == 'nod'


def test_freeze_during_proximity_check_cannot_finish_the_walk(control):
    c = control
    start(c)
    near = markers(distance=.27)
    for t in (.3, .4, .5):
        assert not tick(c, t, near).any()
    # Still within the image age limit, but the camera saw only 200 ms.
    assert not c.tick(near, .61, captured_at=.5).any()
    assert c.status == 'approach'
    for t in (.66, .76, .86, .96):
        assert not c.tick(near, t, captured_at=.5).any()
    assert c.status == 'stopped' and c.gate == 'waiting'
    assert not events(c, 'target_reached') and not events(c, 'arrived')
    for t in (1., 1.1, 1.2, 1.3, 1.4):
        assert not tick(c, t, near).any()
    assert not events(c, 'target_reached')
    tick(c, 1.5, near)
    assert c.status == 'settling_at_target'
    tick(c, 1.66, near)
    assert len(events(c, 'arrived')) == 1


def test_arrival_uses_exposure_span_even_when_delivery_latency_changes(control):
    c = control
    start(c)
    tick(c, .3)
    near = markers(distance=.27)
    for now, stamp in [(.44, .4), (.54, .5), (.64, .6), (.75, .699)]:
        assert not c.tick(near, now, captured_at=stamp).any()
    assert not events(c, 'target_reached')
    assert not c.tick(near, .77, captured_at=.7).any()
    reached, = events(c, 'target_reached')
    assert reached['sim_s'] == .77
    assert reached['near_since'] == .4 and reached['captured_at'] == .7


def test_arrival_settling_is_terminal_even_if_signal_disappears(control):
    c = control
    start(c)
    for t in (.3, .4, .5, .6, .7):
        tick(c, t, markers(distance=.27))
    assert c.status == 'settling_at_target'
    for t in (.8, .9, 1., 1.1, 1.2):
        assert not tick(c, t, {} if t<1. else markers()).any()
    assert c.status == 'arrived' and c.behavior_status == 'complete'
    assert c.gate == 'idle' and not c.saved
    assert len(events(c,'green_light_go')) == 1


def test_early_resume_never_bypasses_support_or_a_dark_frame(control):
    c = control
    start(c)
    c.low.phase = 'swing'
    c.submit('停一下', .25)
    c.submit('继续', .26)
    for now in (.31, .41, .51, .61):
        assert not tick(c, now).any()
    c.low.phase = 'ready'
    for now in (.71, .81, .91, 1.01):
        assert not tick(c, now, {}).any()
    assert c.status == 'stopped'
    assert not tick(c, 1.11).any()
    assert not tick(c, 1.21).any()
    assert tick(c, 1.31)[0] > 0


def test_physics_failure_cannot_leave_an_unprotected_approach(control):
    c = control
    start(c)
    c.low.phase = 'failed'
    assert not tick(c, .31).any()
    assert c.gate == 'idle' and c.action is None
    c.low.phase = 'ready'
    for now in (.41, .51, .61, .71):
        assert not tick(c,now).any()
    assert len(events(c,'green_light_go')) == 1


def test_declined_bearing_and_timeout_both_require_new_intent(control):
    c = control
    start(c)
    assert not tick(c, .3, markers(bearing=.28)).any()
    assert c.gate == 'idle' and c.behavior_status == 'failed'
    for t in (.4, .5, .6, .7):
        assert not tick(c,t).any()
    c.submit('come', 1)
    tick(c, 1.1, {})
    tick(c, 61)
    assert c.behavior_status == 'timed_out' and c.gate == 'idle'
    for t in (61.1, 61.2, 61.3, 61.4):
        assert not tick(c,t).any()
    assert len(events(c,'green_light_go')) == 1


def test_rejected_shortcut_keeps_the_light_interlock(control):
    # A profile without look_left rejects this shortcut. Its current walk
    # must not become an ordinary approach when the shortcut fails.
    c = control
    start(c)
    c.submit('看看左右', .23)
    assert events(c, 'unsupported_profile_routine')
    assert not tick(c, .31, {'red': markers()['red']}).any()
    assert c.gate == 'waiting' and c.status == 'stopping'
    assert c.reason == 'missing_green'


@pytest.mark.parametrize('intent', ['打个招呼', '看看左右'])
def test_allowed_shortcut_replaces_the_gate(control, intent):
    c = control
    c.low.interaction_gestures = ('nod', 'look_left', 'look_right')
    c.submit('过来', 0)
    c.submit(intent, .1)
    assert c.gate == 'idle' and c.plan and c.action != 'approach'
    assert len(events(c, 'green_light_ended')) == 1


def test_retrying_resume_does_not_hide_or_restart_a_live_approach(control):
    c = control
    start(c)
    assert not c.tick(markers(), .37, captured_at=.21).any()
    tick(c, .53, {})
    assert c.status == 'stopped' and c.gate == 'waiting'
    tick(c, .63)
    tick(c, .73)
    waiting = c.reply
    assert '绿灯' in waiting
    c.submit('继续', .74)
    assert c.reply == waiting and c.deadline == 60
    assert tick(c, .83)[0] > 0
    walking = c.reply
    c.submit('resume', .84)
    assert c.reply == walking and c.deadline == 60
    assert len(events(c, 'green_light_go')) == 2


def test_expired_wait_explains_why_fresh_frames_and_resume_cannot_restart_it(control):
    c = control
    c.submit('过来', 0.)
    tick(c, .1, {})
    tick(c, .3, {})
    assert c.status == 'stopped'
    tick(c, 60., {})
    assert c.status == 'stopped' and c.behavior_status == 'timed_out'
    assert '停稳了' in c.reply and '超时' in c.reply and '过来' in c.reply
    assert events(c, 'green_light_ended')[-1]['reason'] == 'timed_out'
    c.submit('继续', 60.1)
    assert '超时' in c.reply
    for t in (60.2, 60.3, 60.4):
        assert not tick(c, t).any()
    assert not events(c, 'green_light_go')
    assert len(events(c, 'supported_stop')) == 1


def test_new_request_after_timeout_does_not_inherit_the_old_stop_reason(control):
    c = control
    c.submit('过来', 0.)
    tick(c, .1, {})
    tick(c, .3, {})
    tick(c, 60., {})
    c.submit('过来', 61.)
    assert c.deadline == 121
    c.submit('取消任务', 61.1)
    assert c.status == 'stopped' and c.behavior_status == 'cancelled'
    assert '超时' not in c.reply and c.stop_reason is None


def test_timeout_during_swing_waits_for_support_before_reporting_a_stop(control):
    c = control
    start(c)
    c.low.phase = 'swing'
    tick(c, 60.)
    assert c.status == 'stopping' and '超时' in c.reply and '停稳了' not in c.reply
    c.submit('继续', 60.1)
    c.low.phase = 'ready'
    tick(c, 60.2)
    assert c.status == 'stopping' and '停稳了' not in c.reply
    tick(c, 60.36)
    assert c.status == 'stopped' and '停稳了' in c.reply and '超时' in c.reply
    assert len(events(c, 'green_light_go')) == 1


def test_timeout_after_repeated_signal_losses_does_not_restart(control):
    c = control
    start(c)
    assert not tick(c, .31, {}).any()
    for t in (.41, .51, 59.67, 59.77, 59.87):
        tick(c, t)
    assert c.gate == 'walking' and c.deadline == 60
    assert not tick(c, 60).any()
    assert c.gate == 'idle' and c.behavior_status == 'timed_out'
    c.submit('继续', 60.01)
    for t in (60.1, 60.2, 60.3, 60.4):
        assert not tick(c, t).any()
    assert c.action is None and not c.saved


@pytest.mark.parametrize(('index', 'route'), [(2, 'signal'), (4, 'command')])
@pytest.mark.parametrize('foot', [0, 1])
def test_demo_waits_for_clearance_on_the_airborne_side(demo, index, route, foot):
    state = dict(phase='swing', status='approach', sim_s=7.0)
    sent = [dict(sim_s=6.0)] * index
    select = demo['signal_input']
    assert select(state, sent) is None
    state.update(feet_contact=[True, True], sole_clearance_m=[.003, .003])
    assert select(state, sent) is None
    state['feet_contact'][foot] = False
    state['sole_clearance_m'][foot] = .0019
    assert select(state, sent) is None
    state['sole_clearance_m'][foot] = .002
    assert select(state, sent)[0] == route


def test_demo_rejects_phase_only_or_premature_next_step(demo):
    names = ('armed', 'green_light_go', 'missing_green', 'supported_stop',
             'green_light_go', 'human_pause', 'supported_stop', 'rearmed',
             'green_light_go', 'arrived', 'sequence_completed')
    reasons = {'armed', 'missing_green', 'human_pause', 'rearmed'}
    entries = [dict(sim_s=i, event='green_light_hold' if name in reasons else name,
                    phase='swing', reason=name) for i, name in enumerate(names)]
    steps = [dict(takeoff_s=1.8, landing_s=2.4), dict(takeoff_s=4.8, landing_s=5.5)]
    check = demo['check_signal']
    check(entries, steps)
    with pytest.raises(RuntimeError, match='progress'):
        check(entries, steps[:1])
    with pytest.raises(RuntimeError, match='permission'):
        check(entries, steps+[dict(takeoff_s=6.9, landing_s=7.4)])
