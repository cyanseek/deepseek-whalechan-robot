"""Native checks for the optional VD28 profile; no model/physics substitute."""
import mujoco
import numpy as np
import pytest

pytest.importorskip('clarabel', reason='Install requirements-contact.txt for VD28 native checks')
from opendafeiyu.bluefatfish_v24 import build_scene
from opendafeiyu.bluefatfish_v28 import ContactWalkController
from opendafeiyu.dialogue import InteractionController
from opendafeiyu.motion_metrics import MotionMetrics
from opendafeiyu.tasks import Detection


@pytest.fixture(scope='module')
def built():
    return build_scene()


def runtime(built, **options):
    m, _, _, b = built
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    low = ContactWalkController(m, d, b, **options)
    return m, d, low, MotionMetrics(m, low)


def advance(m, d, low, metrics, seconds, command=None, interaction=None):
    command = np.zeros(7) if command is None else command
    for _ in range(round(seconds/m.opt.timestep)):
        before = [a.copy() for a in (d.qpos, d.qvel, d.mocap_pos, d.mocap_quat, d.qfrc_applied, d.xfrc_applied)]
        if round(d.time/m.opt.timestep) % 2 == 0:
            if interaction:
                interaction.tick({}, float(d.time))
            else:
                low.update(command, 'approach' if command[0] else 'idle')
        low.apply_actuation()
        for old, current in zip(before, (d.qpos, d.qvel, d.mocap_pos, d.mocap_quat, d.qfrc_applied, d.xfrc_applied)):
            np.testing.assert_array_equal(old, current)
        mujoco.mj_step(m, d)
        assert np.all(np.abs(d.actuator_force) <= m.actuator_forcerange[:, 1]+1e-7)
        if round(d.time/m.opt.timestep) % 10 == 0:
            sample = metrics.sample(d, low.phase in ('shift', 'swing', 'land'))
            assert sample['tilt_rad'] < .15
            assert not metrics.other_floor


@pytest.mark.parametrize('options, expected', [({}, 'right'), ({'first_foot': 'left'}, 'left')])
def test_real_foot_lift_and_stop_resume_without_state_writes(built, options, expected):
    m, d, low, metrics = runtime(built, **options)
    advance(m, d, low, metrics, 3)
    moving = np.array([.12, 0, 0, 0, 0, 0, 0])
    advance(m, d, low, metrics, 4, moving)
    assert low.steps_completed >= 2
    before = low.steps_completed
    low.cancel()
    advance(m, d, low, metrics, 2)
    assert low.phase == 'ready' and all(low.contacts())
    assert low.steps_completed <= before+1
    landed = [e['side'] for e in metrics.report()['footstep_events']]
    assert landed[0] == expected
    before = low.steps_completed
    advance(m, d, low, metrics, 4, moving)
    advance(m, d, low, metrics, 2)
    assert low.steps_completed > before
    assert low.phase == 'ready' and all(low.contacts())
    assert min(metrics.report()['walking_peak_sole_clearance_m']) > .003
    # Sensor-derived footfalls independently confirm bilateral stepping.
    assert min(metrics.report()['confirmed_steps_by_foot']) >= 1
    assert metrics.report()['alternating_transitions'] >= 1
    events = metrics.report()['footstep_events']
    sides = [e['side'] for e in events]
    assert len(sides) > len(landed)
    assert all(a != b for a, b in zip(sides, sides[1:]))
    for event in events:
        assert event['takeoff_s'] < event['first_load_s'] <= event['landing_s']
        assert (event['transient_load_count'] == 0) == (event['first_load_s'] == event['landing_s'])
        if event['first_load_s'] - event['takeoff_s'] > .010001:
            assert 0 <= event['pre_load_speed_xy_m_s'] < np.inf
        assert event['loaded_through_s'] >= event['confirmed_s']
        if event['first_unloaded_s'] is None:
            assert event['loaded_through_s'] == pytest.approx(d.time)
        else:
            assert event['first_unloaded_s'] - event['loaded_through_s'] == pytest.approx(.01)
    for event, next_same_foot in zip(events, events[2:]):
        assert event['first_unloaded_s'] <= next_same_foot['takeoff_s']
    assert low.solver_residual < 1e-4


def test_invalid_first_foot_is_rejected(built):
    with pytest.raises(ValueError, match='first_foot'):
        runtime(built, first_foot='either')


def test_stopping_before_liftoff_keeps_the_selected_foot(built):
    m, d, low, metrics = runtime(built, first_foot='left')
    moving = np.array([.12, 0, 0, 0, 0, 0, 0])
    advance(m, d, low, metrics, 3)
    advance(m, d, low, metrics, .25, moving)
    assert low.phase == 'shift'
    low.cancel()
    advance(m, d, low, metrics, 1)
    assert low.phase == 'ready' and not metrics.report()['footstep_events']
    advance(m, d, low, metrics, 1.5, moving)
    assert [e['side'] for e in metrics.report()['footstep_events']] == ['left']


def test_slip_measurement_preserves_left_and_right_identity(built):
    m, d, low, _ = runtime(built)
    metrics = MotionMetrics(m, low)
    advance(m, d, low, metrics, 3)
    # Measurement fixture: isolate left-ankle velocity at a supported pose.
    d.qvel[:] = 0
    d.qvel[m.jnt_dofadr[m.joint('left_ankle_roll').id]] = .5
    mujoco.mj_forward(m, d)
    metrics = MotionMetrics(m, low)
    sample = metrics.sample(d, walking=True)
    speeds = sample['loaded_contact_speed_by_foot_m_s']
    assert speeds[0] > 1e-4
    assert speeds[1] == pytest.approx(0, abs=1e-12)
    report = metrics.report()
    assert report['loaded_contact_point_slip_by_foot_m'][0] > 0
    assert sum(report['loaded_contact_point_slip_by_foot_m']) == pytest.approx(report['loaded_contact_point_slip_m'])
    assert report['loaded_time_by_foot_s'] == pytest.approx([.01, .01])


def test_supported_gestures_and_tail_interrupt_in_native_physics(built):
    m, d, low, metrics = runtime(built)
    c = InteractionController(low)
    try:
        advance(m, d, low, metrics, 3, interaction=c)
        for word, duration in [('挥手', 5), ('摆尾', 8)]:
            c.submit(word, float(d.time))
            advance(m, d, low, metrics, duration, interaction=c)
            assert c.status == 'complete'
        c.submit('摆尾', float(d.time))
        advance(m, d, low, metrics, 2, interaction=c)
        assert low.tail_started is not None
        c.submit('停一下', float(d.time))
        advance(m, d, low, metrics, 1, interaction=c)
        assert c.status == 'stopped' and low.tail_started is None
        c.submit('跳一下', float(d.time))
        advance(m, d, low, metrics, 1, interaction=c)
        assert c.status == 'reply' and low.phase == 'ready' and all(low.contacts())
    finally:
        c.close()


def test_side_target_is_declined_in_straight_profile(built):
    m, d, low, metrics = runtime(built)
    c = InteractionController(low)
    try:
        advance(m, d, low, metrics, 3, interaction=c)
        c.submit('过来', float(d.time))
        advance(m, d, low, metrics, .2, interaction=c)
        # This is an explicit synthetic perception input, not a camera test.
        from types import SimpleNamespace
        c.tick({'red': SimpleNamespace(bearing=.4, distance=.7)}, float(d.time))
        assert c.status == 'stopping' and c.action is None
        assert any(e['event'] == 'unsupported_profile_bearing' for e in c.events)
    finally:
        c.close()
