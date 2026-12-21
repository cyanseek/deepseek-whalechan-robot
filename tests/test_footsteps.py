"""Explicit measurement fixtures exercise false-step rejection, not robot physics."""
import numpy as np
import pytest
from opendafeiyu.footsteps import FootstepTracker


def fixture():
    tracker = FootstepTracker()
    p = np.array([[0., .03, 0.], [0., -.03, 0.]])
    for tick in range(5):tracker.sample(tick*.01, p, [0., 0.], [True, True], [1., 0.], False)
    return tracker, p


def swing(tracker, p, side, start, *, height=.006, advance=.02, chatter=False):
    for tick in range(1, 9):
        loaded = np.ones(2, dtype=bool);loaded[side] = chatter and tick == 4
        clearance = np.zeros(2);clearance[side] = height
        tracker.sample(start+tick*.01, p, clearance, loaded, [1., 0.], True)
    p[side, 0] += advance
    for tick in range(9, 14):tracker.sample(start+tick*.01, p, [0., 0.], [True, True], [1., 0.], False)


def test_landing_chatter_counts_one_step_and_both_sides_alternate():
    tracker,p=fixture()
    swing(tracker,p,0,.04,chatter=True)
    swing(tracker,p,1,.17)
    r=tracker.report()
    assert r['confirmed_steps_by_foot']==[1,1]
    assert r['alternating_transitions']==1
    assert all(x['confirmed_s']-x['landing_s']>=.03-1e-8 for x in r['footstep_events'])
    left, right = r['footstep_events']
    assert left['first_load_s'] == pytest.approx(.08)
    assert left['transient_load_count'] == 1
    assert right['first_load_s'] == right['landing_s']
    assert right['transient_load_count'] == 0


def test_pre_load_speed_uses_last_two_unloaded_samples_before_any_touch():
    tracker, p = fixture()
    # Reuse the live position buffer. The last airborne interval is 20 ms.
    for t, x, y, z in [(.05, 0., 0., .004), (.06, .010, 0., .009), (.08, .013, .004, .003)]:
        p[0] = [x, y, z]
        tracker.sample(t, p, [z, 0.], [False, True], [1., 0.], True)
    # Two brief load intervals, including one that lasts more than one tick.
    for tick in range(9, 20):
        p[0] = [tick*.002, .004, 0.]
        tracker.sample(tick*.01, p, [0., 0.], [tick in (9, 10, 13) or tick >= 16, True],
                       [1., 0.], False)
    event, = tracker.report()['footstep_events']
    assert event['first_load_s'] == pytest.approx(.09)
    assert event['transient_load_count'] == 2
    assert event['pre_load_speed_xy_m_s'] == pytest.approx(.005/.02)
    assert event['landing_s'] == pytest.approx(.16)
    assert event['confirmed_s'] == pytest.approx(.19)
    assert event['advance_m'] == pytest.approx(.032)
    assert event['first_unloaded_s'] is None


def test_single_unloaded_sample_cannot_measure_incoming_speed():
    tracker, p = fixture()
    tracker.sample(.05, p, [0., .006], [True, False], [1., 0.], True)
    p[1, 0] += .02
    for t in (.09, .12):
        tracker.sample(t, p, [0., 0.], [True, True], [1., 0.], False)
    event, = tracker.report()['footstep_events']
    assert event['pre_load_speed_xy_m_s'] is None
    assert event['first_load_s'] == event['landing_s'] == .09
    assert event['transient_load_count'] == 0


@pytest.mark.parametrize('height,advance',[(.001,.03),(.006,0),(.006,-.02)])
def test_drag_stationary_lift_and_backward_motion_are_not_forward_steps(height,advance):
    tracker,p=fixture();swing(tracker,p,0,.04,height=height,advance=advance)
    assert tracker.report()['confirmed_steps_by_foot']==[0,0]


def test_sample_gap_discards_pending_flight_instead_of_imputing_landing():
    tracker,p=fixture()
    tracker.sample(.05,p,[.006,0.],[False,True],[1.,0.],True)
    p[0,0]+=.02
    for tick in range(10):tracker.sample(.2+tick*.01,p,[0.,0.],[True,True],[1.,0.],False)
    assert tracker.report()['confirmed_steps_by_foot']==[0,0]
    assert tracker.report()['footstep_sampling_gaps']==1


def test_invalid_or_repeated_sample_rejected_without_mutating_state():
    tracker,p=fixture();before=tracker.report()
    with pytest.raises(ValueError):tracker.sample(.05,p,[float('nan'),0.],[True,True],[1.,0.],True)
    with pytest.raises(ValueError):tracker.sample(.04,p,[0.,0.],[True,True],[1.,0.],True)
    assert tracker.last_time==.04 and tracker.report()==before


def test_first_unload_survives_recontact_and_stopping():
    tracker, p = fixture()
    swing(tracker, p, 0, .04)
    snapshot = tracker.report()['footstep_events'][0]
    assert snapshot['landing_s'] == pytest.approx(.13)
    assert snapshot['loaded_through_s'] == pytest.approx(.17)
    assert snapshot['first_unloaded_s'] is None

    # A pause does not end measurement. Loss of load need not imply clearance.
    for t, left in [(.18, True), (.19, False), (.20, True), (.21, False)]:
        tracker.sample(t, p, [0., 0.], [left, True], [1., 0.], False)
    event, = tracker.report()['footstep_events']
    assert event['loaded_through_s'] == .18
    assert event['first_unloaded_s'] == .19
    assert event['transient_load_count'] == 0
    assert event['pre_load_speed_xy_m_s'] == 0.
    assert snapshot['loaded_through_s'] == pytest.approx(.17)
    assert snapshot['first_unloaded_s'] is None


def test_each_landing_has_its_own_load_interval():
    tracker, p = fixture()
    swing(tracker, p, 1, .04)
    counts = tracker.confirmed_steps_by_foot
    swing(tracker, p, 0, .17)
    swing(tracker, p, 1, .30)
    first, second, third = tracker.report()['footstep_events']
    assert first['loaded_through_s'] == pytest.approx(.30)
    assert first['first_unloaded_s'] == pytest.approx(.31)
    for event in second, third:
        assert event['loaded_through_s'] == pytest.approx(.43)
        assert event['first_unloaded_s'] is None
    assert counts == [0, 1]
    assert tracker.confirmed_steps_by_foot == [1, 2]


@pytest.mark.parametrize('left', [True, False])
def test_gap_ends_load_observation_without_inventing_an_unload(left):
    tracker, p = fixture()
    swing(tracker, p, 0, .04)
    tracker.sample(.22, p, [0., 0.], [True, True], [1., 0.], False)
    tracker.sample(.28, p, [0., 0.], [left, True], [1., 0.], False)
    tracker.sample(.29, p, [0., 0.], [False, True], [1., 0.], False)
    report = tracker.report()
    event, = report['footstep_events']
    assert event['loaded_through_s'] == .22
    assert event['first_unloaded_s'] is None
    assert report['footstep_sampling_gaps'] == 1
    assert report['confirmed_steps_by_foot'] == [1, 0]
