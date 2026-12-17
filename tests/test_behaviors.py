import threading,time
import mujoco,numpy as np,pytest
from opendafeiyu.bluefatfish_v24 import build_scene
from opendafeiyu.bluefatfish_v29 import FeedbackController
from opendafeiyu.behaviors import BehaviorController
from opendafeiyu.dialogue import command_task
from opendafeiyu.tasks import Detection

@pytest.fixture(scope='module')
def scene():return build_scene()

def runtime(scene,translator=None):
    m,_,_,b=scene;d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    return m,d,BehaviorController(FeedbackController(m,d,b),translator)

def advance(m,d,c,seconds):
    for _ in range(round(seconds/m.opt.timestep)):
        if round(d.time/m.opt.timestep)%2==0:
            arrays=(d.qpos,d.qvel,d.xfrc_applied,d.qfrc_applied)
            before=[x.copy() for x in arrays];c.tick({},float(d.time))
            for x,y in zip(before,arrays):np.testing.assert_array_equal(x,y)
        c.low.apply_actuation();mujoco.mj_step(m,d)
        assert c.low.phase!='failed'
        assert np.all(abs(d.actuator_force)<=m.actuator_forcerange[:,1]+1e-7)

def test_body_angular_velocity_at_a_quarter_turn(scene):
    m, d, c = runtime(scene)
    # A half-turn of the model faces world +Y, with left along world -X.
    start = m.qpos0.copy()
    start[3:7] = [0., 0., 0., 1.]
    end = start.copy()
    dt = .001
    world_delta = np.empty(4)
    mujoco.mju_axisAngle2Quat(world_delta, np.array([2., 1., 2.]) / 3., .3 * dt)
    mujoco.mju_mulQuat(end[3:7], world_delta, start[3:7])
    mujoco.mj_differentiatePos(m, d.qvel, dt, start, end)
    np.testing.assert_allclose(c.low.base_angular_velocity(), [.1, -.2, .2], atol=1e-12)


def test_sequence_pause_resume_finishes_only_on_feedback(scene):
    m,d,c=runtime(scene);advance(m,d,c,3)
    c.submit('打个招呼',float(d.time));advance(m,d,c,1)
    c.submit('停一下',float(d.time));advance(m,d,c,2)
    assert c.status=='stopped' and c.behavior_state()['can_resume']
    assert c.saved==['wave','tail','nod']
    c.submit('继续',float(d.time));advance(m,d,c,18)
    assert c.behavior_status=='complete' and not c.saved and all(c.low.contacts())
    done=[e['token'] for e in c.events if e['event']=='sequence_step_completed']
    assert done==['wave','tail','nod']
    assert sum(e['event']=='sequence_completed' for e in c.events)==1

def test_cancel_clears_future_steps_and_resume_does_not_restart(scene):
    m,d,c=runtime(scene);advance(m,d,c,3)
    c.submit_sequence(['tail','nod'],float(d.time));advance(m,d,c,1)
    c.submit('取消任务',float(d.time));advance(m,d,c,2)
    c.submit('继续',float(d.time));advance(m,d,c,3)
    assert c.status=='stopped' and not c.plan and not c.saved
    assert not any(e['event']=='sequence_step_completed' for e in c.events)


def test_repeated_stops_wait_for_native_head_return_without_delaying_confirmation(scene):
    m, d, c = runtime(scene)
    advance(m, d, c, 3)
    c.submit_sequence(['look_left', 'nod'], float(d.time))
    advance(m, d, c, 1)
    assert c.low.head_action == 'look_left' and not c.low.head_settled()
    start = float(d.time)
    initial_speed = np.linalg.norm(d.qvel[:2])
    forward = np.empty(3)
    mujoco.mju_rotVecQuat(forward, np.array([0., -1., 0.]), d.qpos[3:7])
    heading = forward[:2] / np.linalg.norm(forward[:2])
    for _ in range(32):
        c.submit('停一下', float(d.time))
        advance(m, d, c, .08)
        if not c.low.feedback_settled():
            assert c.status == 'stopping'
    assert c.status == 'stopped' and c.low.feedback_settled() and all(c.low.contacts())
    assert c.saved == ['look_left', 'nod']
    stops = [e for e in c.events if e['event'] == 'supported_stop' and e['sim_s'] >= start]
    assert len(stops) == 1
    assert stops[0]['latency_sim_s'] == pytest.approx(stops[0]['sim_s'] - start)
    motion = stops[0]['stop_motion']
    assert motion['request_sim_s'] == start
    assert motion['feet_contact_at_request'] == [True, True]
    assert motion['peak_distance_xy_m'] >= np.linalg.norm(motion['displacement_xy_m'])
    np.testing.assert_allclose(motion['request_forward_xy'], heading, rtol=0, atol=1e-12)
    dx, dy = motion['displacement_xy_m']
    assert motion['forward_displacement_m'] == pytest.approx(heading @ [dx, dy])
    assert motion['lateral_displacement_m'] == pytest.approx(heading @ [dy, -dx])
    for key in ('peak_forward_m', 'peak_backward_m', 'peak_abs_lateral_m'):
        assert 0 <= motion[key] <= motion['peak_distance_xy_m'] + 1e-12
    assert motion['initial_speed_xy_m_s'] == pytest.approx(initial_speed)
    assert motion['final_speed_xy_m_s'] < .03
    assert stops[0]['sim_s'] - motion['stable_since_sim_s'] >= .15
    last_unmet = motion['last_unmet_sim_s']
    assert 'feedback_settled' in last_unmet
    assert all(start <= t < motion['stable_since_sim_s'] for t in last_unmet.values())

@pytest.mark.parametrize('when', ['running', 'paused', 'model_pending'])
def test_new_conversation_cannot_resume_old_behavior(scene, when):
    started, release = threading.Event(), threading.Event()
    class Translator:
        def __init__(self): self.history = ['previous conversation']
        def __call__(self, text):
            started.set(); release.wait(10)
            return {'task': command_task('停一下'), 'mode': 'delayed_test_fixture'}
        def clear_history(self): self.history.clear()
    translator = Translator()
    m,d,c = runtime(scene,translator)
    try:
        advance(m,d,c,3)
        c.submit_sequence(['tail','nod'],float(d.time)); advance(m,d,c,1)
        old_future = None
        if when == 'paused':
            c.submit('停一下',float(d.time)); advance(m,d,c,2)
            assert c.saved
        elif when == 'model_pending':
            c.submit('稍等，我还没准备好',float(d.time)); c.poll(float(d.time))
            assert started.wait(2) and c._pending_resume
            old_future = c.pending[0][1]
        c.submit('新对话',float(d.time))
        assert not translator.history and not c.plan and not c.saved and not c._pending_resume
        release.set()
        if old_future: old_future.result(timeout=2)
        c.poll(float(d.time))
        c.submit('继续',float(d.time)); advance(m,d,c,3)
        assert c.low.phase == 'ready' and c.stop_requested is None and all(c.low.contacts())
        assert c.action is None and not c.behavior_state()['can_resume']
        assert not any(e['event'] == 'sequence_step_completed' for e in c.events)
        assert any(e['event'] == 'supported_stop' for e in c.events)
        c.submit_sequence(['nod'],float(d.time)); advance(m,d,c,5)
        assert c.behavior_status == 'complete'
    finally:
        release.set(); c.close()


def test_invalid_sequence_is_atomic_and_new_intent_replaces_saved(scene):
    m,d,c=runtime(scene);advance(m,d,c,3);c.submit_sequence(['wave','tail'],float(d.time))
    generation=c.generation
    with pytest.raises(ValueError):c.submit_sequence(['wave','raw_joints'],float(d.time))
    with pytest.raises(ValueError):c.submit_sequence(['jump'],float(d.time))
    assert c.generation==generation and c.plan==['wave','tail']
    c.submit('停一下',float(d.time));advance(m,d,c,1);c.submit('点头',float(d.time));advance(m,d,c,5)
    assert not c.saved and not c.plan and c.status=='complete'

def test_delayed_model_cannot_restart_after_pause(scene):
    release=threading.Event()
    def delayed(text):
        release.wait(4);return {'task':command_task('摆尾'),'mode':'delayed_test_fixture'}
    m,d,c=runtime(scene,delayed)
    try:
        advance(m,d,c,3);c.submit('请摆尾',float(d.time));advance(m,d,c,.1)
        c.submit('停一下',float(d.time));advance(m,d,c,1);release.set()
        end=time.perf_counter()+2
        while c.pending and time.perf_counter()<end:c.poll(float(d.time));time.sleep(.001)
        assert not c.saved and c.status=='stopped'
        assert any(e['event']=='stale_response_rejected' for e in c.events)
    finally:release.set();c.close()

def test_deadline_stops_and_discards_unfinished_routine(scene):
    m,d,c=runtime(scene);advance(m,d,c,3);c.submit_sequence(['tail','wave'],float(d.time))
    c.deadline=float(d.time)+.1;advance(m,d,c,2)
    assert c.behavior_status=='timed_out' and c.status=='stopped'
    assert not c.plan and not c.saved


def test_side_target_ends_routine_but_allows_a_new_gesture(scene):
    m, d, c = runtime(scene)
    advance(m, d, c, 3)
    c.submit_sequence(['approach:red', 'wave'], float(d.time))
    advance(m, d, c, .3)
    # Inject only the camera measurement. The controller and support are native.
    c.tick({'red': Detection('red', .4, .7, 60)}, float(d.time))
    assert c.status == 'stopping' and c.behavior_status == 'failed'
    advance(m, d, c, 1)
    assert c.status == 'stopped' and all(c.low.contacts())
    c.submit('停一下', float(d.time))
    c.submit('继续', float(d.time))
    assert not c.behavior_state()['can_resume'] and c.action is None
    c.submit_sequence(['nod'], float(d.time))
    advance(m, d, c, 5)
    assert c.behavior_status == 'complete' and all(c.low.contacts())
    assert [e['token'] for e in c.events if e['event'] == 'sequence_step_completed'] == ['nod']
    assert not any(e['event'] == 'sequence_resumed' for e in c.events)


def test_model_pause_preserves_remaining_routine_for_resume(scene):
    release=threading.Event()
    def delayed(text):
        release.wait(10);return {'task':command_task('停一下'),'mode':'delayed_test_fixture'}
    m,d,c=runtime(scene,delayed)
    try:
        advance(m,d,c,3);c.submit('打个招呼',float(d.time));advance(m,d,c,.5)
        c.submit('稍等，先别动了',float(d.time));advance(m,d,c,.1)
        assert not c.behavior_state()['can_resume']
        release.set();end=time.perf_counter()+2
        while c.pending and time.perf_counter()<end:c.poll(float(d.time));time.sleep(.001)
        advance(m,d,c,2)
        assert c.status=='stopped' and c.behavior_status=='paused'
        assert c.saved==['wave','tail','nod']
        c.submit('继续',float(d.time));advance(m,d,c,18)
        assert c.behavior_status=='complete' and not c.saved
        assert [e['token'] for e in c.events if e['event']=='sequence_step_completed']==['wave','tail','nod']
    finally:release.set();c.close()


@pytest.mark.parametrize('followup', ['停一下', '再等我一会'])
def test_pause_while_model_pending_stops_and_resumes_physically(scene,followup):
    release,started=threading.Event(),threading.Event()
    def delayed(text):
        if text=='稍等，先别动了':
            started.set();release.wait(20)
            return {'task':command_task('摆尾'),'mode':'delayed_test_fixture'}
        return {'task':command_task('停一下'),'mode':'test_fixture'}
    m,d,c=runtime(scene,delayed)
    try:
        advance(m,d,c,3);c.submit_sequence(['tail','nod'],float(d.time));advance(m,d,c,.5)
        c.submit('稍等，先别动了',float(d.time));c.poll(float(d.time))
        assert started.wait(2)
        stale=c.pending[0][1]
        c.submit(followup,float(d.time));c.poll(float(d.time))
        if followup!='停一下':
            c.pending[-1][1].result(timeout=2);c.poll(float(d.time))
        advance(m,d,c,2)
        assert c.status=='stopped' and c.saved==['tail','nod'] and all(c.low.contacts())
        release.set();stale.result(timeout=2);c.poll(float(d.time))
        assert c.action is None and c.saved==['tail','nod']
        c.submit('继续',float(d.time));advance(m,d,c,12)
        assert c.behavior_status=='complete' and c.low.phase=='ready' and all(c.low.contacts())
        assert [e['token'] for e in c.events if e['event']=='sequence_step_completed']==['tail','nod']
        assert any(e['event']=='stale_response_rejected' for e in c.events)
    finally:release.set();c.close()


@pytest.mark.parametrize('replacement', ['点头', '取消任务'])
def test_stale_model_pause_cannot_restore_replaced_routine(scene,replacement):
    release=threading.Event()
    def delayed(text):
        release.wait(10);return {'task':command_task('停一下'),'mode':'delayed_test_fixture'}
    m,d,c=runtime(scene,delayed)
    try:
        advance(m,d,c,3);c.submit('打个招呼',float(d.time));advance(m,d,c,.5)
        c.submit('稍等，先别动了',float(d.time));advance(m,d,c,.1)
        if replacement=='点头':c.submit_sequence(['nod'],float(d.time))
        else:c.submit(replacement,float(d.time))
        release.set();end=time.perf_counter()+2
        while c.pending and time.perf_counter()<end:c.poll(float(d.time));time.sleep(.001)
        advance(m,d,c,5)
        assert not c.saved and not c.behavior_state()['can_resume']
        assert any(e['event']=='stale_response_rejected' for e in c.events)
        assert [e['token'] for e in c.events if e['event']=='sequence_step_completed']==(['nod'] if replacement=='点头' else [])
    finally:release.set();c.close()
