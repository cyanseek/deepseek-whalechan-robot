"""Optional VD29 approach with an RGB permission marker and a human pause.

The scene switch is intentionally absent from this interface. Captured frames
are timestamped in simulation seconds, separately from the faster control tick.
"""
from math import isfinite

from .behaviors import BehaviorController, ROUTINES
from .dialogue import STOP_WORDS, command_task, normalized


class GreenLightController(BehaviorController):
    """In this offline mode green permits walking and red is the only goal."""

    required_frames = 3
    max_age = .15
    min_area = 40

    def __init__(self, low):
        super().__init__(low)
        self.gate = 'idle'
        self.frame_time = None
        self.streak = 0
        self.armed_at = None
        self.reason = 'idle'

    def _validate(self, actions):
        plan = super()._validate(actions)
        if any(token.startswith('approach:') for token in plan):
            raise ValueError('In green-light mode, request a single approach by text')
        return plan

    def _release(self, now, reason):
        if self.gate != 'idle':
            self.event(now, 'green_light_ended', reason=reason)
        self.gate, self.streak, self.armed_at = 'idle', 0, None
        self.reason = reason

    def _start_sequence(self, plan, now, source):
        # Release only after validation, including for named shortcuts.
        self._release(now, 'replacement')
        return super()._start_sequence(plan, now, source)

    def _stopped_reply(self):
        if self.gate == 'paused':
            return '已经停稳。即使绿灯亮起，也会等你说“继续”。'
        if self.gate == 'waiting':
            return '停稳了。连续三帧看见绿灯和红标记后，我再走。'
        if self.reason == 'timed_out':
            return '停稳了。这次走近已超时，想再试请说“过来”。'
        return super()._stopped_reply()

    def _hold(self, now, state, reason):
        # Never save an ordinary, unguarded approach for BehaviorController.
        self.plan, self.saved, self._pending_resume = [], [], []
        self.active_token = None
        self.stop_reason = None
        self.gate, self.reason = state, reason
        self.streak, self.armed_at = 0, now
        self.behavior_status = 'paused' if state == 'paused' else 'waiting_for_green'
        repeated = self.status == 'stopping' or (
            self.status == 'stopped' and all(self._stop_checks().values()))
        phase = self.low.phase
        if not repeated:
            self._halt(now)
        self._request_stop(now, 'green_light_' + reason, phase, repeated)
        self.reply = self._stopped_reply() if self.status == 'stopped' else '收到，正在收步。'
        self.event(now, 'green_light_hold', state=state, reason=reason, phase=phase)

    def submit(self, text, now, source='text_entry'):
        if not isinstance(text, str) or not text.strip() or len(text) > 500:
            raise ValueError('Input must contain 1–500 characters')
        word = normalized(text)
        task = command_task(text)
        resume = word in ('继续', '继续任务', 'resume')
        pause = self.gate != 'idle' and word in STOP_WORDS and word != 'cancel'
        approach = word == '绿灯过来' or (task['action'] == 'approach' and task['target'] == 'red')
        if approach or pause or (resume and self.gate == 'paused'):
            self.generation += 1
            self.text = text.strip()
            self.event(now, 'input_received', text=self.text, source=source)
            self.deadline = None if pause else now + 60
            self._hold(now, 'paused' if pause else 'waiting',
                       'human_pause' if pause else 'rearmed' if resume else 'armed')
            return self.generation
        if resume and self.gate in ('waiting', 'walking'):
            # Retrying resume must not hide a walk that can still start on green.
            self.event(now, 'resume_unavailable', state=self.gate)
            return self.generation
        if resume or word in ROUTINES:
            return super().submit(text, now, source)
        expired = self.gate != 'idle' and source == 'behavior_timeout'
        self._release(now, 'timed_out' if expired else 'replacement')
        if task['action'] == 'approach':
            # "green" used to mean a second destination. Do not silently turn
            # it into permission or leave a saved walk behind in this mode.
            self.generation += 1
            self.text = text.strip()
            self.event(now, 'input_received', text=self.text, source=source)
            self._hold(now, 'idle', 'green_destination_declined')
            self.deadline = None
            self.behavior_status = 'cancelled'
            self.reply = '绿灯只表示通行许可。请说“过来”向红标记走。'
            self.event(now, 'green_destination_declined', text=self.text)
            return self.generation
        return super().submit(text, now, source)

    def _observe(self, detections, now, captured_at):
        if captured_at is None or not isfinite(captured_at) or not 0 <= now - captured_at <= self.max_age:
            return 'stale_frame'
        previous = self.frame_time
        if previous is not None and captured_at < previous:
            return 'out_of_order'
        if captured_at <= self.armed_at:
            return 'before_request'
        # A missing marker is still a new exposure. A delayed clear image
        # must not count towards recovery from a newer occlusion.
        self.frame_time = captured_at
        for key in ('green', 'red'):
            det = detections.get(key)
            if (det is None or det.target != key or not isfinite(det.pixels)
                    or det.pixels < self.min_area or not isfinite(det.bearing)
                    or not isfinite(det.distance) or det.distance <= 0):
                return 'missing_' + key
        # For this scene the lamp is to the right of the goal. A green
        # distractor on the opposite side is not a valid permission signal.
        if detections['red'].bearing - detections['green'].bearing < .05:
            return 'marker_order'
        if captured_at != previous:
            gap = previous is not None and captured_at - previous > self.max_age
            self.streak = 1 if gap else min(self.streak + 1, self.required_frames)
            if gap and self.gate == 'walking':
                return 'frame_gap'
        return None

    def tick(self, detections, now, *, captured_at=None):
        if self.gate != 'idle' and self.low.phase == 'failed':
            self._release(now, 'controller_failure')
            self._halt(now)
            self.status = 'stopping'
        if self.gate in ('waiting', 'walking') and now < self.deadline:
            reason = self._observe(detections, now, captured_at)
            if reason:
                self.streak = 0
                self.reason = reason
                if self.gate == 'walking':
                    self._hold(now, 'waiting', reason)
            elif self.gate == 'waiting':
                self.reason = 'qualifying'
                if (self.streak >= self.required_frames and self.status == 'stopped'
                        and all(self._stop_checks().values())):
                    # Already halted and settled. Keep the original deadline even
                    # across repeated light changes and reacquisition attempts.
                    deadline = self.deadline
                    self.accept(self.generation, command_task('过来'), now, 'rgb_green_light')
                    self.deadline = deadline
                    self.gate, self.behavior_status, self.reason = 'walking', 'running', 'qualified'
                    self.event(now, 'green_light_go', captured_at=self.frame_time, frames=self.streak)
        command = super().tick(detections, now, captured_at=captured_at)
        if self.gate != 'idle' and self.behavior_status in ('timed_out', 'failed'):
            if self.action == 'approach':
                self._halt(now)
                self.status = 'stopping'
            self._release(now, self.behavior_status)
        if self.gate == 'walking' and self.status in ('settling_at_target', 'arrived'):
            self._release(now, 'target_reached')
            self.active_token = None
        if self.behavior_status == 'running' and self.status == 'arrived':
            self.behavior_status = 'complete'
        return command

    def behavior_state(self):
        state = super().behavior_state()
        state['green_light'] = dict(state=self.gate, frames=self.streak,
                                    required=self.required_frames, reason=self.reason,
                                    captured_at=self.frame_time)
        if self.gate == 'paused':
            state['can_resume'] = True
            state['paused_actions'] = ['green_light_approach']
        return state
