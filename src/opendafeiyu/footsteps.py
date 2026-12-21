"""Measure footfalls from contact and sole motion, independently of planner counters."""
import math
from collections import deque

import numpy as np


class FootstepTracker:
    """Confirm a step only after lift, forward travel and sustained loaded landing.

    Inputs are measured simulation quantities. Contact chatter shorter than 30 ms
    cannot confirm a landing. Samples more than 50 ms apart discard a pending step
    and end observation of any confirmed landing at its last loaded sample.
    """
    def __init__(self):
        self.last_time = None
        self.feet = [self._empty(), self._empty()]
        self.events = []
        self._counts = [0, 0]
        self.gaps = 0

    @property
    def confirmed_steps_by_foot(self):
        """Return a snapshot without copying the event history at each tick."""
        return self._counts.copy()

    @staticmethod
    def _empty():
        return dict(anchor=None, loaded_since=None, swing=None, active_landing=None)

    @staticmethod
    def _incoming_speed(samples):
        if len(samples) < 2:
            return None
        (t0, xy0), (t1, xy1) = samples
        return float(np.linalg.norm(xy1 - xy0) / (t1 - t0))

    def sample(self, now, positions, clearance, loaded, forward, walking):
        positions = np.asarray(positions, dtype=float)
        clearance = np.asarray(clearance, dtype=float)
        forward = np.asarray(forward, dtype=float)
        loaded = np.asarray(loaded)
        if (not math.isfinite(now) or positions.shape != (2, 3) or
                clearance.shape != (2,) or forward.shape != (2,) or
                loaded.shape != (2,) or loaded.dtype != np.dtype(bool) or
                not all(np.isfinite(x).all() for x in (positions, clearance, forward)) or
                np.linalg.norm(forward) < 1e-8):
            raise ValueError('Invalid footstep measurement')
        if self.last_time is not None and now <= self.last_time:
            raise ValueError('Footstep timestamps must increase')
        if self.last_time is not None and now - self.last_time > .050001:
            self.feet = [self._empty(), self._empty()]
            self.gaps += 1
        self.last_time = now
        heading = forward / np.linalg.norm(forward)
        for side, state in enumerate(self.feet):
            # Follow the first stretch of load even if walking has since stopped.
            event = state['active_landing']
            if event is not None:
                if loaded[side]:
                    event['loaded_through_s'] = now
                else:
                    event['first_unloaded_s'] = now
                    state['active_landing'] = None
            if loaded[side]:
                if state['loaded_since'] is None:
                    state['loaded_since'] = now
                swing = state['swing']
                if swing is not None:
                    if swing['first_load'] is None:
                        swing['first_load'] = now
                    if swing['landing'] is None:
                        swing['landing'] = (now, positions[side].copy())
                    landed, point = swing['landing']
                    if now - landed >= .03 - 1e-8:
                        advance = float((point[:2] - swing['start'][:2]) @ swing['heading'])
                        if (landed - swing['time'] >= .03 - 1e-8 and
                                swing['peak'] >= .003 and advance >= .005):
                            event = dict(side=('left', 'right')[side],
                                takeoff_s=swing['time'], landing_s=landed, confirmed_s=now,
                                first_load_s=swing['first_load'],
                                transient_load_count=swing['transient_loads'],
                                pre_load_speed_xy_m_s=self._incoming_speed(swing['incoming']),
                                loaded_through_s=now, first_unloaded_s=None,
                                peak_clearance_m=swing['peak'], advance_m=advance)
                            self.events.append(event)
                            state['active_landing'] = event
                            self._counts[side] += 1
                        state['swing'] = None
                if now - state['loaded_since'] >= .03 - 1e-8:
                    state['anchor'] = positions[side].copy()
            else:
                state['loaded_since'] = None
                if state['swing'] is None and state['anchor'] is not None and walking:
                    state['swing'] = dict(time=now, start=state['anchor'].copy(),
                                          heading=heading.copy(), peak=0., landing=None,
                                          first_load=None, transient_loads=0, incoming=deque(maxlen=2))
                swing = state['swing']
                if swing is not None:
                    # Freeze the approach samples at first load, even if the foot rebounds.
                    if swing['first_load'] is None:
                        swing['incoming'].append((now, positions[side, :2].copy()))
                    if swing['landing'] is not None:
                        swing['transient_loads'] += 1
                        swing['landing'] = None
                    swing['peak'] = max(swing['peak'], float(clearance[side]))

    def report(self):
        sides = [event['side'] for event in self.events]
        return dict(confirmed_steps_by_foot=self.confirmed_steps_by_foot,
                    alternating_transitions=sum(a != b for a, b in zip(sides, sides[1:])),
                    footstep_events=[dict(event) for event in self.events],
                    footstep_sampling_gaps=self.gaps,
                    footstep_definition='Measured lift >=3mm, forward sole travel >=5mm, flight >=30ms, loaded landing >=30ms; left/right. Independent of planner count.')
