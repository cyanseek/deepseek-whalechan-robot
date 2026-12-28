"""Run an offline external-client walk/pause/resume/gesture demonstration."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def signal_input(state, sent):
    """Change the scene during measured swing, then test a human override."""
    t = state.get('sim_s', 0)
    elapsed = t - sent[-1]['sim_s'] if sent else t
    index = len(sent)
    # A phase transition can precede physical liftoff. Wait for a measured
    # swing so the demo exercises a real step already in progress.
    contacts = state.get('feet_contact', [])
    heights = state.get('sole_clearance_m', [])
    swinging = (state.get('phase') == 'swing' and state.get('status') == 'approach'
                and len(contacts) == len(heights) == 2 and sum(contacts) == 1
                and heights[contacts.index(False)] >= .002)
    stopped = state.get('status') == 'stopped'
    if index == 0 and t >= 2.5:
        return 'command', {'text': '过来'}
    if index == 1 and t >= 3.65 and stopped:
        return 'signal', {'on': True}
    if index == 2 and swinging:
        return 'signal', {'on': False}
    if index == 3 and elapsed >= 1.7 and stopped:
        return 'signal', {'on': True}
    if index == 4 and swinging:
        return 'command', {'text': '停一下'}
    if index == 5 and elapsed >= .4:
        return 'signal', {'on': False}
    if index == 6 and elapsed >= .55:
        return 'signal', {'on': True}
    if index == 7 and elapsed >= 1.45 and stopped:
        return 'command', {'text': '继续'}
    if index == 8 and state.get('status') == 'arrived':
        return 'sequence', {'actions': ['wave', 'nod']}
    return None


def check_signal(events, steps):
    expected = ['armed', 'green_light_go', 'missing_green', 'green_light_go',
                'human_pause', 'rearmed', 'green_light_go', 'arrived', 'sequence_completed']
    actual = [e['reason'] if e['event'] == 'green_light_hold' else e['event']
              for e in events if e['event'] in ('green_light_hold', 'green_light_go',
                                                 'arrived', 'sequence_completed')]
    if actual != expected:
        raise RuntimeError(f'Unexpected green-light sequence: {actual}')
    for i,e in enumerate(events):
        if e['event'] != 'green_light_hold' or e['reason'] not in ('missing_green', 'human_pause'):
            continue
        until = next((j for j in range(i+1,len(events)) if events[j]['event'] == 'green_light_go'),
                     len(events))
        if e['phase'] != 'swing' or not any(a['event'] == 'supported_stop' for a in events[i+1:until]):
            raise RuntimeError('Expected a swing interruption and confirmed support before restarting')
        at, restart = e['sim_s'], events[until]['sim_s']
        if sum(s['takeoff_s'] < at < s['landing_s'] for s in steps) != 1:
            raise RuntimeError('Expected exactly one measured step in progress during the interruption')
        if any(at <= s['takeoff_s'] < restart for s in steps):
            raise RuntimeError('Another step began before the next permission')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--green-light', action='store_true',
                        help='Test the visual signal, human pause, arrival and a greeting')
    parser.add_argument('--fps', type=int, choices=(30, 60), default=30)
    parser.add_argument('--first-foot', choices=('left', 'right'), default='right',
                        help='First swing foot (default: right)')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, out/'client-source.py')
    command = [sys.executable, '-X', 'utf8', str(ROOT/'tools/run_dialogue.py'),
               '--profile', 'VD29', '--behaviors', '--backend', 'commands',
               '--first-foot', args.first_foot,
               '--seconds', '30' if args.green_light else '46', '--target-x', '.55', '--target-y', '.02',
               '--port', '0', '--input-source', 'automated_demo', '--foot-view',
               '--fps', str(args.fps), '--out', str(out/'native')]
    if args.video:
        command.append('--video')
    if args.green_light:
        command.append('--green-light')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    schedule = [(3., 'command', {'text': '过来'}), (7., 'command', {'text': '停一下'}),
                (9., 'command', {'text': '继续'}),
                (15., 'sequence', {'actions': ['wave', 'tail', 'nod']}),
                (22., 'command', {'text': '停一下'}), (24., 'command', {'text': '继续'})]
    sent, failure, url = [], None, None
    if args.green_light:
        schedule = []
    start = time.monotonic()
    with (out/'console.log').open('w', encoding='utf8') as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            while process.poll() is None:
                if time.monotonic()-start > 300:
                    raise TimeoutError('Native demo exceeded 300 seconds; inspect console.log')
                try:
                    if url is None:
                        url = json.loads((out/'native/endpoint.json').read_text('utf8'))['url']
                    with opener.open(url+'/state', timeout=2) as response:
                        state = json.load(response)
                except (OSError, json.JSONDecodeError, urllib.error.URLError):
                    time.sleep(.05)
                    continue
                message = signal_input(state, sent) if args.green_light else None
                if schedule and state.get('sim_s', 0) >= schedule[0][0]:
                    message = schedule.pop(0)[1:]
                if message is not None:
                    route, payload = message
                    request = urllib.request.Request(url+'/'+route, data=json.dumps(payload).encode(),
                                                     headers={'Content-Type': 'application/json'})
                    with opener.open(request, timeout=2) as response:
                        if response.status != 202:
                            raise RuntimeError('Command was not queued')
                    sent.append(dict(sim_s=state['sim_s'], route=route, payload=payload))
                time.sleep(.03)
            if process.returncode:
                raise RuntimeError('Native process failed; inspect native/run.json and console.log')
            run = json.loads((out/'native/run.json').read_text('utf8'))
            events = run['events']
            if args.green_light:
                check_signal(events, run['metrics']['footstep_events'])
            if (schedule or run['failure'] is not None or run['final_phase'] != 'ready' or
                    (not args.green_light and sum(e['event'] == 'sequence_resumed' for e in events) != 2) or
                    not any(e['event'] == 'sequence_completed' for e in events) or
                    min(run['metrics']['confirmed_steps_by_foot']) < 1):
                raise RuntimeError('Demo did not meet its measured completion conditions')
            if run['metrics']['footstep_events'][0]['side'] != args.first_foot:
                raise RuntimeError('First measured landing did not match the selected foot')
        except (Exception, KeyboardInterrupt) as exc:
            failure = type(exc).__name__+': '+str(exc)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
    report = dict(failure=failure, inputs=sent, wall_s=time.monotonic()-start,
                  command=command, evidence='offline automated external text client; native prescribed contact controller')
    (out/'client.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({'failure': failure, 'output': str(out)}, ensure_ascii=False))
    return 1 if failure else 0


if __name__ == '__main__':
    raise SystemExit(main())
