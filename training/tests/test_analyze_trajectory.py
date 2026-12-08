import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from whalechan_training.analyze_trajectory import analyze_trajectory


def row(t=2.02, command=.05):
    return dict(t=t, command=[command, 0., 0.], qpos=[.1, .2, .3, 1., 0., 0., 0.],
                speed_m_s=.03, horizontal_speed_m_s=.03, angular_speed_rad_s=.1,
                normal_force=[8., 2.], obs=[0.] * 124)


def save(tmp_path, rows):
    path = tmp_path / "鲸鱼 trajectory.json"
    path.write_text(json.dumps(rows), encoding="utf-8-sig")
    return path


def test_saved_trajectory_records_provenance_and_keeps_original_bytes(tmp_path):
    path = save(tmp_path, [row()])
    before = path.read_bytes()
    report = analyze_trajectory(path)
    assert report["analysis"] == "offline_recorded_trajectory"
    assert report["source_sha256"] == hashlib.sha256(before).hexdigest()
    assert report["recorded_samples"] == 1 and report["initial_stand_s"] == 2
    assert report["walking_speed_windows"][0]["mae_m_s"] == pytest.approx(.02)
    assert report["support_windows"][0]["left_normal_force_share"] == .8
    # Older records without angles still produce the other diagnostics.
    assert report["posture_windows"][0]["invalid_samples"] == 1
    assert report["posture_windows"][0]["sampled_max_tilt_deg"] is None
    assert "qualified" not in report and "neural_policy" not in report
    assert path.read_bytes() == before


def test_immediate_schedule_and_empty_recording(tmp_path):
    path = save(tmp_path, [row(.02)])
    assert analyze_trajectory(path)["walking_speed_windows"][0]["samples"] == 0
    report = analyze_trajectory(path, start_immediately=True)
    assert report["initial_stand_s"] == 0
    assert report["walking_speed_windows"][0]["samples"] == 1
    assert report["support_windows"][0]["samples"] == 1
    path.write_text("[]", encoding="utf-8")
    empty = analyze_trajectory(path)
    assert empty["recorded_samples"] == 0
    assert all(not w["complete"] and w["net_drift_m"] is None for w in empty["stop_windows"])


def test_posture_fields_survive_offline_loading_and_cli_without_runtime(tmp_path):
    sample = row(.02)
    sample.update(tilt_rad=0., heading_error_rad=0.)
    path = save(tmp_path, [sample]); out = tmp_path / "posture.json"
    result = invoke(path, out, "--start-immediately")
    assert result.returncode == 0, result.stderr
    posture = json.loads(out.read_text())["posture_windows"][0]
    assert posture["samples"] == 1 and posture["invalid_samples"] == 0
    assert posture["sampled_max_tilt_deg"] == 0.
    assert posture["final_heading_error_deg"] == 0.


def test_partial_stop_and_invalid_metric_samples_remain_visible(tmp_path):
    walking = row()
    walking["speed_m_s"] = float("nan")
    walking["normal_force"] = [-1., 2.]
    boundary = row(8.)
    stop = row(8.02, 0.)
    stop["qpos"][0] += .03
    report = analyze_trajectory(save(tmp_path, [walking, boundary, stop]))
    assert report["walking_speed_windows"][0]["invalid_samples"] == 1
    assert report["walking_speed_windows"][0]["mae_m_s"] is None
    assert report["support_windows"][0]["invalid_samples"] == 1
    assert report["support_windows"][0]["mean_normal_force_n"] is None
    assert report["stop_windows"][0]["net_drift_m"] == pytest.approx(.03)
    assert not report["stop_windows"][0]["complete"]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("field,value", [("t", float("nan")), ("command", [0.]),
                                        ("qpos", [0.]), ("horizontal_speed_m_s", None)])
def test_invalid_core_fields_report_row_number(tmp_path, field, value):
    bad = row(); bad[field] = value
    with pytest.raises(ValueError, match="trajectory row 1"):
        analyze_trajectory(save(tmp_path, [row(), bad]))


def test_wrong_top_level_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="JSON array"):
        analyze_trajectory(save(tmp_path, {"rows": []}))


def invoke(path, out, *extra):
    # This subprocess cannot import a physics engine, policy runtime or GPU stack.
    script = """
import sys
class NoRuntime:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'mujoco', 'onnxruntime', 'torch', 'mjlab', 'warp'}:
            raise AssertionError('Offline analysis imported ' + fullname)
sys.meta_path.insert(0, NoRuntime())
from whalechan_training.analyze_trajectory import main
main()
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]), PYTHONUTF8="1")
    return subprocess.run([sys.executable, "-c", script, str(path), "--out", str(out), *extra],
                          capture_output=True, text=True, encoding="utf-8", env=env)


def test_cli_writes_offline_report_and_preserves_existing_output(tmp_path):
    path = save(tmp_path, [row(.02)])
    out = tmp_path / "报告" / "analysis.json"
    result = invoke(path, out, "--start-immediately")
    assert result.returncode == 0, result.stderr
    before = out.read_bytes()
    assert json.loads(before)["walking_speed_windows"][0]["samples"] == 1
    assert invoke(path, out).returncode == 2
    assert out.read_bytes() == before
    original = path.read_bytes()
    assert invoke(path, path).returncode == 2
    assert path.read_bytes() == original


@pytest.mark.parametrize("content", ["{", '[{"t": 1}]'])
def test_cli_bad_input_keeps_source_and_leaves_no_report(tmp_path, content):
    path = tmp_path / "broken.json"; path.write_text(content, encoding="utf-8")
    out = tmp_path / "analysis.json"
    result = invoke(path, out)
    assert result.returncode == 2 and "Analysis failed:" in result.stderr
    assert not out.exists() and path.read_text(encoding="utf-8") == content


def test_cli_html_is_standalone_and_preserves_json_metrics(tmp_path):
    rows = [row(2.02), row(2.04), row(2.06)]
    for sample in rows:
        sample.update(tilt_rad=.1, heading_error_rad=-.2)
    path = save(tmp_path, rows); out = tmp_path / "report.json"
    html = tmp_path / "图表" / "report.html"
    result = invoke(path, out, "--html", str(html))
    assert result.returncode == 0, result.stderr
    report = json.loads(out.read_text())
    assert report == analyze_trajectory(path)
    text = html.read_text(encoding="utf8")
    assert report["source_sha256"] in text and "3 帧" in text
    assert text.count('<svg ') == 5 and '<polyline ' in text
    assert '<script' not in text and 'src=' not in text and 'href=' not in text
    assert 'not a new rollout or qualification' in text


@pytest.mark.parametrize("existing", ["json", "html"])
def test_html_request_preserves_existing_reports_before_creating_other_output(tmp_path, existing):
    path = save(tmp_path, [row()])
    out, html = tmp_path / "report.json", tmp_path / "report.html"
    saved = out if existing == "json" else html
    saved.write_text("keep", encoding="utf8")
    result = invoke(path, out, "--html", str(html))
    assert result.returncode == 2 and saved.read_text() == "keep"
    assert not (html if existing == "json" else out).exists()


@pytest.mark.parametrize("collision", ["same_output", "html_source", "json_source"])
def test_html_and_json_paths_cannot_overwrite_each_other_or_input(tmp_path, collision):
    path = save(tmp_path, [row()]); before = path.read_bytes()
    out, html = tmp_path / "report.json", tmp_path / "report.html"
    if collision == "same_output": html = out
    elif collision == "html_source": html = path
    else: out = path
    assert invoke(path, out, "--html", str(html)).returncode == 2
    assert path.read_bytes() == before
    assert not (tmp_path / "report.json").exists()
    assert not (tmp_path / "report.html").exists()


def test_plot_source_name_is_escaped(tmp_path):
    from whalechan_training.analyze_trajectory import _analyze
    from whalechan_training.trajectory_html import trajectory_html
    report, rows = _analyze(save(tmp_path, [row()]).read_bytes())
    text = trajectory_html(report, rows, source_name='<img src=x onerror="bad()">')
    assert '<img' not in text and '&lt;img' in text and '&quot;bad()&quot;' in text


def test_curves_break_at_missing_invalid_reordered_samples_and_heading_wraps():
    from whalechan_training.trajectory_html import _segments
    assert _segments([.02, .04, .08, .1, .12, .1, .14], [1, 2, 3, None, 4, 5, 6]) == [
        [(.02, 1), (.04, 2)], [(.08, 3)], [(.12, 4)], [(.1, 5)], [(.14, 6)]]
    assert _segments([.02, .04, .06], [179, -179, -178], wrapped=True) == [
        [(.02, 179)], [(.04, -179), (.06, -178)]]


@pytest.mark.parametrize("rows", [[], [row()]])
def test_empty_and_legacy_records_show_missing_angles_without_fabricated_values(tmp_path, rows):
    path = save(tmp_path, rows); out = tmp_path / "report.json"; html = tmp_path / "report.html"
    assert invoke(path, out, "--html", str(html)).returncode == 0
    text = html.read_text(encoding="utf8")
    assert 'No valid samples' in text and '不完整 Partial' in text
    # No invalid SVG coordinates, including empty recordings with no time extent.
    import re
    svg = ''.join(re.findall(r'<svg .*?</svg>', text))
    assert 'nan' not in svg.lower() and 'inf' not in svg.lower()


def support_chart(tmp_path, forces):
    import re
    import xml.etree.ElementTree as ET
    from whalechan_training.analyze_trajectory import _analyze
    from whalechan_training.trajectory_html import trajectory_html
    samples = [dict(row(2.02 + i * .02), normal_force=force)
               for i, force in enumerate(forces)]
    report, rows = _analyze(save(tmp_path, samples).read_bytes())
    text = trajectory_html(report, rows, source_name="trajectory.json")
    charts = [ET.fromstring(svg) for svg in re.findall(r'<svg .*?</svg>', text)]
    chart = next(svg for svg in charts if 'Sole normal forces' in svg.attrib['aria-label'])
    return chart, text


def test_force_chart_keeps_left_right_order_and_sampled_support_summary(tmp_path):
    chart, text = support_chart(tmp_path, [[10., 2.], [2., 10.]])
    curves = chart.findall('polyline')
    assert len(curves) == 2
    for curve, values in zip(curves, ([10., 2.], [2., 10.])):
        points = [tuple(map(float, pair.split(','))) for pair in curve.attrib['points'].split()]
        for i, ((x, y), value) in enumerate(zip(points, values)):
            assert x == pytest.approx(66 + (2.02 + i * .02) / 20 * 820, abs=.000501)
            assert y == pytest.approx(16 + (10.8 - value) / 11.6 * 120, abs=.000501)
    assert 'Left force share' in text and 'Both loaded' in text
    assert '<td>50.0%</td>' in text and '<td>100.0%</td>' in text
    assert '2 · 不完整 Partial' in text
    assert 'not contact duration, confirmed steps or balance' in text


@pytest.mark.parametrize('invalid', [None, [], [1.], [[1.], [2.]],
                                    [float('nan'), 2.], [1., -2.], [1., float('inf')]])
def test_invalid_force_pair_breaks_both_curves_without_zero_fill(tmp_path, invalid):
    chart, text = support_chart(tmp_path, [[10., 2.], invalid, [2., 10.]])
    assert not chart.findall('polyline')
    assert len(chart.findall('circle')) == 4
    # Both series are absent at the invalid sample, even if one side is valid.
    assert 'Missing/invalid: 2' in text
    assert '<td>3 · 不完整 Partial</td><td>1</td><td>—</td><td>—</td><td>—</td><td>—</td>' in text


def test_zero_force_pairs_remain_valid_but_have_no_force_share(tmp_path):
    chart, text = support_chart(tmp_path, [[0., 0.], [0., 0.]])
    assert len(chart.findall('polyline')) == 2
    assert '<td>2 · 不完整 Partial</td><td>0</td><td>0.000</td><td>0.000</td><td>—</td><td>0.0%</td>' in text


def stop_chart(tmp_path, samples):
    import re
    import xml.etree.ElementTree as ET
    from whalechan_training.analyze_trajectory import _analyze
    from whalechan_training.trajectory_html import trajectory_html
    report, rows = _analyze(save(tmp_path, samples).read_bytes())
    text = trajectory_html(report, rows, source_name="trajectory.json")
    charts = [ET.fromstring(svg) for svg in re.findall(r'<svg .*?</svg>', text)]
    chart = next(svg for svg in charts if 'Stop displacement' in svg.attrib['aria-label'])
    return chart, text


@pytest.mark.parametrize('origin', [(0., 0.), (10., -3.)])
def test_stop_chart_uses_each_boundary_and_centimetres(tmp_path, origin):
    samples = [row(8.), row(8.02, 0.), row(8.04, 0.), row(17.), row(17.02, 0.)]
    xy = [origin, (origin[0]+.03, origin[1]+.04), (origin[0]+.006, origin[1]+.008),
          (origin[0]+2, origin[1]+1), (origin[0]+2.012, origin[1]+1.016)]
    for r, point in zip(samples, xy): r['qpos'][:2] = point
    chart, text = stop_chart(tmp_path, samples)
    curves = chart.findall('polyline'); assert len(curves) == 2
    points = [tuple(map(float, pair.split(','))) for curve in curves for pair in curve.attrib['points'].split()]
    for (x, y), t, distance in zip(points, [8., 8.02, 8.04, 17., 17.02], [0., 5., 1., 0., 2.]):
        assert x == pytest.approx(66 + t/20*820, abs=.000501)
        assert y == pytest.approx(16 + (5.4-distance)/5.8*120, abs=.000501)
    assert '<td>2 · 不完整 Partial</td><td>1.000</td><td>5.000</td>' in text
    assert '<td>1 · 不完整 Partial</td><td>2.000</td><td>2.000</td>' in text
    assert 'not distance travelled or foot slip' in text


def test_missing_stop_boundary_keeps_drift_unknown_but_keeps_end_speed(tmp_path):
    chart, text = stop_chart(tmp_path, [row(8.02, 0.), row(8.04, 0.)])
    assert not chart.findall('polyline') and not chart.findall('circle')
    assert '<td>2 · 不完整 Partial</td><td>—</td><td>—</td><td>0.030</td><td>0.100</td>' in text


def test_stop_curve_breaks_at_gap_and_ignores_nonzero_commands(tmp_path):
    samples = [row(8.), row(8.02, 0.), row(8.04, 0.), row(8.06, 0.), row(8.1, 0.)]
    samples[2]['command'] = [0., .1, 0.]
    chart, text = stop_chart(tmp_path, samples)
    assert len(chart.findall('polyline')) == 1 and len(chart.findall('circle')) == 2
    assert '<td>3 · 不完整 Partial</td>' in text


def test_stop_boundary_tolerates_native_clock_roundoff(tmp_path):
    samples = [row(8.+1e-9), row(8.02+1e-9, 0.)]
    samples[1]['qpos'][0] += .02
    chart, text = stop_chart(tmp_path, samples)
    assert len(chart.findall('polyline')) == 1
    assert '<td>1 · 不完整 Partial</td><td>2.000</td><td>2.000</td>' in text


def speed_table(tmp_path, samples, *, immediate=False):
    import re
    import xml.etree.ElementTree as ET
    from whalechan_training.analyze_trajectory import _analyze
    from whalechan_training.trajectory_html import trajectory_html
    report, rows = _analyze(save(tmp_path, samples).read_bytes(), start_immediately=immediate)
    text = trajectory_html(report, rows, source_name="trajectory.json")
    section = text.split('<h2>分段行走速度 / Walking speed by period</h2>', 1)[1]
    table = ET.fromstring(re.search(r'<tbody>.*?</tbody>', section).group())
    return [[td.text for td in tr] for tr in table], text


def test_speed_table_exposes_tracking_error_even_when_means_match(tmp_path):
    samples = [dict(row(2.02 + i * .02), speed_m_s=v)
               for i, v in enumerate([-.01, .07, .09])]
    table, text = speed_table(tmp_path, samples)
    assert table[0][:3] == ['2–8s', '3 · 不完整 Partial', '0']
    assert [float(v) for v in table[0][3:]] == pytest.approx([.05, .05, 0., .04, .043])
    assert table[1] == ['11–17s', '0 · 不完整 Partial', '0', *['—'] * 5]
    assert 'Measured − command' in text and 'RMSE m/s' in text


@pytest.mark.parametrize('invalid', [float('nan'), float('inf')])
def test_speed_table_keeps_invalid_values_unavailable(tmp_path, invalid):
    table, _ = speed_table(tmp_path, [row(), dict(row(2.04), speed_m_s=invalid)])
    assert table[0] == ['2–8s', '2 · 不完整 Partial', '1', *['—'] * 5]


def test_speed_table_keeps_zero_measured_speed_valid(tmp_path):
    table, _ = speed_table(tmp_path, [dict(row(), speed_m_s=0.)])
    assert table[0][2:] == ['0', '0.050', '0.000', '-0.050', '0.050', '0.050']


@pytest.mark.parametrize('immediate', [False, True])
def test_speed_table_uses_actual_schedule_and_preserves_gaps(tmp_path, immediate):
    start = 0 if immediate else 2
    samples = [row(start + i * .02) for i in range(1, (8-start)*50 + 1)]
    samples += [row(11 + i * .02) for i in range(1, 301)]
    table, _ = speed_table(tmp_path, samples, immediate=immediate)
    assert table[0][:2] == [f'{start}–8s', f'{(8-start)*50} · 完整 Complete']
    assert table[1][:2] == ['11–17s', '300 · 完整 Complete']
    samples.pop(10)
    partial, _ = speed_table(tmp_path, samples, immediate=immediate)
    assert partial[0][1] == f'{(8-start)*50-1} · 不完整 Partial'
    assert partial[0][2:] == table[0][2:]
