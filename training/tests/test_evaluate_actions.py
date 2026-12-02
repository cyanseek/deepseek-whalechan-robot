import json
import sys

import mujoco
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from whalechan_training import evaluate
from whalechan_training.bundle import seal
from whalechan_training.evaluate import Runtime
from whalechan_training.policy_io import OBSERVATION_ORDER, PolicyIO


def runtime():
    # The target transform only needs the recorded action mapping, not physics.
    r = Runtime.__new__(Runtime)
    r.offset = np.array([.1, -.2])
    r.scale = np.array([.05, .1])
    r.action_to_motor = [1, 0]
    r.previous = np.array([.4, -.6])
    return r


def test_finite_action_clipping_and_motor_order_are_preserved():
    r = runtime()
    np.testing.assert_allclose(r.targets([4., -2.]), [-.4, .25])
    np.testing.assert_array_equal(r.previous, [3., -2.])


@pytest.mark.parametrize("action", [
    [float("nan"), 0.], [float("inf"), 0.], [0., -float("inf")],
    .5, [.5], [[.5, .2]], [.5, .2, .1],
])
def test_invalid_policy_action_leaves_history_unchanged(action):
    r = runtime()
    with pytest.raises(ValueError, match="Policy action"):
        r.targets(action)
    np.testing.assert_array_equal(r.previous, [.4, -.6])


def test_overflowing_target_leaves_history_unchanged():
    r = runtime()
    r.scale[0] = np.finfo(float).max
    with pytest.raises(ValueError, match="joint targets"):
        r.targets([3., 0.])
    np.testing.assert_array_equal(r.previous, [.4, -.6])


def native_bundle(tmp_path):
    bundle = tmp_path / "policy"
    bundle.mkdir()
    xml = '''<mujoco><option timestep=".001"/><worldbody>
      <geom type="plane" size="2 2 .1"/>
      <body name="robot/base" pos="0 0 .3"><freejoint/>
        <geom size=".04" mass=".1"/>
        <body pos="-.06 0 0"><joint name="robot/left"/>
          <geom name="robot/left_sole" type="box" size=".02 .03 .01" mass=".05"/></body>
        <body pos=".06 0 0"><joint name="robot/right"/>
          <geom name="robot/right_sole" type="box" size=".02 .03 .01" mass=".05"/></body>
      </body></worldbody><actuator>
      <position joint="robot/left" kp="3"/><position joint="robot/right" kp="3"/>
      </actuator></mujoco>'''
    model = mujoco.MjModel.from_xml_string(xml)
    mujoco.mj_saveModel(model, "policy/model.mjb")
    (bundle / "model.xml").write_text(xml)
    c = dict(joints=["left", "right"], action_joint_names=["left", "right"],
             qpos0=model.qpos0.tolist(), qpos=model.qpos0.tolist(), joint_home=[0., 0.],
             kp=[3., 3.], kd=[.1, .1], caps=[.5, .5],
             action_offset=[0., 0.], action_scale=[.1, .1], policy_dt=.02, delay_steps=2,
             observation_order=OBSERVATION_ORDER)
    (bundle / "contract.json").write_text(json.dumps(c))
    return bundle


def timing_bundle(tmp_path, case, *, contract_changes=None):
    bundle = native_bundle(tmp_path)
    contract_path = bundle / "contract.json"
    contract = json.loads(contract_path.read_text())
    if case in ("slow_physics", "fast_physics"):
        # Only compiled runtime options change; XML still says .001 seconds.
        model = mujoco.MjModel.from_xml_string((bundle / "model.xml").read_text())
        model.opt.timestep = .002 if case == "slow_physics" else .0005
        data = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
        mujoco.mj_saveModel(model, buffer=data)
        (bundle / "model.mjb").write_bytes(data.tobytes())
    elif case == "policy_rate":
        contract["policy_dt"] = .01
    elif case == "delay":
        contract["delay_steps"] = 0
    elif case.startswith("missing_"):
        del contract[case.removeprefix("missing_")]
    contract.update(contract_changes or {})
    contract_path.write_text(json.dumps(contract))
    node = helper.make_node("Constant", [], ["actions"],
        value=helper.make_tensor("zero", TensorProto.FLOAT, [1, 2], [0., 0.]))
    graph = helper.make_graph([node], "timing-fixture",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 15])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 2])])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)],
                               ir_version=10), bundle / "policy.onnx")
    seal(bundle)
    return bundle


@pytest.mark.parametrize("case,match", [
    ("slow_physics", "model timestep"), ("fast_physics", "model timestep"),
    ("policy_rate", "policy_dt"), ("delay", "delay_steps"),
    ("missing_policy_dt", "policy_dt"), ("missing_delay_steps", "delay_steps"),
])
def test_native_runtime_rejects_incompatible_timing(tmp_path, monkeypatch, case, match):
    monkeypatch.chdir(tmp_path)
    bundle = timing_bundle(tmp_path, case)
    before = {p.name: p.read_bytes() for p in bundle.iterdir()}
    with pytest.raises(ValueError, match=match):
        Runtime(bundle)
    assert {p.name: p.read_bytes() for p in bundle.iterdir()} == before


def test_matching_timing_keeps_two_motor_ticks_of_delay(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = Runtime(timing_bundle(tmp_path, "matching"))
    target = np.array([.1, -.1])
    for tick in range(20):
        r.integrate(target)
        np.testing.assert_array_equal(r.d.ctrl, [0., 0.] if tick < 2 else target)
    assert r.d.time == pytest.approx(.02)


@pytest.mark.parametrize("change,match", [
    ({"observation_order": ["projected_gravity", "base_ang_vel", "joint_pos",
                            "joint_vel", "actions", "command"]}, "observation layout"),
    ({"actor_dim": 18}, "observation layout"),
    ({"action_joint_names": ["left", "left"]}, "one-to-one"),
    ({"action_scale": [.1]}, "Action scale"),
    ({"joint_home": [.1]}, "Joint home"),
    ({"action_offset": [float("nan"), 0.]}, "Action offset"),
])
def test_native_runtime_uses_shared_policy_contract_checks(tmp_path, monkeypatch, change, match):
    monkeypatch.chdir(tmp_path)
    bundle = timing_bundle(tmp_path, "matching", contract_changes=change)
    with pytest.raises(ValueError, match=match):
        Runtime(bundle)


@pytest.mark.parametrize("reverse_actions", [False, True])
def test_native_observations_and_targets_match_sensor_adapter(tmp_path, monkeypatch, reverse_actions):
    monkeypatch.chdir(tmp_path)
    changes = dict(joint_home=[.1, -.2], action_offset=[.05, -.1], action_scale=[.1, .2])
    if reverse_actions:
        changes['action_joint_names'] = ['right', 'left']
    r = Runtime(timing_bundle(tmp_path, "matching", contract_changes=changes))
    adapter = PolicyIO(r.c)
    r.d.qvel[3:6] = [.2, -.1, .3]
    r.d.qvel[r.vids] = [.02, -.03]
    mujoco.mj_forward(r.m, r.d)
    command = [.05, -.02, .1]
    for action in ([4., -2.], [-.25, .5]):
        rotation = r.d.xmat[r.base].reshape(3, 3)
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(r.m, r.d, mujoco.mjtObj.mjOBJ_BODY, r.base, velocity, 0)
        expected = adapter.observe(gyro_body=rotation.T @ velocity[:3], gravity_body=-rotation[2],
            joint_position=dict(zip(r.names, r.d.qpos[r.qids])),
            joint_velocity=dict(zip(r.names, r.d.qvel[r.vids])), command=command)
        np.testing.assert_array_equal(r.obs(command), expected)
        named_targets = adapter.targets(action)
        target = r.targets(action)
        np.testing.assert_array_equal(target, [named_targets[name] for name in r.motornames])
        for _ in range(20): r.integrate(target)


@pytest.mark.parametrize("after_one_tick", [False, True])
@pytest.mark.parametrize("directory", ["policy", "鲸鱼 策略"])
@pytest.mark.parametrize("failure_kind", ["action", "inference"])
def test_native_evaluation_retains_policy_failure(tmp_path, monkeypatch, capsys, after_one_tick, directory, failure_kind):
    # Small native body and a diagnostic ONNX, not a trained walking policy.
    monkeypatch.chdir(tmp_path)
    bundle = native_bundle(tmp_path)
    tensors = [helper.make_tensor("bad", TensorProto.FLOAT, [1, 2], [float("nan"), 0.])]
    if failure_kind == "inference":
        # An input-dependent Gather raises inside real ONNXRuntime, either on
        # the first call or after one valid action has advanced native physics.
        tensors = [helper.make_tensor("index", TensorProto.INT64, [1], [10]),
                   helper.make_tensor("threshold", TensorProto.FLOAT, [1], [0. if after_one_tick else -1.]),
                   helper.make_tensor("index_shape", TensorProto.INT64, [1], [1]),
                   helper.make_tensor("good", TensorProto.FLOAT, [1, 2], [.5, .5])]
        nodes = [helper.make_node("Gather", ["obs", "index"], ["previous"], axis=1),
                 helper.make_node("Greater", ["previous", "threshold"], ["later"]),
                 helper.make_node("Cast", ["later"], ["integer"], to=TensorProto.INT64),
                 helper.make_node("Reshape", ["integer", "index_shape"], ["row"]),
                 helper.make_node("Gather", ["good", "row"], ["actions"], axis=0)]
    elif after_one_tick:
        tensors += [helper.make_tensor("index", TensorProto.INT64, [1], [10]),
                    helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.]),
                    helper.make_tensor("good", TensorProto.FLOAT, [1, 2], [.5, .5])]
        nodes = [helper.make_node("Gather", ["obs", "index"], ["previous"], axis=1),
                 helper.make_node("Greater", ["previous", "zero"], ["later"]),
                 helper.make_node("Where", ["later", "bad", "good"], ["actions"])]
    else:
        nodes = [helper.make_node("Identity", ["bad"], ["actions"])]
    graph = helper.make_graph(nodes, "action-failure-fixture",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 15])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 2])], tensors)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)],
                                ir_version=10), bundle / "policy.onnx")
    seal(bundle)
    if directory != "policy":
        bundle = bundle.rename(tmp_path / directory)
    monkeypatch.setattr(sys, "argv", ["evaluate", str(bundle), "--out", "result", "--seconds", ".1"])
    if failure_kind == "inference":
        with pytest.raises(SystemExit) as result:
            evaluate.main()
        assert result.value.code == 2
    else:
        evaluate.main()
    report = json.loads((tmp_path / "result/report.json").read_text())
    rows = json.loads((tmp_path / "result/trajectory.json").read_text())
    assert len(rows) == int(after_one_tick)
    assert report["sim_seconds"] == pytest.approx(.02 if after_one_tick else 0.)
    assert report["failure"]["stage"] == "policy_" + failure_kind and not report["qualified"]
    assert report["failure"]["time_s"] == report["sim_seconds"]
    if failure_kind == "inference":
        assert "Gather" in report["failure"]["reason"]
        assert report["failure"]["exception_type"]
    else:
        assert "finite" in report["failure"]["reason"]
    assert (report["max_heading_error_deg"] is None) == (not after_one_tick)
    assert len(report["policy_sha256"]) == 64
    assert json.loads(capsys.readouterr().out)["failure"] == report["failure"]
    assert all(np.isfinite(row["action"]).all() for row in rows)


@pytest.mark.parametrize("directory", ["policy", "鲸鱼 策略"])
@pytest.mark.parametrize("kind,after_one_tick", [
    ("empty_batch", False), ("empty_batch", True), ("scalar", False),
    ("multi_batch", False), ("extra_output", False),
])
def test_native_evaluation_retains_malformed_output(tmp_path, monkeypatch, capsys, directory, kind, after_one_tick):
    # Actual ONNX output tensors and native physics, with diagnostic graphs only.
    monkeypatch.chdir(tmp_path)
    bundle = native_bundle(tmp_path)
    outputs = [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [None, 2])]
    if kind == "empty_batch":
        # Previous action is zero initially, then .5 after a successful tick.
        # Slice produces either [1, 2] or [0, 2] without raising in ONNXRuntime.
        tensors = [helper.make_tensor("good", TensorProto.FLOAT, [1, 2], [.5, .5]),
                   helper.make_tensor("index", TensorProto.INT64, [1], [10]),
                   helper.make_tensor("threshold", TensorProto.FLOAT, [1], [0. if after_one_tick else -1.]),
                   helper.make_tensor("shape", TensorProto.INT64, [1], [1]),
                   helper.make_tensor("one", TensorProto.INT64, [1], [1]),
                   helper.make_tensor("zero", TensorProto.INT64, [1], [0])]
        nodes = [helper.make_node("Gather", ["obs", "index"], ["previous"], axis=1),
                 helper.make_node("Greater", ["previous", "threshold"], ["later"]),
                 helper.make_node("Cast", ["later"], ["integer"], to=TensorProto.INT64),
                 helper.make_node("Reshape", ["integer", "shape"], ["flag"]),
                 helper.make_node("Sub", ["one", "flag"], ["end"]),
                 helper.make_node("Slice", ["good", "zero", "end", "zero"], ["actions"])]
    else:
        shape = [] if kind == "scalar" else ([2, 2] if kind == "multi_batch" else [1, 2])
        tensors = [helper.make_tensor("constant", TensorProto.FLOAT, shape,
                                     [.5] * (int(np.prod(shape)) if shape else 1))]
        nodes = [helper.make_node("Identity", ["constant"], ["actions"])]
        outputs = [helper.make_tensor_value_info("actions", TensorProto.FLOAT, shape)]
        if kind == "extra_output":
            nodes.append(helper.make_node("Identity", ["constant"], ["extra"]))
            outputs.append(helper.make_tensor_value_info("extra", TensorProto.FLOAT, shape))
    graph = helper.make_graph(nodes, "output-contract-fixture",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 15])], outputs, tensors)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(model)
    onnx.save(model, bundle / "policy.onnx")
    seal(bundle)
    if directory != "policy":
        bundle = bundle.rename(tmp_path / directory)
    monkeypatch.setattr(sys, "argv", ["evaluate", str(bundle), "--out", "result", "--seconds", ".1"])
    with pytest.raises(SystemExit) as result:
        evaluate.main()
    assert result.value.code == 2
    report = json.loads((tmp_path / "result/report.json").read_text())
    rows = json.loads((tmp_path / "result/trajectory.json").read_text())
    assert len(rows) == int(after_one_tick)
    assert report["sim_seconds"] == pytest.approx(.02 if after_one_tick else 0.)
    assert report["failure"]["stage"] == "policy_output" and not report["qualified"]
    assert report["failure"]["time_s"] == report["sim_seconds"]
    assert "(1, 2)" in report["failure"]["reason"]
    expected = {"empty_batch": [[0, 2]], "scalar": [[]], "multi_batch": [[2, 2]],
                "extra_output": [[1, 2], [1, 2]]}
    assert report["failure"]["output_shapes"] == expected[kind]
    assert (report["max_heading_error_deg"] is None) == (not after_one_tick)
    assert len(report["policy_sha256"]) == 64
    assert json.loads(capsys.readouterr().out)["failure"] == report["failure"]
    if rows:
        assert rows[0]["action"] == [.5, .5]
