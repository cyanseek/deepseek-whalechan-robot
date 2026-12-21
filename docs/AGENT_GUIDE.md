# Use DeepSeek Whale-chan Robot from a coding agent

Read [project-info.json](../project-info.json) for the machine-readable capability and command index. It covers the VD24 character, source interaction extensions, separate CPU policy tools, display component and standalone game. These are local entry points, not a plugin or MCP server.

## Choose an entry point / 选择入口

Root-level asset, runtime and command fields in the index describe the VD24
character. Read the matching `source_extensions` entry for independent tools;
`training.cpu_tools` lists its CPU installation and commands. Run from the
repository root and use the environment named in that tool's documentation.

索引根级的资产、运行环境和命令字段对应VD24角色。独立工具使用各自的
`source_extensions` 配置；`training.cpu_tools` 给出CPU安装命令及入口，
无需先安装角色模型。下面的角色安装步骤只适用于原生角色演示。

| Goal / 目标 | Entry / 入口 | Input and setup / 输入与环境 |
| --- | --- | --- |
| Character demonstration / 角色演示 | Root `commands` | Matching AR2 assets and the viewer environment / 配套资产与查看器环境 |
| One policy rollout / 单场策略评估 | `whalechan-evaluate` | Exported policy bundle, separate CPU environment / 完整导出策略包、独立CPU环境 |
| Three walking/stopping cases / 三场行走停止评估 | `whalechan-evaluate-suite` | Same bundle, fresh output directory / 同一策略包、新输出目录 |
| Joint and observation mapping / 关节与观测映射 | `whalechan-inspect-policy` | Same bundle; no rollout / 同一策略包，不运行策略仿真 |
| Training sample audit / 训练样本审计 | `whalechan-audit-data` | Run directory with retained samples / 含留存样本的训练目录 |
| Recorded motion diagnostics / 已有轨迹诊断 | `whalechan-analyze-trajectory` | Native `trajectory.json`; optional `--html` / 原生轨迹，可选HTML图表 |
| Eye display integration / 双眼显示接入 | `source_extensions.display_panels` | NumPy, Pillow, two driver objects; memory example available / 支持内存屏示例 |
| Play without Python / 无需Python的小游戏 | `source_extensions.screen_game` | Standalone HTML in a browser / 浏览器打开单文件 |

The five CPU commands install with `python -m pip install ./training` in a
separate Python 3.12+ environment on Windows or Linux. They need no GPU, provider
key or character assets. Policy evaluation still needs a complete compatible
bundle; weights are not included. Training and export use the `train` extra.
See [CPU setup and examples](../training/README.md#cpu-evaluation-and-inspection).

这五个CPU命令在Windows或Linux的独立Python 3.12+环境中安装`./training`即可，
无需GPU、API密钥或角色资产。策略评估仍需完整且匹配的导出包，仓库不附带权重；
训练与导出需安装`train`附加依赖。详见[CPU安装及示例](../training/README.md#cpu-evaluation-and-inspection)。

For the asset-free screen game, open [Star Catcher](https://cyanseek.github.io/deepseek-whalechan-robot/play/) or the standalone `docs/play/index.html`. See [build and test instructions](play/README.md). It runs authored game logic and Canvas graphics, without a model provider, robot connection or learned policy.

For dual RGB565 eye displays, see [partial refresh and the memory-screen examples](DISPLAY_PANELS.md). The asset-free Python component supports rectangular frames, quarter-turn panel adapters, optional sparse regions, exact or bounded-error updates and full repaint after interrupted transfers. It is a separate display interface, tested with virtual SPI; it does not connect the character or a learned policy to hardware.

## Inputs and setup

- Run commands from the project root.
- Use the virtual environment described in [README.en.md](../README.en.md#quick-start).
- Install the matching AR2 runtime ZIP with `tools/install_character_assets.py` as described in [ASSETS.md](ASSETS.md). The installer populates `assets/local/BlueFatFish_Visual_Delivery`; no manual model editing is required.
- Each native invocation needs a fresh `--out` directory. The runner rejects an existing output directory.
- No API key, network call, language model or microphone is needed for these scenarios.

## Readiness

```powershell
./.venv-sim/Scripts/python.exe tools/character_preflight.py --delivery assets/local/BlueFatFish_Visual_Delivery
```

The stdout is JSON. Exit `0` with `status: ready_for_native_check` means dependency metadata and asset hashes passed. Exit `2` means `action_required`; inspect `errors` and `missing_files`. A valid preflight is not a dynamics/rendering test or a license grant.

## Minimal native check

```powershell
./.venv-sim/Scripts/python.exe tools/run_bluefatfish_v2.py --profile VD24 --delivery assets/local/BlueFatFish_Visual_Delivery --scenario stand --seconds 2 --out runs/agent-stand-01
```

This invokes real MuJoCo and the target-camera renderer without opening a viewer. It still needs a working OpenGL environment.

## Record the demonstration

```powershell
./.venv-sim/Scripts/python.exe tools/run_bluefatfish_v2.py --profile VD24 --delivery assets/local/BlueFatFish_Visual_Delivery --scenario coordinated --seconds 39 --video --fps 60 --presentation --realtime --out runs/agent-demo-01
```

`--realtime` paces the run; it does not guarantee real-time throughput on every computer. Video uses simulated time at 1× playback. `--presentation` changes the director camera/overlay, not the robot observations or physics.

For the interactive viewer, use `Start-BlueFatFish.ps1 -Delivery ...`. For focused checks, choose `walk`, `turn`, `tail`, `jump`, `expressions`, `approach` or `coord-cancel`. The raw runner defaults to the older `VD2` profile, so **always specify `--profile VD24`** when reproducing the current README.

## Outputs

| Output | Read it for |
| --- | --- |
| `run.json` | Run/profile/scenario, failure, final status, simulated and wall time, source fingerprints. |
| `samples.json` | Task and motion samples, support/contact and motion-mode observations. |
| `trajectory.npz` | Recorded physical and expression state for analysis or labelled replay. |
| `simulation.mp4` | Native recording, present when `--video` is used. |
| `binding.json` | Model binding and simulation assumptions. |
| `scene.xml`, `model-assets.zip` | Frozen scene/assets; include separately licensed character data. |
| `source-snapshot.zip` | Code/parameter snapshot associated with the run. |

Inspect both the process exit code and the final task outcome. For target approach, successful arrival is required; an arbitrary final pose is insufficient. Preserve failed outputs when reporting a problem.

## What to report

Return the exact command, profile, scenario, exit code, `failure`, final status/phase, simulated/wall time and recording path. Describe the controller as explicit IK/PD with ideal simulated proprioception. Distinguish a newly integrated run from a trajectory replay. Large jumps, running, noisy-sensor robustness, voice input and physical hardware are future work.

## Source interaction and behavior entry points

Install `requirements-contact.txt` for the optional contact controller. [Text interaction](INTERACTION.md) supports explicit offline commands or a configured DeepSeek API. [Feedback gestures](FEEDBACK_GESTURES.md) and [behavior sequences](BEHAVIORS.md) add head motion, supported pause/resume and completion feedback on the matched VD24 body.

```powershell
./.venv-sim/Scripts/python.exe tools/run_behavior_demo.py --out runs/agent-behavior-01 --video
```

This command runs an offline external text client and native physics for 46 simulated seconds. Read `client.json` and `native/run.json`, inspect `native/simulation.mp4`, and compare planner steps with independent `metrics.confirmed_steps_by_foot` and `metrics.alternating_transitions`. The local endpoint is selected by the runner and recorded in `native/endpoint.json`. No API configuration is read by this offline entry.

To compare starting sides, repeat with `--first-foot left` and a new output directory. The demo and `tools/run_dialogue.py` on VD28/VD29 default to `right`. Read `first_foot` for the setting and `metrics.footstep_events` for observed landings.

对比起步侧时，用 `--first-foot left` 和新目录重跑。演示及 VD28、VD29 的 `tools/run_dialogue.py` 默认右脚先迈。用 `first_foot` 核对配置，用 `metrics.footstep_events` 核对实测落步。

For [measured landings](BEHAVIORS.md#measured-footfalls--独立落步计数), check `landing_s - first_load_s` and `transient_load_count` for brief loads before the confirmed landing. Then compare `loaded_through_s - landing_s` for sustained load. A null `first_unloaded_s` means no loss of load was observed before sampling ended or broke.

核对每一步的[实测落地](BEHAVIORS.md#measured-footfalls--独立落步计数)时，先用 `landing_s - first_load_s` 和 `transient_load_count` 检查落步确认前的短暂承重，再用 `loaded_through_s - landing_s` 比较连续承重时长。`first_unloaded_s` 为空表示在采样结束或中断前没有观察到卸载。

Motion learning, voice input and hardware milestones are described in [ROADMAP.md](ROADMAP.md).

## Experimental policy training

[training/README.md](../training/README.md) provides a separate Linux/WSL Python 3.12
environment for mjlab/RSL-RL training on the VD32 dynamics candidate, installed
with `./training[train,test]`. For CPU evaluation, interface inspection and data
audits, install `./training` in a separate Python 3.12+ environment on Windows or
Linux; Torch, CUDA and mjlab are not required. Supply a compatible exported
bundle; trained weights are not included. See the [CPU setup](../training/README.md#cpu-evaluation-and-inspection).
`whalechan-train` and `whalechan-export` need the training environment; both
environments support `whalechan-audit-data` and `whalechan-evaluate`.
For an existing native `trajectory.json`, use `whalechan-analyze-trajectory`
to recompute speed, stop-drift, sole-support and per-period posture diagnostics without loading
weights or running physics. Match `--start-immediately` to the original run and
choose a fresh JSON output path. This is offline analysis, not a new rollout or
motion qualification; see [the commands and input fields](../training/README.md#analyze-an-existing-trajectory-without-rerunning-the-policy).
Add `--html runs/analysis.html` for standalone speed, tilt, heading and left/right
sole-force charts, stop displacement in centimetres and per-period statistics.
Each stop uses its own recorded root XY boundary; missing boundaries remain unknown.
Sampled loading is not confirmed stepping or balance. The page opens offline
without JavaScript or extra packages.
The 78-input/23-action policy runs at
50 Hz with a 1 kHz estimated motor model. Keep these artifacts separate from the
VD24 visual runtime. Inspect `qualified`, per-foot slip, stops and heading in the
native evaluation report; training reward and successful export are separate
from walking quality. Data is generated online by the policy, with bounded
samples retained for provenance.

For code changes, follow [CONTRIBUTING.md](../CONTRIBUTING.md). Preserve prior runs and snapshots. Never obtain motion by teleporting the base, removing relevant contacts or relabelling a replay as a new simulation. User authorization and third-party asset terms still govern any external upload or publication.
