# Feedback-driven behaviors / 动作组合

Available from the current source checkout; the packaged Release keeps the VD24 demo. Uses the VD29 contact controller on the VD24 physical body.

```powershell
./Start-WhaleChan-Behaviors.ps1 -Backend commands -Record
```

Run a complete 46-second walk → pause → resume → wave/tail/nod sequence with an automated external text client:

```powershell
./.venv-sim/Scripts/python.exe tools/run_behavior_demo.py --out runs/behavior-demo-01 --video
```

The offline demo needs the character assets and `requirements-contact.txt`. It records the native video and physical measurements in `native/`, and the inputs/outcome in `client.json`. A fresh output directory is required. Simulation time and elapsed wall time are recorded separately. The interactive panel accepts your own text inputs instead of this prescribed test schedule.

### Green light

Watch two interruptions during swing. The first is a change in the scene. The second is a text command. The robot can resume by sight after the first one. Only a new user instruction can end the second pause.

先用下面的命令跑一段 30 秒的离线示例。第一次摆脚时熄灯，机器人收步，重新看见绿灯后走近红标记。第二次摆脚时收到“停一下”，即使绿灯重新亮起也要等“继续”。到达并站稳后，测试客户端再请她挥手和点头。

```powershell
./.venv-sim/Scripts/python.exe tools/run_behavior_demo.py --green-light --video --out runs/light-right-01
./.venv-sim/Scripts/python.exe tools/run_behavior_demo.py --green-light --first-foot left --video --out runs/light-left-01
```

To try it yourself, launch the local panel. Select **过来** (`come`), then **亮绿灯** (light on). **熄灯** darkens the marker. Try **停一下** (`stop`), toggle the lamp, then **继续** (`resume`). **取消任务** (`cancel`) clears the walk. The ordinary behavior launcher keeps its existing controls when the switch is absent.

自己操作时，点击“过来”再点“亮绿灯”。试试在迈步时点“熄灯”，或先点“停一下”再反复开关灯。“取消任务”会清除这次行走。以下开关只用于 VD29 离线指令模式。

```powershell
./Start-WhaleChan-Behaviors.ps1 -Backend commands -GreenLight -Record
```

**Try a camera dropout.** While she walks, select **冻结相机** (freeze camera). The scene keeps moving, but the camera inset holds its last image. Once that image is over 150 ms old, she finishes the current step and stops, even if the frozen image shows green. Turn the light off, select **恢复相机** (resume camera), then turn the light back on. She waits for three new clear frames and stable support. A delayed image from before an obstruction or a second reading of the same exposure cannot count toward those three frames. If you also pressed **停一下**, select **继续** to start a new check.

**试试相机断流。** 走动时点“冻结相机”。场景继续运行，相机小窗会停在最后一帧。即使画面里亮着绿灯，图像超过 150 毫秒后她也会收步。先熄灯，再点“恢复相机”，最后重新亮灯。她要站稳并连续看清三张新画面才会再走。遮挡前拍到的迟到画面和同一帧的重复读数都不计入这三张。如果还点过“停一下”，需要点“继续”重新检查。

**Watch the countdown.** The timer at the top right runs for 60 simulated seconds, including time spent waiting for the lamp or camera. During an automatic wait, **继续** keeps the timer and frame count. A manual **停一下** hides the timer until **继续** starts a fresh 60 seconds. If `green_light_ended` records `timed_out`, neither a clear view nor **继续** restarts the walk. Wait for `stopped` and select **过来** for a new check.

**看右上角的倒计时。** 走近任务共 60 秒仿真时间，等绿灯或相机恢复也计时。这时点“继续”，剩余时间和已采信的帧数都保留。手动点“停一下”会隐藏倒计时，再点“继续”才重新计时 60 秒。若 `green_light_ended` 的原因为 `timed_out`，恢复画面、亮灯或点“继续”都不会重启旧任务。等状态变成 `stopped`，再点“过来”重新检查。

**What the camera decides.** The controller requires the red destination and a green marker to its right in three distinct exposures after a request. It checks the image at 10 Hz. Repeated control ticks do not count as new frames. A missing marker, stale image (over 150 ms) or camera gap triggers a supported stop. Support and low speed must hold together for at least 150 ms. The current step may still land. After a manual pause, `resume` requires three new frames. A new gesture replaces the walk.

**Loopback API.** With `tools/run_dialogue.py --profile VD29 --backend commands --behaviors --green-light`, use a fresh `--out` path. POST JSON `{"on":true}` or `{"on":false}` to `/signal` to change the simulated marker. This endpoint changes only its color. Use `/command` with `{"text":"come"}` to request a walk. The green marker cannot be selected as a destination in this mode. The `/sequence` endpoint accepts gestures only. For the straight corridor use `--target-x .55 --target-y .02` as in the demo.

In green-light mode only, POST `{"on":false}` or `{"on":true}` to `/camera` to freeze or resume capture. Check `camera.captured_at`, `camera.age_sim_s` and `camera.stale` in `/state` or `samples.json`. The last detections remain visible while frozen. A `camera_stream` event records the switch. A `green_light_hold` with reason `stale_frame` records the controller's response during a walk.

仅在绿灯模式下，向 `/camera` 发送 POST 请求，正文为 `{"on":false}` 时冻结，`{"on":true}` 时恢复。`/state` 和 `samples.json` 中的 `camera.captured_at`、`camera.age_sim_s`、`camera.stale` 分别表示拍摄时刻、距拍摄的仿真秒数和是否过期。冻结期间保留上次检测结果。`camera_stream` 记录开关操作，行走中因画面过期收步会记录 `green_light_hold`，原因为 `stale_frame`。

**Freeze the camera just before arrival.** The red marker must stay close across camera exposures spanning at least 300 ms. Holding the last image cannot finish this check. If it goes stale, she stops and waits for three fresh views before checking proximity again. In `native/run.json`, subtract `near_since` from `captured_at` on `target_reached` to get the observed interval in seconds. The separate `arrived` event follows a confirmed stop.

**快到目标时冻结相机。** 连续拍到红标记在近处，首尾两张的拍摄时间要相隔至少 300 毫秒。反复读取最后一张图无法补足这段时间。画面过期后，她会收步，等三张新图通过检查，再重新判断距离。在 `native/run.json` 的 `target_reached` 事件里，用 `captured_at` 减去 `near_since` 就能算出观察时长（秒）。确认停稳后才会记录 `arrived`。

**How to verify.** Compare `scene_signal`, `green_light_hold`, `supported_stop`, `green_light_go` and `arrived` in `native/run.json`. Check `metrics.footstep_events` for measured landings, `native/samples.json` for the detected colors and `behavior.green_light` for accepted frames. The automated client waits for a foot to clear the floor by at least 2 mm before each interruption. It checks that one measured step was in progress and no new step began before permission returned. It also checks for settled stops, arrival, measured steps on both feet and a completed greeting. The simulation uses scripted offline text without speech or a model call.

信号灯只会改变场景的颜色。连续三张新画面中都要出现红标记和右侧绿灯，控制器才允许出发。图像间隔超过 150 毫秒、图像过旧或任一标记消失都会触发收步。要确认双脚支撑和低速持续至少 150 毫秒，停稳时间还包括当前一步的落地。颜色判断针对本场景，其他同色物体也可能造成误判。这是仿真交互功能，不能用作实机安全急停。

Color thresholds are specific to this simulated scene. Similar-colored objects can mislead the detector. This is a demonstration of interaction in simulation, with no hardware safety guarantee.

### Compare the first step / 切换起步脚

The demo starts with the right foot by default. Repeat it with the left foot to check whether a stumble follows the same foot or the same step number. Compare the first confirmed landings in both runs.

默认右脚先迈。用左脚起步再跑一次，对照两次实测落步顺序，检查晃动是否跟着某只脚或某一步出现。

```powershell
./.venv-sim/Scripts/python.exe tools/run_behavior_demo.py --first-foot left --out runs/behavior-left-01 --video
foreach ($dir in 'runs/behavior-demo-01', 'runs/behavior-left-01') {
    $run = Get-Content -Raw -Encoding utf8 "$dir/native/run.json" | ConvertFrom-Json
    $run.first_foot
    $run.metrics.footstep_events | Select-Object -First 4 side, first_load_s, landing_s,
        transient_load_count, pre_load_speed_xy_m_s, peak_clearance_m, advance_m,
        @{Name='loaded_ms'; Expression={
            if ($null -ne $_.loaded_through_s) {
                [math]::Round(1000 * ($_.loaded_through_s - $_.landing_s))
            }
        }},
        first_unloaded_s
}
```

For the interactive panel, add `-FirstFoot left` to the launch command. The setting selects the first swing only. Stopping during weight transfer preserves the pending foot. Once that foot lands, walking resumes with the opposite foot. `first_foot` records the setting. Check `metrics.footstep_events` for measured steps and the input times in `client.json` when comparing pauses.

交互面板启动命令也支持 `-FirstFoot left`。起步脚只在启动时设置。移重期间叫停，恢复后仍由原定的脚迈步。该脚完成落地后，下一步换脚。`first_foot` 记录配置，实际落步看 `metrics.footstep_events`。对比暂停表现时，还要核对 `client.json` 中的指令时刻。

## Interactive commands / 交互指令

The VD29 panel adds **打个招呼** (wave → tail → nod), **看看左右**, **继续**, and **取消任务**. “停一下” requests supported stopping and retains remaining intentions. “继续” reacquires an approach target or restarts the interrupted gesture from its beginning after settling. “取消任务” discards future actions. A new motion or chat instruction replaces both active and paused intentions.

Earlier profiles hide the two routines that require head motion. Typing either name reports `unsupported_profile_routine` and keeps the active or paused task intact.

VD29 支持“打个招呼”和“看看左右”。较早的版本会隐藏这两个需要头部动作的按钮。手动输入同名指令时会提示版本要求，正在执行或已暂停的任务都会保留。

The recording and the `last_input` field returned by `GET /state` show the latest text or requested sequence. The existing `input` field retains the controller task label. The footer reports confirmed left and right landings alongside the controller count.

录像的“最近输入”和 `GET /state` 返回的 `last_input` 字段显示最近收到的文字或组合动作列表。`input` 仍保留控制器的任务标签。底栏同时显示左右脚实测落步和控制器计数。

With the DeepSeek backend, a request interpreted as `stop` also retains the interrupted intentions for “继续”. They become resumable after that interpretation is accepted; a different accepted action replaces them. Cancelled or superseded model replies cannot restore an old routine. This preserves task intent while physical stopping still follows measured support.

使用 DeepSeek 时，被解析为 `stop` 的自然语言（例如“稍等，先别动了”）同样保留未完成任务，解析结果生效后可用“继续”恢复。解析成其他动作则替换旧任务；已取消或过期的回复不能恢复旧任务。是否已经停稳仍以身体反馈为准。

While an interpretation is pending, an explicit “停一下” stops directly and preserves the interrupted task for “继续”. Repeated requests invalidate older model replies but keep the same stop timer and task. A replacement, cancellation or new conversation discards the task.

模型还在理解时，点击“停一下”会直接收步，并保留被打断的任务供“继续”恢复。连续暂停会让旧回复失效，同时保留任务和停稳计时。后续确认的新指令、“取消任务”或“新对话”会清除任务。

The panel distinguishes a saved task from a confirmed stop. Confirmation requires 150 ms of continuous double support, low base speeds and a settled head where available. For direct retries, `stop_requested.repeated` is true and `supported_stop.latency_sim_s` starts at the first request. Once confirmed, a loss of support or head alignment immediately reopens the check. Speed alone must stay out of bounds for 50 ms to revoke confirmation. A new stop input always checks the current measurements.

面板区分“任务已保留”和“已经停稳”。双脚支撑、机身速度和可用的头部回正反馈需连续达标 150 毫秒。重复暂停会标记 `stop_requested.repeated`，`supported_stop.latency_sim_s` 从首次请求起算。确认后若失去支撑或头部偏离，会立即重新检查。仅速度越界时，持续 50 毫秒才撤销确认。收到新的停止指令时会立即复查当前测量值。

If the straight-walking controller declines an approach because the detected target is too far to the side, `behavior.status` becomes `failed` immediately. The remaining actions and deadline are cleared. The body still reports `stopping` until support is confirmed. Send a new request once the target is in front again.

直行控制器因目标偏侧而拒绝走近时，`behavior.status` 立即变为 `failed`，剩余动作和超时期限一并清除。“继续”无法重启这次任务。身体仍显示 `stopping`，确认停稳后才变为 `stopped`。目标回到正前方后可重新下令。

After a declined approach or timeout, the stop message retains the reason. The next language request can use `runtime_context.previous_stop_reason` to explain the outcome.

偏侧目标被拒绝或动作超时后，停稳提示会保留原因。下一次对话请求可从 `runtime_context.previous_stop_reason` 读取原因。

组合动作按实际完成反馈推进，不按固定播放时长切换。每项动作有仿真时间上限：接近60秒、手势20秒；超时收步并清空任务，不自动重试。停止不是硬件急停或断电。接近仍使用机器人RGB相机中的颜色标记，不是声音定位。最大6项，支持情况由当前身体控制器决定。

The opt-in runner accepts `POST /sequence` with `{"actions":["wave","tail","nod"]}` in addition to `/command`. Invalid or unsupported actions are rejected before changing the current plan. `/state` includes `behavior.remaining`, `paused_actions`, `can_resume` and the current deadline. Events and source snapshots remain in each fresh run directory. No raw joints or executable commands are accepted.

`-Backend deepseek` retains the existing asynchronous API route for individual instructions and the private config file. Named routines and pause/resume/cancel use explicit local semantics; they are not presented as LLM-generated sequences. Multi-action language generation, microphone input and hardware execution are not implemented here.

## How far did the body move after a stop request? / 叫停后机身还会移动多远？

After the 46-second demo above, read `native/run.json`. Filter `supported_stop` events by `stop_motion` to exclude routine support checks before actions. A stop replaced before confirmation has no completed measurement. A cancellation or timeout routed through a stop can also produce one.

运行上方 46 秒演示后，在 `native/run.json` 中筛选带有 `stop_motion` 的 `supported_stop` 事件，即可排除动作开始前的例行站稳检查。确认前被新任务取代的停止请求没有完整测量。取消或超时触发收步时也可能产生记录。

```powershell
$run = Get-Content -Raw -Encoding utf8 runs/behavior-demo-01/native/run.json | ConvertFrom-Json
$run.events | Where-Object { $_.stop_motion } | Select-Object sim_s, latency_sim_s -ExpandProperty stop_motion
```

| Field | Meaning / 含义 |
| --- | --- |
| `request_sim_s`, `request_generation` | First stop intent, preserved across retries. For interpreted text, timing starts at acceptance. 首次停止意图的仿真时刻与编号，连按不重置。模型解析的指令从被接受时起算。 |
| `phase_at_request`, `feet_contact_at_request` | Controller phase and sole contact flags in left, right order. 收到请求时的动作阶段和左、右脚触地状态。 |
| `initial_speed_xy_m_s`, `final_speed_xy_m_s` | Horizontal base speed at request and confirmation. 请求时和确认时的机身水平速度，单位为米每秒。 |
| `stable_since_sim_s` | Start of the uninterrupted stability window ending at the event's `sim_s`. 连续满足停稳条件的起点，至事件的 `sim_s` 确认。 |
| `last_unmet_sim_s` | Last simulation time each stop check failed, from the first request through confirmation. 首次叫停至确认期间，各项停稳条件最后一次未满足的仿真时刻，单位为秒。 |
| `displacement_xy_m`, `peak_distance_xy_m` | Final world XY offset and largest horizontal distance from the start sampled at control ticks, in metres. 机身最终相对起点的世界坐标 XY 偏移，以及控制周期采样到的最大水平距离，单位为米。 |
| `request_forward_xy` | Horizontal unit vector along the base's forward axis at the first request, in world XY. 首次叫停时机身正前方在世界 XY 平面上的单位向量。 |
| `forward_displacement_m`, `lateral_displacement_m` | Signed offsets at confirmation, positive forward and left. 确认停稳时相对起点的纵向和横向位移，向前、向左为正，单位为米。 |
| `peak_forward_m`, `peak_backward_m`, `peak_abs_lateral_m` | Largest offsets from the start in each direction, all nonnegative. 从起点向前、向后和向任一侧的最大偏移，均为非负值，单位为米。 |

Use `peak_forward_m` to check how far the base went forward before settling, even if it moved back. The axes stay fixed through turns and repeated requests. Peaks can occur at different ticks. If the controller has no usable horizontal heading, the last three rows are omitted and world XY measurements remain available. Foot slip and hardware braking distance require separate measurements.

想知道叫停后机身最多还往前走了多远，看 `peak_forward_m`。即使随后退回，也会保留前移峰值。转身或连续叫停都沿用第一次叫停时的朝向。各方向的峰值可能出现在不同时刻。控制器无法提供有效水平朝向时，记录省略最后三行字段，仍保留世界 XY 测量。足滑和真机制动距离需另行测量。

### Which check held up confirmation? / 哪项条件最后达标？

Look for the latest timestamp in `stop_motion.last_unmet_sim_s`. Checks can overlap or tie. Only checks that failed at least once appear. An empty object means every applicable check passed at every sampled tick. Confirmation still requires 150 ms of continuous stability from `stable_since_sim_s`.

在 `stop_motion.last_unmet_sim_s` 中找最晚的时刻。多项条件可以同时未达标，也可能并列最晚。只记录出现过未达标的项。空对象表示每次采样时适用的条件都通过了。从 `stable_since_sim_s` 起仍须连续稳定 150 毫秒才确认。

| Check | Pass condition / 达标条件 |
| --- | --- |
| `phase_ready` | Controller phase is `ready`. 控制器已回到就绪阶段。 |
| `feet_contact` | Both soles touch the floor. 双脚均触地，不要求两脚承重相同。 |
| `feedback_settled` | Controller feedback has settled, when available. VD29 checks head return. 控制器提供反馈时才检查，VD29 检查头部回正与稳定。 |
| `linear_speed` | 3D base speed below 0.03 m/s, including vertical motion. 机身三维线速度模长小于 0.03 米/秒，包含竖直分量。 |
| `angular_speed` | 3D base angular speed below 0.15 rad/s. 机身三维角速度模长小于 0.15 弧度/秒。 |

When the controller exposes body axes and the angular speed check fails, `stop_motion.last_unmet_angular_velocity_rad_s` records the signed components at `last_unmet_sim_s.angular_speed`. The axes are forward (`roll`), left (`pitch`) and up (`yaw`) at that instant. The limit applies to the vector magnitude, so several smaller components can exceed it together.

控制器提供机身坐标系且角速度检查未通过时，`stop_motion.last_unmet_angular_velocity_rad_s` 记录 `last_unmet_sim_s.angular_speed` 时刻的有符号角速度，单位为弧度/秒。三个分量分别绕当时的机身前轴（`roll`）、左轴（`pitch`）和上轴（`yaw`）。即使各分量都小于限值，合成后的模长仍可能超限。

## Learned-policy boundary / 学习策略边界

`opendafeiyu.policy_bundle` and `tools/check_policy_bundle.py` bind a TorchScript policy to body/home SHA256, MuJoCo version, actuator joint order, observation schema, frequency and action scaling. Wrong bindings and nonfinite observations/actions are rejected; no fallback controller is silently substituted. Torch is optional and imported only by `TorchPolicy`.

```bash
python tools/check_policy_bundle.py PATH_TO_BUNDLE --body PATH_TO_TRAINING_BODY --allow-experimental --infer
```

Experimental weights require explicit opt-in. Contract validation checks interface compatibility and one inference; locomotion requires a separate physical evaluation. The VD29 behavior launcher uses its matched contact controller and 0.972 kg VD24 body with MuJoCo3.3.7. Training bodies and checkpoints use their own bound models and environments.

## Measured footfalls / 独立落步计数

`run.json.metrics` includes left/right loaded-contact slip and `confirmed_steps_by_foot`, separate from the planner's `steps_completed`. A measured forward step requires at least 3 mm clearance, 5 mm sole travel, 30 ms flight and 30 ms loaded landing. Short contact chatter cannot confirm another step; sample gaps over 50 ms discard pending footfalls. `alternating_transitions` and timestamped `footstep_events` allow bilateral gait inspection. These measurements describe the run; a counter alone does not establish overall walking qualification.

**Did the foot touch down more than once?** For each confirmed step, `first_load_s` records the first loaded sample after takeoff. `landing_s` starts the uninterrupted load that confirmed the step. Subtract the two to measure the delay. `transient_load_count` counts earlier loaded intervals that ended before confirmation. Several consecutive loaded samples count as one interval.

**第一次承重就站住了吗？** 每个已确认的落步事件中，`first_load_s` 是抬脚后首次测到承重的时刻，`landing_s` 是通过确认的那段连续承重的起点。两者相减可得延迟。`transient_load_count` 统计此前未持续到确认就中断的承重段数。相邻的多个承重样本只算一段。

`pre_load_speed_xy_m_s` estimates horizontal speed from the last two unloaded positions of the sole geometry center before `first_load_s`, using their actual time interval. It is `null` with fewer than two samples. Check loaded contact-point slip separately.

`pre_load_speed_xy_m_s` 用首次承重前最后两个未承重样本的鞋底几何中心水平位移和实际时间间隔估算速度，单位为米每秒。样本少于两个时返回 `null`。承重后的接触点滑动需单独查看。

**How long did the foot stay loaded?** In each event, subtract `landing_s` from `loaded_through_s` for the span through the last consecutive loaded sample, including the confirmation period. The demo checks for at least one sole–floor contact with normal force above 0.1 N every 10 ms, even after a pause. `first_unloaded_s` marks the next sample without that load. It can reflect a planned lift or a brief dip in force. A later reload leaves both timestamps unchanged. If the recording ends or a sampling gap exceeds 50 ms before an unload is observed, this field stays `null`.

**落地后持续承重了多久？** 每次实测落步的 `loaded_through_s - landing_s` 是从落地到最后一个连续承重样本的时长，包含确认落步所需的 30 毫秒。演示每 10 毫秒检查一次，只要该脚有一个鞋底与地面的接触点法向力大于 0.1 牛，就记为承重。暂停后仍会测量。`first_unloaded_s` 记录首次不满足条件的采样时刻，可能是正常抬脚，也可能只是受力短暂减小。再次承重不会改写这两个时刻。如果在观察到卸载前采样结束或间隔超过 50 毫秒，该字段保持 `null`。
