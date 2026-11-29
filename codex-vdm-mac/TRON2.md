# 从 Mac 启动 TRON2 评测

本仓库的 `codex-vdm-mac/` 包含启动器、看板、VDM 桥接器和评测配置。修改代码时在这里维护，运行结果存放在 `outputs/`。

在 Mac 终端使用 Python 3.12 或更新版本。默认用 SSH 别名 `4090w` 连接 Linux 仿真主机，`A800` 连接推理主机。可用 `--sim-host` 和 `--a800-host` 指定其他 SSH 别名。M3 用 `--vdm-backend qwen` 让 A800 的 Qwen3.8-27B 做视觉差分。默认 `--vdm-backend codex` 使用已登录 ChatGPT 的 Mac Codex CLI，可通过 `CODEX_BIN` 指定可执行文件。

在仿真主机的同一工作目录下准备 `tron2-sim/`、`tron2_manipulation_controller/` 和 `tron2-route2-runtime/`。`tron2-sim/` 是本仓库的检出目录，包含有 TRON2 依赖的 `.venv`。`tron2-route2-runtime/` 存放 `sdk/` 和 `opt/`。资产及运行环境见 [TRON2 开发文档](../docs/tron2.md)。在新批次使用 `--sim-base` 或 `CAPX_TRON2_SIM_BASE` 指定该远端工作目录的绝对路径。

从本仓库根目录运行。若已有 Qwen3.8-27B 服务，用 `--a800-port` 指定它在推理主机上的回环端口。

```bash
python3 codex-vdm-mac/run_tron2_mac.py --run-id tron2_m2_01 \
  --sim-base /path/to/simulation/workspace --a800-port 18089 \
  --conditions M2 --seeds 3 --max-code-blocks 8
```

`M2` 是 `v2:M2` 的简写。默认自动选一张空闲的 4090w GPU，按顺序跑给定的 seeds。`--workers 2 --seeds 1 2 3 4` 会最多同时跑两个 seed，所有试次共用同一个 A800 Qwen 服务。显式使用 `--workers` 时，暂时拿不到卡的试次会等待空闲卡。需要手动指定卡时可用 `--sim-gpu` 或 `--sim-gpus`。

默认任务是 `cube-lift`。选择 `--task cube-stack` 用 TRON2 左臂将红方块叠到绿方块上并松爪。对比 M2 和 M3 时可用相同的 prompt 版本和 seed。

```bash
python3 codex-vdm-mac/run_tron2_mac.py --run-id tron2_stack_m2_m3_01 \
  --sim-base /path/to/simulation/workspace --a800-base /path/to/inference/workspace \
  --task cube-stack --conditions M2 M3 --seeds 3 --max-code-blocks 8 \
  --vdm-backend qwen --workers 2
```

看板地址为 [http://127.0.0.1:8120/](http://127.0.0.1:8120/)。选择批次里的 episode 即可查看请求、回复、当前相机画面和动作反馈。每张请求卡片直接列出本次发给模型的相机缩略图和关键文字，展开后可看完整消息。结束后同一页面提供合并录像。运行期间 Mac 保持唤醒和 SSH 连通。

`Ctrl+C` 停止当前运行的试次。使用原 run ID 继续。

```bash
python3 codex-vdm-mac/run_tron2_mac.py --resume tron2_m2_01 --a800-port 18089
```

续跑沿用 manifest 中的任务、档位、种子、代码预算、差分后端、仿真路径和 GPU 调度。可传入 `--workers` 调整自动并行数，或用 `--sim-gpu auto` 改为串行。结果和录像齐全的 episode 会跳过。未完成的 episode 从重置开始新 attempt，旧 attempt 的产物保存在同一目录。批次记录、汇总和录像位于仓库的 `outputs/tron2_dashboard_runs/<run-id>/`。

评测直接运行 4090w 上常驻的 `tron2-sim`。启动前同步 Mac 与 4090w 的 Git 版本。每个新 attempt 的 `source_provenance.json` 记录仿真检出目录、Git HEAD 和工作区变更清单。

抓取和堆叠评测共用 `capx/integrations/tron2/tron2_camera_rig.json`。配置包含胸部、头部和双腕的挂载部件、位姿、仿真视场和图像类型。`observe_object()` 用胸部 RGB-D 定位，`observe_wrist_object()` 从左腕 RGB 返回像素检测。M2 直接查看胸部和左腕图像，M3 的 VDM 比较两路前后画面。两路截图在决策阶段采集，录像和看板预览保留场外视角。

配置中的位姿和视场是仿真初值。拿到实际内外参和设备能力后，再用于真机对齐。腕部可选的 `housing_box` 以挂载连杆为坐标系，记录中心 `center_m`、安装朝向 `rpy_rad` 和半边长 `halfsize_m`。默认留空，等实测支架后填入。在直接运行 `tron2_runner/run_python` 时可用 `CAPX_TRON2_CAMERA_RIG` 指向自定义配置。

省略 `--a800-port` 时，启动器选一张空闲的 A800 并启动带视觉的 Qwen3.8-27B Graph + MTP 服务。M2 和使用 Qwen 差分的 M3 会在开跑前用 4 张原分辨率图片做预检，启动器自建的服务会启用对应上限。复用端口也需要通过预检。可用 `--a800-base` 或 `CAPX_A800_BASE` 指定推理主机上的绝对路径。续跑会默认采用 manifest 中保存的值，未设置时使用远端 home。该路径下需要 `pear_official_runtime/` 和 `models/Qwen3.8-27B/`。可用 `--sim-gpu` 和 `--a800-gpu` 指定卡，或用 `--dashboard-port` 指定看板端口。复用的服务由原启动者管理。

## 旧 CubeStack M3 记录

看板会识别仓库上一级 `outputs/m3_dashboard_runs/` 中的旧记录。用 `CAPX_LEGACY_OUTPUTS` 可指定另一个包含 `m3_dashboard_runs/` 的输出根目录。

旧 CubeStack M3 入口沿用同一个看板和桥接器。

```bash
CAPX_REMOTE_REPO=/absolute/remote/cap-x bash codex-vdm-mac/run_m3_via_mac.sh 1
```
