# MaixCAM2 C++ 三圆环程序

这是独立的 C++ 程序，运行时不需要 Python。沿用当前 Python 程序的 1280×720 MJPG 输入、YOLO 模型、ROI 缩放、三圆几何阈值和显示配色。每个区域最多 5 次候选椭圆拟合，选中后最多追加 1 次原图局部拟合。YOLO 的数字类别不参与 1/2/3 编号。

三环均通过轮廓精修与几何验证时，2 号圆心仍按原来的三圆心连线投影计算。如果只精修出左右两环，而两环之间有独立的 YOLO 框且该框满足三环排列条件，就用该框中心作为暂定的 2 号坐标。画面标注 `2 YOLO`，逐帧 CSV 的 `center_source` 记为 `yolo`；完整三环记为 `trio`。没有可用的中间 YOLO 框时不产生新的 2 号圆心。

画面中心 `(640,360)` 是目标点。黄色连线连接目标点与识别点；两端分别画十字。完整三环时识别点为确认后的 2 号圆心；只有 1 个圆环时取该圆心，2 个时取中点，3 个圆环但几何未确认时取三圆心平均点。偏差 `dx/dy` 为识别点减目标点，右/下为正。即使画面另有 `2 YOLO` 暂定位置，双环偏差仍按两枚精修圆环的中点计算。逐帧 CSV 增加 `point_x/point_y/dx/dy`。

采集线程通过 V4L2 mmap 获取 MJPG，立刻归还 UVC 缓冲区，再用 OpenCV 解码为 BGR；主线程只领取最新完整帧。默认还有一个主处理线程，因此恰好是采集与识别两条工作线程。`--roi-workers 2` 可让 ROI 并行，但在双核设备上可能因过度竞争反而变慢，需按日志实测。

## 构建

在支持 MaixCDK 的 Linux/Docker 环境中将 `MAIXCDK_PATH` 指向 MaixCDK 源码，然后在本目录执行：

```sh
maixcdk build -p maixcam2
```

MaixCDK 首次构建会下载目标工具链和依赖。将生成的可执行程序及其 `dl_lib` 复制到设备，确保模型文件仍在 `/root/models/`。

如果在 Windows + WSL 上遇到 SDK 下载包哈希不符，可先运行一次构建以生成官方 `dl/pkgs_info.json`，然后在 Windows PowerShell 执行 `./tools/fetch_maixcdk_deps.ps1`。脚本只接收 SHA-256 与 MaixCDK 清单完全一致的文件，再重新构建。

如果链接时报告 `libssl.so: file format not recognized`，说明 Windows 检出的 SDK 将部分 `.so` 符号链接变成了文本文件。在 PowerShell 运行 `./tools/repair_sdk_symlink_stubs.ps1` 后重新构建。脚本只修复本地 `vendor/MaixCDK` 中指向同目录真实库文件的链接占位文件。

如果 WSL 链接成功但最后打包时报 `python: No such file or directory`，执行 `bash tools/finish_wsl_build.sh`。它在项目的忽略目录中为 MaixCDK 创建 `python3` 命令别名，并完成本地构建。
修改已有 C++ 文件后运行同一脚本即可增量编译；新增源文件时加 `--configure` 参数更新 CMake 源文件列表。

## 运行

### 从 MaixVision 运行

从项目根目录执行 `powershell -ExecutionPolicy Bypass -File .\tools\prepare_maixvision.ps1`，把两套已编译的模块及运行库同步到 `maixcam2_dual_launcher/`。在 MaixVision 中打开该文件夹，点击“运行项目”，选择 RINGS 或 STACK。每次修改 C++ 后先构建，再同步。

相机、模型、UART4 和显示参数统一在 `../maixcam2_dual_launcher/main.py` 配置。模型位于设备的 `/root/models/model_9238.mud`。串口格式见 [协议](COMMUNICATION_PROTOCOL.md)。

### 从 SSH 运行

```sh
./numbered_ring_cpp --camera /dev/video0 --model /root/models/model_9238.mud
```

可选：`--yolo-interval 1|2`（默认 2，三环确认后最多交替跟踪一帧；1 为每帧 YOLO）、`--roi-workers 1|2`、`--display-interval N`、`--trace FILE`（逐帧 CSV 结果及 `FILE.boxes.csv` 原始 YOLO 框）、`--save-frames DIR`（以无损 PNG 保存实际处理的原始帧，诊断时短时间启用）。`--replay-dir DIR --no-display --trace FILE` 会按 `frame_000001.png` 等顺序处理同一批帧，适合回归对照。按 Ctrl+C 或设备退出键结束。

每 100 帧输出阶段耗时、采集/解码耗时、跳帧数、三圆确认数、ROI 失败和椭圆拟合数。至少用同一批真实三圆环帧对照 Python 输出后，再替换当前运行程序；转盘图片不适合此验证。

同时启用 `--save-frames /root/ring_frames --trace /root/ring_trace.csv` 采集短样本后，在有 OpenCV 的电脑上执行 `python tests/compare_trace.py /path/to/ring_frames /path/to/ring_trace.csv`。使用旧 Python 算法作逐帧对照时，采集和回放都加 `--yolo-interval 1`。跟踪帧未调用 YOLO，因此 `FILE.boxes.csv` 不记录该帧的框。设备上的 C++ 程序独立运行。

在 Linux/WSL 开发环境中可先执行 `python3 tests/run_host_checks.py`，编译 C++ ROI 测试并与旧 Python 实现对照合成三圆和虚线外圈结果。


## 1.0.32 圆心精修与局部跟踪

缩小图像后的坐标还原考虑像素中心偏移。候选通过原有轮廓检查后，在原图沿椭圆法线的 ±4 像素范围采样 64 个方向，检查点数、角度分布、中心与轴长偏移；通过时只修正圆心，外环半径和同心环数量沿用候选测量。

RINGS 默认在一次 YOLO 后尝试跟踪一帧，再运行 YOLO。跟踪从上一帧的三个位置生成小区域，重新拟合当前图像，并检查覆盖率、位移、半径变化、三环几何和运动一致性。任一检查失败，立即在同一图像上进行 YOLO 搜索。STACK 继续每帧 YOLO。`--yolo-interval 1` 可用于现场比较每帧搜索的效果。

日志新增 YOLO 调用数和跟踪成功数；逐帧 CSV 末尾追加 `detector_source`、`tracking_ms`、`refine_ms`。跟踪帧的 `raw_boxes=0` 表示未运行 YOLO，当前三环的实测结果仍正常输出。通信字段和编码不变。测试与参考来源见 [优化说明](../docs/OPTIMIZATION_NOTES.md)。
