# MaixCAM2 C++ 三圆环程序

这是独立的 C++ 程序，运行时不需要 Python。沿用当前 Python 程序的 1280×720 MJPG 输入、YOLO 模型、ROI 缩放、最多 5 次椭圆拟合、三圆几何阈值和显示配色。YOLO 的数字类别不参与 1/2/3 编号。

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

先在 Windows PowerShell 执行 `./tools/prepare_maixvision.ps1`，它会把已编译的程序和 MaixCDK 打包的库复制到 `maixvision_project/`。在 MaixVision 中连接设备，选择“打开文件夹/项目”，打开**这个** `maixvision_project` 文件夹，然后点击“运行项目”，不要点“运行当前文件”。MaixVision 会自动发送整个文件夹并执行其中的 `main.py`；该入口立即用 `execve` 启动 C++ 程序。日志留在 MaixVision 运行窗口，设备端不需要手动 SCP。

修改 C++ 源码后，先在 WSL 重新编译，再执行一次 `./tools/prepare_maixvision.ps1`，最后在 MaixVision 点击“运行项目”。MaixVision 不会替 C++ 编译源码。模型仍使用设备上现有的 `/root/models/model_9238.mud`。
摄像头路径、模型路径、ROI 工作线程数和显示间隔可直接在 `maixvision_project/main.py` 顶部修改，随后点击“运行项目”；这些启动参数无需重新编译。
串口发送由同一文件顶部的 `SERIAL_PORT` 和 `SERIAL_BAUD` 控制。配置为空时不打开串口；配置实际设备端口后，每个处理帧发送固定 20 字节、`mode=01`、带 CRC16 的 v4 二进制包。包中包含最多三个独立实测圆心的原图坐标；未确认时从左到右排列、没有编号，三环确认后按 1/2/3 编号排列并发送有效角度。缺失槽位为无效值。格式见 `COMMUNICATION_PROTOCOL.md`，上位机须同步更新长度、字段和 CRC 范围。画面和 CSV 的 `dx/dy` 仍用于查看对位偏差。

### 从 SSH 运行

```sh
./numbered_ring_cpp --camera /dev/video0 --model /root/models/model_9238.mud
```

可选：`--roi-workers 1|2`、`--display-interval N`、`--trace FILE`（逐帧 CSV 结果及 `FILE.boxes.csv` 原始 YOLO 框）、`--save-frames DIR`（以无损 PNG 保存实际处理的原始帧，诊断时短时间启用）。`--replay-dir DIR --no-display --trace FILE` 会按 `frame_000001.png` 等顺序处理同一批帧，适合回归对照。按 Ctrl+C 或设备退出键结束。

每 100 帧输出阶段耗时、采集/解码耗时、跳帧数、三圆确认数、ROI 失败和椭圆拟合数。至少用同一批真实三圆环帧对照 Python 输出后，再替换当前运行程序；转盘图片不适合此验证。

同时启用 `--save-frames /root/ring_frames --trace /root/ring_trace.csv` 采集短样本后，在有 OpenCV 的电脑上执行 `python tests/compare_trace.py /path/to/ring_frames /path/to/ring_trace.csv`。这个工具复用旧 Python 算法作对照，只用于测试；设备上的 C++ 程序独立运行。

在 Linux/WSL 开发环境中可先执行 `python3 tests/run_host_checks.py`，编译 C++ ROI 测试并与旧 Python 实现对照合成三圆和虚线外圈结果。
