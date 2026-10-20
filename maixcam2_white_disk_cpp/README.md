# MaixCAM2 白盘与三物料区域 C++ 工程

1.0.40 的物料识别支持红1、黄2、蓝3、绿4、黑5、浅蓝6，按智能搬运任务码分别识别和上报。蓝、浅蓝及黑色均可在 dual 菜单的 HSV 页面独立标定，保存后断电保留。详见 [HSV 标定说明](../docs/HSV_CALIBRATION.md)。

本模块负责白盘定位、转盘物料识别和回家角点检测。它与三圆环 C++ 工程使用同一套 USB 摄像头采集方式：`/dev/video0`、MJPG、1280×720、后台线程只保留最新完整帧。画面显示通过 MaixCDK `Display`，识别坐标基于原生 1280×720 画面。

## 在 MaixVision 中运行

1. 在 PC 上交叉编译两套 C++ 模块，从项目根目录执行 `powershell -ExecutionPolicy Bypass -File .\tools\prepare_maixvision.ps1`。
2. 在 MaixVision 中打开整个 `maixcam2_dual_launcher` 文件夹，点击“运行项目”，选择 DISK 或 HOME。修改 C++ 后重新构建并同步。
3. 白盘与物料阶段通过主控串口命令切换，冻结与恢复保留计数；长按 OK 返回菜单。

白盘阶段以画面中心 `(640,360)` 为目标点 `(0,0)`，盘心是识别点；屏幕显示两处十字、黄色连线以及带正负号的 `dx/dy`。统一入口使用 UART4，每个定位帧发送 `mode=02` 的 12 字节包；物料阶段每帧发送 mode=03 的 38 字节包，按左上、右上、中间下发送 color/flags，偏移 10 为总确认计数。空位为 7，允许重复；非空位互异，未知或未稳定时沿用旧颜色。抓取前发 target=04 并等成功应答冻结结果，完成后发 05 恢复并重建参照，计数保留。详见 [白盘与物料协议](COMMUNICATION_PROTOCOL.md)。

## 白盘定位与调试

`../maixcam2_dual_launcher/main.py` 中的 `--disk-roi 120,0,1040,720`、`--radius-min 325`、`--radius-max 700` 是针对 1280×720 USB 画面的搜索约束，对应拟合直径650～1400像素，用于排除爪子形成的小圆。ROI 是粗搜区域 `(x,y,宽,高)`，候选圆心也必须在其中；应给可见盘沿留足空间。半径单位为原图像素，椭圆使用两条半轴的平均值；粗搜、精拟合和后续跟踪都检查范围。若转盘接近画面边缘，应相应扩展 ROI。

白盘定位启动后，程序先在缩小图上用 Hough 圆和轮廓找粗圆，再在原图的候选盘沿附近沿径向采样。验证同时检查最长连续圆弧、角度分布、拟合误差；单独一小段圆弧不能确认白盘。首次锁定或大幅跳变后重新定位时，需连续五帧圆心与半径稳定，才显示绿色 `LOCKED` 并报告圆心。已锁定时逐帧验证盘沿，并平滑显示圆心和半径，缓慢移动不会因五帧静止条件变黄。黄色圆是尚未确认的本帧候选。丢失后显示 `SEARCHING`，日志输出一次 `disk center=none`；短暂丢失仍用旧位置帮助下一帧搜索，但不会将旧圆心当作本帧结果。锁定后优先局部追踪，质量降低时重新粗搜。

正常运行让 `TRACE_CSV` 和 `SAVE_DIR` 保持空字符串。采集调试材料时可在 `main.py` 中设置，例如 `TRACE_CSV="disk_trace.csv"`、`SAVE_DIR="disk_frames"`。只在白盘阶段写入 CSV 和原始 PNG；默认最多保存 30 帧，文件名为 `frame_000001.png` 起。写 PNG 会降低该段 FPS，测性能时应关闭保存和 CSV。各阶段都将完整 1280×720 识别帧（叠加框和文字）送到 MaixVision，并按 `DISPLAY_INTERVAL` 显示。设备内置屏幕使用 `FIT_CONTAIN` 按比例缩放以保留完整视野，屏幕物理像素数不会变成 720P。采集/解码仍在原线程，只处理最新帧。

CSV 每行是一帧，含 `confirmed`、圆心/半径、粗圆候选数 `coarse_candidates`、有效盘沿点数 `boundary_points`、最长连续弧度 `arc_deg`、跨多个圆弧的角度分布 `span_deg`、拟合均方根误差 `rms_px`、圆心/半径跳变、丢帧计数及粗搜、精修、检测、显示耗时。未确认帧的圆心和半径留空。终端每 50 帧打印当前阶段的 FPS 和耗时；进入物料模式会重启程序，物料阶段 FPS 单独统计。

已有原始帧可在设备上直接回放：

```sh
./white_disk_cpp --replay-dir /path/to/disk_frames --start-stage aligning --no-display --no-key --trace /tmp/disk_replay.csv
```

回放帧必须为 1280×720，且从 `frame_000001.png` 连续编号。人工标注圆心后，将 CSV 中 `confirmed=1` 的结果与标注逐帧比较；另外用无盘帧检查是否出现可信输出。主机合成样例仅验证基本逻辑，95% 误差不超过 10 像素、实机稳定追踪 20 FPS 需要当前摄像头的原始帧和 MaixCAM2 实测确认。

标注 CSV 使用 `frame,present,center_x,center_y` 四列；`present=0` 的无盘帧可将坐标留空。对回放结果运行 `python tests/evaluate_trace.py labels.csv disk_replay.csv`，会输出可信检测中误差不超过 10 像素的比例、所有有盘帧的检出比例和无盘误报数。这里的 `frame` 对应回放文件名的数字编号。

## 矩形校对

三个矩形在 `main/src/disk_locator.cpp` 的 `material_rois()` 中直接使用 1280×720 像素坐标配置，格式为 `(x,y,宽,高)`。上方两框为340×292，关于画面中心线x=640对称；中下框为340×250，顶部位置不变，底边上移42像素。各框缩小到85×98进行识别：

| 编号 | 1280×720 暂定矩形 `(x,y,宽,高)` |
| --- | --- |
| 1 | `(150,0,340,292)` |
| 2 | `(790,0,340,292)` |
| 3 | `(470,428,340,250)` |

640×480 与 1280×720 的视角及裁切可能不同。这些只是便于在新画面中看见矩形的初始位置，实拍后应按你的画面重新校对。物料 ROI 送入分类器前缩到旧处理尺寸的一半，并按面积比例调整轮廓、形态学参数；颜色阈值与五帧投票规则保持不变。

## 编译和测试

交叉编译（已配置 WSL 和 MaixCDK 的 PC）：

```powershell
wsl -d Ubuntu-22.04 -- bash -lc 'cd /mnt/c/Users/breeze/Desktop/gongchuang/maixcam2_white_disk_cpp && export MAIXCDK_PATH=/mnt/c/Users/breeze/Desktop/gongchuang/vendor/MaixCDK && /home/breeze/.local/bin/maixcdk build -p maixcam2 --toolchain-id default'
powershell -ExecutionPolicy Bypass -File .\tools\prepare_maixvision.ps1
```

命令行程序支持 `--help` 查看所有白盘搜索、回放、保存与显示选项。

## 1.0.12 联调更新

物料阶段每处理帧只发送一帧mode=03完整结果，38字节。颜色与计数保持偏移4～10，阶段、参照就绪、运行标识及图像时序合并在同一帧。CRC位于36～37，覆盖2～35。04/05成功ACK后紧接一帧对应03结果，kind分别为1／2；共享UART锁确保整帧发送。

主控同步更新03长度和解析器，并核对实际冻结结果后决定抓取。计数修复、冻结／恢复行为保留；位姿标定与实物验证见 [联调清单](../docs/GRASP_PROTOCOL_REVIEW.md)。

## HOME 回家角点模式

`--home`进入独立的蓝色启停区角点检测流程，使用现有USB相机、显示、长按退出和串口发送组件；此流程不运行白盘／物料检测。双程序入口提供HOME按钮与target=07控制，统一设置UART4引脚，并读取mode=05、14字节结果。详见 [HOME协议与部署说明](../docs/UPPER_COMPUTER_INTEGRATION.md)。

`tests/home_locator_test.cpp`包含局部入画、旋转、亮度、遮挡、丢失、歧义拒绝与mode=05协议检查；可传入两张参考照片验证完整视图及无红线局部裁切。使用主机OpenCV构建时链接`home_locator.cpp`和`telemetry_protocol.cpp`。


### HOME 1.0.33

首次用稀疏 RGB 采样扫描全图；找到角点后，优先在上帧位置附近重新测量当前帧，失败立即全图搜索。模糊产生的短折线会先合并，再用原图明暗边缘精修，并检查两段边线方向一致性以拒绝圆形蓝物料。失去目标后立即输出无效坐标。显示采用 640×360 预览，检测与串口坐标仍为 1280×720 原图坐标。

HOME perf 包含 mask_ms、candidate_ms、refine_ms、display_ms、wait_ms、capture_fps、decode_ms、valid_frames 与 local_frames。valid_frames 表示窗口内成功帧／处理帧数；valid 保留为当前打印帧的状态。串口 mode=05、14 字节字段与 CRC 不变。
