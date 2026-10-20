# 工创智能搬运视觉项目

车上运行目录是 **maixcam2_dual_launcher/**。在 MaixVision 中打开这个文件夹并点击“运行项目”；上传到车上时直接上传整个 dual 文件夹，保持两个模块及运行库的目录结构。

| 目录 | 职责 |
| --- | --- |
| maixcam2_dual_launcher/ | 触屏入口、UART4 控制协议、两套可执行模块和各自运行库 |
| maixcam2_numbered_ring_cpp/ | RINGS 三圆环与 STACK 堆叠工位模块源码、构建工具和测试 |
| maixcam2_white_disk_cpp/ | DISK 白盘、转盘物料、HOME 回家模块源码、构建工具和测试 |
| tools/ | PC 构建同步脚本和 USB 相机棋盘格标定工具 |
| tests/dual/ | 入口、通信协议、回家控制和相机标定测试 |
| tests/data/ | 保留的工位照片和视频抽帧 |
| docs/ | 主控对接、抓取联调、标定和识别说明 |
| vendor/MaixCDK/ | C++ 编译所需 SDK、工具链和依赖 |

## 构建和同步

已配置本机 WSL 构建环境时，从项目根目录执行：

```powershell
wsl -d Ubuntu-22.04 -- bash -lc 'cd /mnt/c/Users/breeze/Desktop/gongchuang && bash maixcam2_numbered_ring_cpp/tools/finish_wsl_build.sh && bash maixcam2_white_disk_cpp/tools/finish_wsl_build.sh'
powershell -ExecutionPolicy Bypass -File .\tools\prepare_maixvision.ps1
```

同步脚本把 build/ 中的可执行文件和运行库更新到 dual。app.yaml 列出完整应用文件。修改启动参数只需编辑 dual/main.py；修改 C++ 算法需要重新编译并同步。

## 运行与通信

菜单顶部 **6 EDGE** 使用完整Lab目标／背景模型，先点米白块、再点灰背景，USE应用、容差微调、SAVE保存。独立运行模式 **5 ALIGN** 读取保存阈值，检测米白区块与灰色背景的分界，输出当前边线相对图像中心的法向像素距离和相对竖直方向的角度。见 [边线校准说明](docs/EDGE_ALIGNMENT.md)。

HSV用SMART暂停后点原图目标，预览轮廓和推荐掩码，APPLY+SAVE应用并保存；EDGE使用AUTO冻结后分别采样目标与背景，USE应用、SAVE保存。两者均显示原图和掩码。

菜单右上角 **7 HSV** 按红1、黄2、蓝3、绿4、黑5、浅蓝6标定。SMART暂停后点原图目标，APPLY+SAVE应用并保存推荐；颜色重叠只提示，正式识别按同一物料内颜色覆盖比例最高者判色，最低支持率60%，同票为未知。MANUAL内选择H/S/V页，拖动上下限滑条或用−/＋每次精调1，查看掩码。保存后重新进入物料识别即可使用。详见 [HSV 标定说明](docs/HSV_CALIBRATION.md)。

运行菜单有RINGS、DISK、STACK、HOME、ALIGN五个按钮，顶部HSV、EDGE打开阈值工具。长按机身OK返回菜单，在菜单中长按退出。UART4为A21 TX、A22 RX、/dev/ttyS4，115200 8N1。相机为/dev/video0；RINGS和STACK模型在设备/root/models/model_9238.mud。

串口帧格式与控制指令见 [主控对接说明](docs/UPPER_COMPUTER_INTEGRATION.md)，抓取联调见 [联调清单](docs/GRASP_PROTOCOL_REVIEW.md)，回家算法和验证范围见 [识别说明](docs/DUAL_LOCATOR.md)。

## 主机验证

在有 NumPy、OpenCV、g++ 的 Linux/WSL 环境中执行：

```sh
python3 -B -m unittest discover -s tests/dual -v
python3 -B -m unittest discover -s maixcam2_numbered_ring_cpp/tests -p 'test_python_baseline.py' -v
python3 -B maixcam2_numbered_ring_cpp/tests/run_host_checks.py
bash maixcam2_white_disk_cpp/tests/run_host_checks.sh
```

三圆环测试参考代码位于 maixcam2_numbered_ring_cpp/tests/reference/，用于比较 C++ 输出。设备连接配置保存在本机 .maixpy/，该目录由 Git 忽略。
