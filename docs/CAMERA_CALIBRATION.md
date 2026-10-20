# USB 摄像头棋盘格校准

运行文件：`../tools/calibrate_usb_camera.py`。目标是连接到 MaixCAM2 的外接 UVC 摄像头，默认设备为 `/dev/video0`，采集模式为 1280×720、MJPG、请求 30 FPS，与 Dual Locator 的采集分辨率一致。

## 运行

1. 停止正在使用相机的定位程序，在 MaixVision 中打开并运行项目根目录的 `tools/calibrate_usb_camera.py`。
2. 固定相机焦距。把平整的棋盘完整放入画面，四周留出白边。
3. 点击 **FIND**。程序自动寻找内角点网格，画出角点约 2 秒。核对标记是否覆盖完整棋盘。误识别时在添加样本前重新 FIND。
4. 点击 **ADD** 采集当前姿态。每次移动、倾斜棋盘或改变距离，覆盖中央、边缘和四角。程序拒绝与已采集画面过于相似的姿态。建议 20～30 张，最低 15 张。
5. 点击 **CALIBRATE** 计算并保存参数。画面显示 RMS 重投影误差；超过 1.0 像素、数值异常或径向模型不稳定时会拒绝保存，可以继续补充样本。
6. 保存后点击 **VIEW** 循环查看原始画面、校正画面、左右对照。使用新的棋盘姿态检查边缘直线，左右分别显示完整画面。
7. 点击 **EXIT** 退出并释放相机。计算和识别在后台线程中执行，屏幕仍可操作；单次 OpenCV 调用执行期间不能被中断。

检测与校准使用原始分辨率的角点。格长单位为 1，物点坐标使用等间距规则网格。相机焦距和输出模式应在采集及使用参数时保持一致。

## 结果文件

设备目录：

```text
/maixapp/share/camera_calibration/<本次日期时间>/
    view_001.png          原始校准照片
    view_002.png
    ...
    observations.json     对应角点、网格尺寸及分辨率
    calibration.json      完整参数与每张图的 RMS
    calibration.yaml      可用 OpenCV FileStorage 读取的参数
```

每次运行建立独立目录，保存路径会打印在 MaixVision 终端。JSON 中包含：

- `camera_matrix`：3×3 内参矩阵；
- `dist_coeffs`：按 `k1,k2,p1,p2,k3` 排列的畸变系数；
- `image_size`：宽、高；
- `new_camera_matrix`：预览使用的内参，等于原始内参；
- `board_inner_corners`、`view_count`、`rms_px`、`per_view_rms_px`。

预览保留 1280×720 像素画布，使用原内参映射，边缘可能出现黑边。RMS 是参与拟合照片的误差，最终效果需用额外画面核对。

## 自动识别范围与配置

新版 OpenCV 使用 `findChessboardCornersSBWithMeta` 扩展网格检测，自动返回检测到的行列数。请展示完整棋盘并核对角点标记，部分遮挡可能只识别到局部网格。

旧版 OpenCV 使用常见尺寸及两边各 3～12 个内角点的搜索。自动识别困难时，可以在文件顶部设置 `BOARD_INNER_CORNERS = (9, 6)` 等值作为备用。内角点数是每行/列格子数减 1。默认 `None` 为自动模式。

`CAMERA_INDEX`、`CAMERA_SIZE`、`CAMERA_FPS`、`OUTPUT_ROOT` 可在文件顶部调整。若相机实际输出不是请求的尺寸，脚本会明确报错，防止使用错误分辨率标定。

该脚本生成相机标定结果和预览。将参数用于 Dual Locator 时，需要在 C++ 识别前接入图像校正，并检查校正后的 ROI、目标点与上位机坐标映射。

## 本地验证

`tests/dual/test_camera_calibration.py` 使用合成棋盘及已知投影参数，覆盖自动识别、旋转、旧版搜索、透视、重复姿态、最低样本数、参数恢复、异常误差和文件读写。

在具备 NumPy 和 OpenCV 的 Python 环境中运行：

```text
python tests/dual/test_camera_calibration.py -v
```

实现依据：[OpenCV 棋盘标定](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html)、[扩展网格检测](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)、[Sipeed OpenCV 与 USB 摄像头接口](https://wiki.sipeed.com/maixpy/doc/zh/vision/opencv.html)。
