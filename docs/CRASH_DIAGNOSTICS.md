# Dual 运行中返回菜单的排查

1.0.36 排查记录，2026-10-11；STACK 当前版本 1.0.38 直接使用 YOLO 框中心。两个 AArch64 可执行文件已重新构建并同步到 dual，程序和动态库与构建输出一致，上传清单对应全部 13 个运行文件。

识别子程序结束后，Python 启动器会重新打开触屏菜单。这个行为本身不代表整机重启，也不代表同一个识别模式被自动重启。需要结合退出码和退出前的错误判断原因。

## ROI 检查结果

| 模式 | 当前边界处理 |
| --- | --- |
| RINGS | 检测框放大至 110%，四个边界限制在实际图像内，小于 8 像素的区域跳过。异常数值和不可安全转换的检测框在排序、裁切前排除。 |
| STACK | 当前 1.0.38 直接使用 YOLO 框中心，裁切次数为零；保留异常检测框排除。 |
| DISK | 粗搜、局部跟踪区域先裁切到图像内，再与配置搜索区求交。默认搜索区为 `(120,0,1040,720)`。 |
| 物料 | 三个固定区域按当前图像尺寸缩放，并裁切到图像内，再缩至 85×98 进行颜色识别。 |
| HOME | 局部搜索区裁切到图像内。缩放后的宽、高至少为 1，避免极窄输入缩成零宽或零高。 |

1.0.36 主机使用 AddressSanitizer、UndefinedBehaviorSanitizer 和浮点整数转换检查运行边界探针：RINGS/STACK 168 组；HOME、白盘、物料 64 组，每组包含连续更新及绘制。普通靠边、区域超出图像及大 ROI 均未复现崩溃。

修复前可复现两种异常输入问题：RINGS 的 NaN 检测框进入整数坐标转换，触发未定义行为检查；HOME 的 1280×1 图像缩放成零高度，触发 OpenCV resize 异常。这些结果说明需要保护异常输入，但不能证明它们就是实机突然退出的根因。运行入口仍要求原图为 1280×720，坐标和通信格式保持不变。

验证包含全部原生识别回归、RINGS 与 Python 基线对照、串口伪终端及协议检查，以及启动器 30 项测试。内存检查中，主机 OpenCV 的 libtbb.so.2 会报告固定 792 字节的退出时分配；仅调用 `cv::setNumThreads(1)` 的独立程序可复现同一报告。因此边界探针仅对这个库的泄漏报告使用限定抑制，保留程序代码的内存越界、未定义行为和浮点整数转换检查；这不代表对实机长期内存占用做过验证。

## 切换模式时释放资源

旧启动器通过 SIGTERM 结束原生子程序；MaixCAM2 SDK 默认信号注册没有处理 SIGTERM。1.0.36 在两个原生入口将 SIGINT、SIGTERM 转为退出标志：完成当前帧后退出循环，按正常顺序释放相机线程、显示和模型，再执行 SDK 退出清理。启动器仍等待最多 3 秒，超时才强制结束。

这改善了各模式切换时的资源清理，但没有实机证据证明先前的异常退出由资源残留造成。保留所有通信命令、帧长度、字段、CRC 及正常帧的识别流程。

## 下一次退出时看什么

启动器记录实际改变目标的有效串口命令，例如：

```text
Mode command: target=0x07 from=0x01
```

原生子程序意外结束时，日志记录退出码、模式和原因。例如 Linux 下段错误为：

```text
Program exited: -11 mode= rings target=0x01 reason= Segmentation fault
```

| 退出码/日志 | 含义及排查方向 |
| --- | --- |
| 0，reason=exit flag | 程序沿退出标志正常返回；核对长按键、退出请求和前面的模式控制记录。 |
| 255，reason=error | 原生入口捕获异常后返回 -1，Linux 进程退出码为 255；看前面的 `Exception:` 具体内容。 |
| -11 / Segmentation fault | 进程被 SIGSEGV 结束，查图像索引、指针或 SDK 调用。 |
| -6 / Aborted | 进程被 SIGABRT 结束，查断言、未捕获异常和线程错误。 |
| -9 / Killed | 进程被 SIGKILL 结束；是否内存不足须结合内核日志中的 OOM / Killed process 判断。 |
| OpenCV 报 roi.x / roi.width / Mat | 重点检查异常记录中 ROI 与当时图像宽高。 |
| camera frame resolution changed / expected 1280x720 | 解码帧尺寸变化，入口拒绝按错误尺寸输出坐标。 |
| camera poll / dequeue / requeue failed | 采集接口错误；和 ROI 裁切属于不同调用阶段。 |
| 30 consecutive MJPG decode failures | 连续 30 帧解码失败，采集线程结束；单帧坏 JPEG 已按丢帧处理。 |
| write telemetry port / lock telemetry port | 串口结果发送异常；查错误文本，不能据此判定 ROI 越界。 |

本轮尝试通过配置的设备地址读取应用和内核日志，但 SSH 先超时、随后无路由，未取得这次退出的实机日志，也未部署本地版本。因此目前只能确认上述代码保护和资源清理问题，不能宣布现场故障已消除。

## 参考实现

- [OpenCV Mat 的 ROI 范围断言](https://github.com/opencv/opencv/blob/4.x/modules/core/src/matrix.cpp)
- [MaixCDK 图像 crop 实现](https://github.com/sipeed/MaixCDK/blob/main/components/vision/src/maix_image.cpp)
- [MaixCAM2 默认信号处理](https://github.com/sipeed/MaixCDK/blob/main/components/basic/port/maixcam2/maix_sys_maixcam2.cpp)
- [MaixCDK 入口异常处理](https://github.com/sipeed/MaixCDK/blob/main/components/basic/include/maix_util.hpp)

本地边界探针和读取脚本位于 `.maixpy/crash_check/`，属于检查中间文件；车载应用仍仅上传整个 `maixcam2_dual_launcher/` 文件夹。

两个 C++ 项目通过 MaixCDK 支持的 `compile/gen_binary.cmake` 项目钩子，调用根目录 `tools/cmake/native_binary.cmake`。构建只在 `build/` 保留可执行文件和动态库，再由 `tools/prepare_maixvision.ps1` 同步至 dual 文件夹；C++ 构建不再生成 `dist` 副本或安装包。MaixVision 自身执行项目时生成的上传缓存属于其内部流程。
