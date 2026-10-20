# Dual Locator 车载应用

1.0.46的 **6 EDGE** 使用完整Lab模型：AUTO后先点米白区块、再点灰背景，USE应用，主页面只调TOLERANCE容差，支持拖动和−/＋，SAVE持久保存。**5 ALIGN**独立读取该模型，检测区块与背景边线；串口target=08，结果mode=06。首次更新完整Lab后需要重新采样。见 [Lab调参与边线校准](../docs/EDGE_ALIGNMENT.md)。

**7 HSV**显示原图和掩码：选颜色，SMART暂停，再点原图目标，核对绿色轮廓和推荐掩码，APPLY+SAVE应用并保存；也可USE应用、SAVE保存，CANCEL放弃并恢复实时画面。颜色重叠只提示，不阻止独立标定；正式识别在同一物料内比较各颜色覆盖比例，最高且达到60%胜出，同票为未知。MANUAL内按H/S/V切页微调，保留滑条与大号−/＋，MORE中有LOAD SAVED与RESET THIS COLOR。HSV调参与物料识别直接使用相机输出的颜色，更新后请重新复核六色阈值。见 [HSV调参](../docs/HSV_CALIBRATION.md)。

这是上传到车上的完整运行文件夹。MaixVision 选择“打开文件夹/项目”，打开 maixcam2_dual_launcher，再点击“运行项目”。

- main.py：触屏菜单、模式切换及 UART4 引脚设置。
- control_protocol.py：主控命令解析与应答。
- numbered_ring/：RINGS、STACK 可执行文件及对应运行库。
- white_disk/：DISK、物料识别、HOME 可执行文件及对应运行库。
- app.yaml：应用信息与完整文件清单。

UART4 使用 A21 TX、A22 RX、/dev/ttyS4，115200 8N1；USB 相机为 /dev/video0。圆环和堆叠模型由设备 /root/models/model_9238.mud 提供。进入模式后长按 OK 返回菜单，在菜单长按退出。

1.0.38 的 STACK 使用当前帧纯 YOLO 框中心 `(x+w/2,y+h/2)`。画面十字和串口坐标使用同一中心，工位选择、编号与 20 字节通信协议保持原规则。STACK 屏幕显示当前刷新帧实际发送的 mode、state 和有效圆心数量，三秒日志统计各数量的已发送帧数。详细说明见项目根目录 docs/STACK_COMM_CHECK.md。

保留 1.0.36 的异常检测框和缩放尺寸保护、模式切换资源释放及退出日志，以及 1.0.35 的 UART4 默认监听释放；HOME 核心算法及其日志版本仍为 1.0.33。详细说明、测试和标定工具位于项目根目录 docs/、tests/、tools/，意外退出检查见 docs/CRASH_DIAGNOSTICS.md。
