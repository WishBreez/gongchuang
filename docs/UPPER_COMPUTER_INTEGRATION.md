# MaixCAM2 双视觉程序上位机对接说明

当前应用 **1.0.46**，更新日期2026-10-19。触屏1启动Rings，2启动白盘定位，3启动STACK，4启动HOME，5启动ALIGN边线校准；顶部7 HSV、6 EDGE是阈值工具。转盘物料颜色识别由target=03启动。HOME原生程序日志中的算法版本为1.0.33。

白盘定位默认拟合半径范围325～700原图像素，等效直径650～1400；椭圆半径按两条半轴的平均值计算。粗搜、精拟合和跟踪结果均检查半径范围，用于排除爪子形成的小圆候选；串口协议不变。

当前物料 HSV 阈值范围与重叠处理见 [物料 HSV 阈值](../maixcam2_white_disk_cpp/MATERIAL_HSV.md)。

| mode | 数据 | 长度 |
| --- | --- | ---: |
| 01 | RINGS 圆心原图坐标 | 20 |
| 02 | 白盘定位dx/dy | 12 |
| 03 | 转盘物料完整结果 | 38 |
| 04 | STACK 圆心原图坐标（字段同 RINGS） | 20 |
| 05 | HOME 固定场地角点原图坐标与dx/dy | 14 |
| 06 | ALIGN 当前边线相对图像中心的法向距离与竖直方向角 | 14 |
| 11 | 命令应答 | 7 |

相机/dev/video0、1280×720，原点左上，x向右、y向下。Rings模型/root/models/model_9238.mud。物料ROI为左上(150,0,340,292)、右上(790,0,340,292)、中间下(470,428,340,250)，均缩小到85×98处理。中下框顶部位置不变，底边由720上移至678。短按不切换识别阶段，长按退出当前程序。

## 串口模式控制

使用双程序入口时，上位机通过同一 UART4 收发二进制帧：A21 TX 接上位机 RX，A22 RX 接上位机 TX，GND 共地，3.3V TTL，115200 8N1，无流控。入口负责接收命令，识别子程序负责发送结果。

启动器是模式命令的唯一接收者；原生识别子程序仅写串口。MaixPy导入时会启动SDK默认串口监听，默认端口同样为UART4；1.0.35在应用内释放该监听，防止菜单进程或预先导入MaixPy的运行器抢走命令。不修改设备全局通信设置。命令按下表以HEX二进制发送，不添加文本字符或换行。

### 上位机发送：mode=0x10，6 字节

| 偏移 | 类型 | 含义 |
| ---: | --- | --- |
| 0～1 | 字节 | A5 5A |
| 2 | uint8 | 10 |
| 3 | uint8 | target |
| 4～5 | uint16 | 小端 CRC16，覆盖偏移 2～3 |

| target | 执行内容 | 完整HEX命令（6字节） |
| --- | --- | --- |
| 00 | 返回触屏菜单 | `A5 5A 10 00 7C 1E` |
| 01 | 启动 Rings 程序，发送 mode=01 | `A5 5A 10 01 5D 0E` |
| 02 | 启动白盘定位程序，发送 mode=02 | `A5 5A 10 02 3E 3E` |
| 03 | 启动物料识别程序，发送 mode=03 | `A5 5A 10 03 1F 2E` |
| 04 | 冻结当前物料识别，不重启 | `A5 5A 10 04 F8 5E` |
| 05 | 恢复当前物料识别，不重启 | `A5 5A 10 05 D9 4E` |
| 06 | 启动 STACK 堆叠工位识别，发送 mode=04 | `A5 5A 10 06 BA 7E` |
| 07 | 启动 HOME 回家校准，发送 mode=05 | `A5 5A 10 07 9B 6E` |
| 08 | 读取保存阈值启动独立 ALIGN，发送 mode=06 | `A5 5A 10 08 74 9F` |

**实际切换 00/01/02/03/06/07/08 模式时先结束当前子程序、等待退出，再启动目标程序。02 与 03 之间同样重启白盘程序。** 相同目标正在运行时，重复命令只确认，不重启。进入 03 会重置颜色历史与确认计数。

短按机身按键不再切换白盘／物料阶段，阶段切换均由上位机串口命令控制。长按OK退出当前识别程序并返回菜单；菜单长按退出应用。触屏1启动Rings，2启动白盘定位，3启动STACK（target=06），4启动HOME（target=07），5启动ALIGN（target=08）。HSV与EDGE仅调参，不发送识别结果。

### 设备应答：mode=0x11，7 字节

| 偏移 | 类型 | 含义 |
| ---: | --- | --- |
| 0～1 | 字节 | A5 5A |
| 2 | uint8 | 11 |
| 3 | uint8 | 原命令 target |
| 4 | uint8 | status：0=接受并调度，1=不支持的目标，2=切换、启动或控制失败，3=物料控制时未运行物料程序 |
| 5～6 | uint16 | 小端 CRC16，覆盖偏移 2～4 |

CRC 错误命令静默丢弃。对 00/01/02/03/06/07/08，应答 0 表示已调度启动，不代表相机已经就绪；上位机以收到对应识别结果帧确认开始输出。RINGS 的 mode=01 与 STACK 的 mode=04 使用相同字段格式，主控按 mode 区分当前算法。应答可与识别帧出现在同一接收流，应按 mode 判断长度。菜单没有持续识别数据，切换期间可能暂时无帧。

发送示例（ser 为已打开的串口）：

```python
import binascii
import struct

def make_mode_command(target):
    if target not in (0, 1, 2, 3, 4, 5, 6, 7, 8):
        raise ValueError("unsupported target")
    payload = bytes((0x10, target))
    return b"\xA5\x5A" + payload + struct.pack("<H", binascii.crc_hqx(payload, 0xFFFF))

ser.write(make_mode_command(6))  # 堆叠工位圆环定位（输出 mode=04，字段同 RINGS）
ser.write(make_mode_command(7))  # 回家角点校准（输出 mode=05，14字节）
ser.write(make_mode_command(8))  # ALIGN边线观测（输出 mode=06，14字节）
ser.write(make_mode_command(2))  # 白盘定位
ser.write(make_mode_command(3))  # 重启进入物料识别
# 收到物料结果并决定抓取后：
ser.write(make_mode_command(4))  # 等成功应答后执行抓取
# 抓取完成、机械臂移出画面后：
ser.write(make_mode_command(5))  # 保留计数并重新建立参照
```



## 识别结果

ALIGN的mode=06输出边线相对图像中心的法向像素距离，以及相对画面竖直方向的角度[-90°,90°]。state=81时当前几何量有效，00/01的距离与方向无效。主控结合相机安装与控制目标解释图像量。完整字段、调参步骤见 [米白区域阈值与校准模式](EDGE_ALIGNMENT.md)。

### 3.1 `mode=0x01`：RINGS 圆环坐标，20 字节

| 字节偏移 | 长度 | 类型 | 内容 |
| ---: | ---: | --- | --- |
| 0 | 2 | 字节 | 帧头 `A5 5A` |
| 2 | 1 | `uint8` | `mode=01` |
| 3 | 1 | `uint8` | `state` |
| 4 | 2 | `int16` | `xA` |
| 6 | 2 | `int16` | `yA` |
| 8 | 2 | `int16` | `xB` |
| 10 | 2 | `int16` | `yB` |
| 12 | 2 | `int16` | `xC` |
| 14 | 2 | `int16` | `yC` |
| 16 | 2 | `int16` | `yaw`，单位 0.01° |
| 18 | 2 | `uint16` | CRC16，低字节在前 |

A/B/C 是坐标槽名。两种模式使用同一编码函数，mode 分别为01／04，其他字段、状态编码、缺失槽、yaw、CRC 规则和发送频率一致。CRC 都覆盖 mode 到最后载荷，因此随 mode 计算各自的校验值。每槽发送一个 `Ring.center` 四舍五入后的原图整数中心；无效槽的两个字段均为 `-32768`（各字段字节 `00 80`）。`(0,0)` 是有效坐标。没有圆环时三个槽均无效。

| `state` | A/B/C 内容 | 编号含义 | `yaw` |
| --- | --- | --- | --- |
| `0x00` | 三槽均无效 | 无编号 | 无效 |
| `0x01` | A 为有效中心，B/C 无效 | A 未编号 | 无效 |
| `0x02` | A/B 为两个独立有效中心，C 无效 | 从左到右排序，未编号 | 无效 |
| `0x03` | 三个独立有效中心 | 几何未确认；选评分最高三环后从左到右排序 | 无效 |
| `0x83` | A/B/C 为确认编号的三个有效中心 | A=1 号、B=2 号、C=3 号 | 有效 |

低 7 位为本包有效圆心数量（最多 3），最高位 `0x80` 表示三环几何已确认。未确认时横坐标相同的候选按纵坐标从小到大排序。只有 `0x83` 的槽顺序代表已确认的 1/2/3 编号。

RINGS 的 B 为实际拟合出的 2 号圆心；其画面对位线仍使用几何投影识别点，可能与 B 存在少量差异。RINGS 的 YOLO 暂定中心不填入缺失槽，恢复流程只有在当前帧重新拟合到圆环后才发送该实测圆心。STACK 的 B 为当前帧 2 号 YOLO 框中心；具体定位规则见下节。两种模式的 state=0x83 均表示三个工位已确认编号，主控按同一方式取 A/B/C 和 yaw。

`yaw = atan2(y3-y1, x3-x1) × 180/π`，编码前乘 100 并四舍五入。图像 `y` 向下，3 号圆环在 1 号圆环右下方时为正。`yaw=286` 表示 `+2.86°`。除 `state=0x83` 外，`yaw=32767`（`FF 7F`）表示无效。

#### 两点可用时的主控处理约束

扩展后的 `state=0x02` 提供 A/B 两个独立有效中心，主控可由此计算间距和连线方向。**A/B 的左右顺序不能直接解释为 1/2、2/3 或 1/3，`yaw` 字段仍无效。**

主控可以生成上述三种候选映射，并结合已知尺寸与透视关系、上一次三环确认的位置、跨帧稳定性和机械可达性筛选。共线性需要参考已有直线或第三点；两个点本身不能通过共线性区分编号。

只有候选唯一且满足主控稳定性要求时才能继续工作；无法唯一确定时继续等待 `state=0x83`。设备不会补造缺失圆心，也不保证两点必然能确定编号。候选推断由主控实现，本次设备端仅扩展观测数据。

### `mode=0x04`：STACK 堆叠工位圆心，20 字节

STACK 的 mode=04 与 RINGS 的 mode=01 具有相同返回内容：state、xA/yA、xB/yB、xC/yC、yaw 和 CRC。字段偏移、坐标系、状态编码、缺失值、帧长度和 CRC 规则一致，上位机复用同一字段解析流程并按 mode 区分算法。target=06 启动堆叠算法并返回 mode=04；target=01 启动原三圆环算法并返回 mode=01。

上位机读取坐标数量使用 `state & 0x7F`，编号确认使用 `state == 0x83`。`state=0x03` 仍有三个有效坐标，yaw 无效；只接收 `0x83` 会忽略这组三中心观测。1.0.37 的 STACK 屏幕新增 `TX:04 STATE:03 CENTERS:3/3` 等发送状态，直接取自该刷新帧发送的二进制包。串口每帧发送，屏幕仍每三帧刷新。三秒日志中 `tx_centers_0_1_2_3=a/b/c/d` 分别表示发出 0、1、2、3 个中心的帧数，`tx_confirmed` 是其中 state=83 的帧数；未启用串口时屏幕显示 `STACK UART:OFF`。检查记录见 [STACK 通信检查](STACK_COMM_CHECK.md)。

1.0.38 的 STACK 圆心直接取当前帧 YOLO 检测框中心 `(x+w/2,y+h/2)`。画面十字与串口 A/B/C 使用同一中心，编码为整数时仍按原协议四舍五入。每帧重新运行 YOLO，检测框移动时输出立即跟随当前框。

本帧三个检测工位满足原有基本排列关系时立即输出 state=0x83，A/B/C 为从左到右的 1/2/3 框中心。该状态表示三个工位已编号；主控按自身所需的稳定性和容差对位。相机观察方向与原 Rings 相同，须从赛场内侧观察。屏幕右上角显示 `STACK YOLO:n`，当前串口状态仍由 `TX:04 STATE:xx CENTERS:n/3` 显示。

定位目标为当前输出的 2 号中心；主控可由 B 计算 dx=B.x-640、dy=B.y-360。04 帧与 01 帧一样发送 A/B/C 坐标和 yaw，不增加 dx/dy 字段。屏幕每处理 3 帧刷新一次，串口每个处理帧发送。

检测不足或排列不符时发送当前候选及数量，未使用槽填 -32768，yaw 无效；当前帧没有检测框时 state=0。当前 YOLO 未检出的工位保持缺失。state=0x83 用于工位对位，不表示物料顶面中心或码垛动作已经就绪。最终码垛仍需物料实际位置和机械手标定。

工位选择和编号规则保持不变：重复框去重，优先选择满足排列关系的三个工位；排列未确认时选择评分最高的三个候选并从左到右发送。圆心精度取决于当前 YOLO 检测框，需按相机安装位置和现场图像验证。

### 3.2 `mode=0x02`：白盘定位，12 字节

| 字节偏移 | 长度 | 类型 | 内容 |
| ---: | ---: | --- | --- |
| 0 | 2 | 字节 | 帧头 `A5 5A` |
| 2 | 1 | `uint8` | `mode=02` |
| 3 | 1 | `uint8` | `state` |
| 4 | 2 | `int16` | `dx`，相对 (640,360) 的横向偏移 |
| 6 | 2 | `int16` | `dy`，相对 (640,360) 的纵向偏移 |
| 8 | 2 | `int16` | `yaw=32767`，始终无效 |
| 10 | 2 | `uint16` | CRC16，低字节在前 |

| `state` | 含义 | `dx/dy` | `yaw` |
| --- | --- | --- | --- |
| `0x00` | 当前帧没有白盘候选中心 | 均为 -32768，无效 | 无效 |
| `0x01` | 当前帧有候选中心，尚未稳定确认 | 候选圆心的临时偏移 | 无效 |
| `0x81` | 圆心已稳定确认 | 确认圆心的偏移 | 无效 |

最高位 `0x80` 表示白盘定位已确认。建议只有 `0x81` 才用于正式对位，`0x01` 可用于调试观察。白盘丢失时发送 `0x00`；之前显示过的位置不能当作当前帧的有效偏移。


### 物料完整结果：mode=03，38字节

每个处理帧只发送一帧完整物料结果。每个位置仅用color和flags各1字节，顺序为左上、右上、中间下。颜色与计数偏移保持4～10。

| 偏移 | 类型 | 字段 |
| ---: | --- | --- |
| 0～1 | 字节 | A5 5A |
| 2 | uint8 | mode=03 |
| 3 | uint8 | state：bit0～2表示三路已接受颜色，全已知时同时置bit7，得到0x87；bit3～6为0 |
| 4～5 | uint8×2 | 左上color、flags |
| 6～7 | uint8×2 | 右上color、flags |
| 8～9 | uint8×2 | 中间下color、flags |
| 10 | uint8 | confirmation_count |
| 11 | uint8 | phase：0建立参照、1正常观察、2冻结 |
| 12 | uint8 | kind：0周期结果、1冻结应答结果、2恢复应答结果 |
| 13 | uint8 | reference_ready：0参照未就绪、1参照已就绪 |
| 14～21 | uint64 | run_id：每次识别程序启动产生的非零随机运行标识 |
| 22～25 | uint32 | image_sequence：最近参与物料识别的解码图像序号 |
| 26～27 | uint16 | sample_age_ms：组帧时距该图像解码完成的毫秒数；65535尚无图像，其余饱和到65534 |
| 28～31 | uint32 | accepted_sequence：最近接受稳定组合对应的图像序号 |
| 32～35 | uint32 | accepted_age_ms：组帧时距最近接受组合的毫秒数；0xFFFFFFFF尚无事件，其余饱和 |
| 36～37 | uint16 | 小端CRC16，覆盖2～35共34字节 |

多字节字段小端。phase=0时reference_ready=0，phase=1时为1；冻结时保留冻结前参照就绪信息。参照状态与各位置本帧观测有效性分别判断。state=0x87不代表停稳或可以抓取。

| color | 含义 |
| ---: | --- |
| 0 | 未知 |
| 1 | 红 |
| 2 | 黄 |
| 3 | 蓝 |
| 4 | 绿 |
| 5 | 黑 |
| 6 | 浅蓝 |
| 7 | 空位／无物料，非颜色 |

1.0.40 检测并上报红、黄、蓝、绿、黑、浅蓝六种颜色，与 2027 年智能搬运赛项规则第 6 页一致。蓝3、黑5、浅蓝6可以同时出现在一帧中；三者分别投票与确认。编号7表示空位，不是白色物料；编号0表示未知，不能当成空位。38字节帧长度、CRC和控制指令沿用现有格式。

例如左上蓝、右上黑、中下浅蓝均为本帧有效观测时，偏移4/6/8分别为 `03 / 05 / 06`，偏移5/7/9的flags均为`01`，state为`87`。主控应将3和6映射到两个独立物料类别，5映射到黑色。

搬运任务码的第一、第三组使用上述物料颜色编号1～6，第二、第四组使用放置工位编号1～3。串口的mode与控制target另按各自字段解析；例如color=5表示黑色，target=05表示恢复识别。

颜色1～6与智能搬运任务码一致，蓝与浅蓝分别识别。空位可重复；非空位互异，冲突时整组不提交。flags：0未知、1本帧观测匹配已接受颜色、2沿用旧结果；未知必须color=flags=0。保留跨帧投票、置信度与连续确认，未知或未稳定时保留旧色，稳定空位替换旧色。不发送物料坐标。

#### 计数规则

启动物料程序计数归零，第一组完整稳定组合建立参照但不加一。接受新稳定组合时忽略当前空位；所有当前非空位相对参照均改变才加一。加一后保存完整三个位置的组合（包括空位）。全空不加一，也不替换计数参照；同色原位再现且中间没有新的计数事件不加一；重复组合不重复增加。未知0不能作为空位7。255后回绕到0。

单件示例：空/空/蓝（初始0）→蓝/空/空（1）→空/蓝/空（2）→空/空/蓝（3），可连续多圈。

#### 冻结与恢复

04/05只控制当前物料进程，不重启、不清零，重复控制幂等。成功输出为 **mode=11 ACK紧接一帧完整03结果**，kind分别为1／2；整个组合共用UART排他锁，普通结果不插入，短写重试也持锁。失败ACK没有对应控制结果。主控一次只保持一个待确认命令。

04实际冻结后才返回成功结果。主控核对冻结结果的run_id、accepted_sequence、计数和颜色与此前候选一致，随后执行动作。不一致、CRC错误、丢失、超时则作废动作。冻结已知位置flags=2，颜色、内部坐标、参照、计数、识别及事件序号保持，年龄增加，仍预览并发送周期03帧。

抓取结束、物料入车载槽且机械臂退出画面后发05。应用恢复后返回kind=2结果。清空投票及待确认缓存，保留计数和旧结果；phase=0等待完整稳定新观测，建立新参照后phase=1。这次建立参照不加一，重复05不重新建参照。恢复成功不代表参照已经就绪。

#### 时效与运行边界

sample_age_ms从解码完成起算，不含曝光到解码及组帧后的UART、USB转换和接收队列延迟。接收、解码、接受组合时刻不同；没有曝光时间或两端时钟同步，需实测缺失延迟与队列上界才能确定过期阈值。

run_id改变时清除旧候选，等待新参照；同run_id内255→0为正常计数回绕。图像序号按模2^32回绕。积压时排空队列，仅使用最新完整结果；按(run_id,accepted_sequence,计数)去重，不能重放多个计数增量为连续动作。参照未就绪、冻结、机械臂忙碌时不形成新抓取动作。

计数不是停盘或抓取成功次数，冻结只暂停识别更新，不控制转盘。抓取点容差、静止窗口、停留时间和机械臂耗时仍需标定及实物验证。

完整冻结结果示例（红／蓝／绿均held、计数5、参照就绪、run_id=123、图像序号10、图像年龄4ms、接受序号8、事件年龄50ms）：

`A5 5A 03 87 01 02 03 02 04 02 05 02 01 01 7B 00 00 00 00 00 00 00 0A 00 00 00 04 00 08 00 00 00 32 00 00 00 9C 2C`


## CRC

所有帧使用CRC16-CCITT-FALSE：多项式0x1021、初值0xFFFF、不反射、xorout=0；覆盖mode到最后载荷，不含帧头和CRC，CRC小端。测试串123456789结果0x29B1。

## 上位机解析参考

```python
import binascii
import struct

HEADER = b"\xA5\x5A"
FRAME_SIZES = {0x01: 20, 0x02: 12, 0x03: 38, 0x04: 20, 0x05: 14, 0x06: 14, 0x11: 7}
COLOR_NAMES = {0: "unknown", 1: "red", 2: "yellow", 3: "blue", 4: "green", 5: "black", 6: "light_blue", 7: "empty"}
INVALID_COORDINATE = -32768
INVALID_YAW = 32767


def decode_frame(frame: bytes) -> dict:
    if len(frame) < 4 or frame[:2] != HEADER:
        raise ValueError("bad frame header or length")
    mode, state = frame[2:4]
    if mode not in FRAME_SIZES or len(frame) != FRAME_SIZES[mode]:
        raise ValueError("unsupported mode or length")
    received_crc = struct.unpack_from("<H", frame, len(frame) - 2)[0]
    if received_crc != binascii.crc_hqx(frame[2:-2], 0xFFFF):
        raise ValueError("bad CRC")

    if mode == 0x11:
        if frame[4] not in (0, 1, 2, 3):
            raise ValueError("bad acknowledgment status")
        return {"mode": mode, "target": state, "status": frame[4]}

    if mode == 0x03:
        materials = []
        valid_mask = 0
        colors = set()
        positions = ("left_top", "right_top", "bottom_center")
        for slot in range(3):
            color, flags = struct.unpack_from("<BB", frame, 4 + slot * 2)
            if color not in COLOR_NAMES:
                raise ValueError("unsupported material color")
            if color == 0:
                if flags != 0:
                    raise ValueError("invalid unknown material")
            else:
                if flags not in (1, 2):
                    raise ValueError("invalid known material")
                if color != 7 and color in colors:
                    raise ValueError("duplicate material colors")
                colors.add(color)
                valid_mask |= 1 << slot
            materials.append({
                "position": positions[slot],
                "color_id": color,
                "color": COLOR_NAMES[color],
                "fresh": flags == 1,
                "held": flags == 2,
            })
        expected_state = valid_mask | (0x80 if valid_mask == 7 else 0)
        if state != expected_state:
            raise ValueError("invalid material state")
        phase, kind, ready = frame[11:14]
        if phase not in (0, 1, 2) or kind not in (0, 1, 2) or ready not in (0, 1):
            raise ValueError("bad material metadata")
        if (phase == 0 and ready) or (phase == 1 and not ready):
            raise ValueError("bad reference readiness")
        if (kind == 1 and phase != 2) or (kind == 2 and phase == 2):
            raise ValueError("bad control result")
        if ready and valid_mask != 7:
            raise ValueError("ready without complete colors")
        if phase == 2 and any(item["fresh"] for item in materials):
            raise ValueError("fresh observation while frozen")
        run_id, image_sequence, sample_age, accepted_sequence, accepted_age = struct.unpack_from("<QIHII", frame, 14)
        if not run_id:
            raise ValueError("zero run ID")
        return {
            "mode": mode,
            "state": state,
            "all_known": valid_mask == 7,
            "valid_mask": valid_mask,
            "materials": materials,
            "confirmation_count": frame[10],
            "phase": phase, "kind": kind, "reference_ready": bool(ready),
            "run_id": run_id, "image_sequence": image_sequence,
            "accepted_sequence": accepted_sequence,
            "sample_age_ms": None if sample_age == 65535 else sample_age,
            "accepted_age_ms": None if accepted_age == 0xFFFFFFFF else accepted_age,
        }

    if mode == 0x06:
        if state not in (0x00, 0x01, 0x81):
            raise ValueError("unsupported edge state")
        offset, turn, x, y = struct.unpack_from("<4h", frame, 4)
        valid = state == 0x81
        seen = bool(state & 1)
        if valid and (offset == INVALID_COORDINATE or turn == INVALID_YAW or abs(turn) > 9000):
            raise ValueError("invalid edge measurement")
        if not valid and (offset, turn) != (INVALID_COORDINATE, INVALID_YAW):
            raise ValueError("unexpected edge measurement")
        if seen and not (0 <= x < 1280 and 0 <= y < 720):
            raise ValueError("invalid edge observation point")
        if not seen and (x, y) != (INVALID_COORDINATE, INVALID_COORDINATE):
            raise ValueError("unexpected edge observation")
        return {"mode": mode, "state": state, "edge_seen": seen,
                "measurement_valid": valid,
                "normal_offset_px": offset if valid else None,
                "image_angle_deg": turn / 100.0 if valid else None,
                "edge_x": x if seen else None, "edge_y": y if seen else None}

    if mode == 0x05:
        if state not in (0x00, 0x81):
            raise ValueError("unsupported home state")
        x, y, dx, dy = struct.unpack_from("<4h", frame, 4)
        valid = state == 0x81
        if valid and (not (0 <= x < 1280 and 0 <= y < 720) or dx != x - 640 or dy != y - 360):
            raise ValueError("invalid home coordinates")
        if not valid and (x, y, dx, dy) != (INVALID_COORDINATE,) * 4:
            raise ValueError("unexpected home coordinates")
        return {"mode": mode, "state": state, "confirmed": valid,
                "x": x if valid else None, "y": y if valid else None,
                "dx": dx if valid else None, "dy": dy if valid else None}

    if mode in (0x01, 0x04):
        if state not in (0x00, 0x01, 0x02, 0x03, 0x83):
            raise ValueError("unsupported ring state")
        coordinates = struct.unpack_from("<6h", frame, 4)
        raw_yaw = struct.unpack_from("<h", frame, 16)[0]
        count = state & 0x7F
        points = []
        for slot in range(3):
            x, y = coordinates[2 * slot:2 * slot + 2]
            if slot < count:
                if x == INVALID_COORDINATE or y == INVALID_COORDINATE:
                    raise ValueError("missing measured center")
                points.append((x, y))
            elif (x, y) != (INVALID_COORDINATE, INVALID_COORDINATE):
                raise ValueError("unexpected center in unused slot")
        confirmed = state == 0x83
        if (confirmed and raw_yaw == INVALID_YAW) or \
           (not confirmed and raw_yaw != INVALID_YAW):
            raise ValueError("invalid ring yaw")
        return {
            "mode": mode,
            "state": state,
            "confirmed": confirmed,
            "ring_count": count,
            "points": points,
            "yaw_degrees": raw_yaw / 100 if confirmed else None,
        }

    if state not in (0x00, 0x01, 0x81):
        raise ValueError("unsupported disk state")
    dx, dy, raw_yaw = struct.unpack_from("<3h", frame, 4)
    has_point = state != 0x00
    if has_point and (dx == INVALID_COORDINATE or dy == INVALID_COORDINATE):
        raise ValueError("missing disk point")
    if not has_point and (dx, dy) != (INVALID_COORDINATE, INVALID_COORDINATE):
        raise ValueError("unexpected disk point")
    if raw_yaw != INVALID_YAW:
        raise ValueError("unexpected disk yaw")
    return {
        "mode": mode,
        "state": state,
        "confirmed": state == 0x81,
        "dx": dx if has_point else None,
        "dy": dy if has_point else None,
        "yaw_degrees": None,
    }


def frozen_matches_candidate(candidate, frozen):
    # Identity check only; position calibration and freshness remain separate.
    if candidate.get("mode") != 3 or frozen.get("mode") != 3:
        return False
    if candidate.get("phase") != 1 or frozen.get("phase") != 2 or frozen.get("kind") != 1:
        return False
    if not candidate.get("reference_ready") or not frozen.get("reference_ready"):
        return False
    if any(candidate.get(key) != frozen.get(key)
           for key in ("run_id", "accepted_sequence", "confirmation_count")):
        return False
    return [item["color_id"] for item in candidate["materials"]] == \
           [item["color_id"] for item in frozen["materials"]]


def take_frames(buffer: bytearray):
    """持续追加串口收到的字节到 buffer；返回本次解析出的帧。"""
    decoded = []
    while True:
        start = buffer.find(HEADER)
        if start < 0:
            # 留下末尾 A5，与下一次收到的 5A 拼接。
            if buffer[-1:] == b"\xA5":
                del buffer[:-1]
            else:
                buffer.clear()
            break
        if start:
            del buffer[:start]
        if len(buffer) < 3:
            break
        size = FRAME_SIZES.get(buffer[2])
        if size is None:
            del buffer[0]
            continue
        if len(buffer) < size:
            break
        try:
            decoded.append(decode_frame(bytes(buffer[:size])))
        except ValueError:
            del buffer[0]
        else:
            del buffer[:size]
    return decoded
```



## 更新与部署

物料mode=03固定38字节，颜色记录和计数保持偏移4～10，CRC位于36～37，覆盖2～35。设备与主控应使用本文的长度表和解码器，旧13字节物料解析器不能直接使用。

车载完整运行目录为 `maixcam2_dual_launcher/`。修改C++后重新构建，再从项目根目录执行 `powershell -ExecutionPolicy Bypass -File .\tools\prepare_maixvision.ps1` 同步可执行文件和运行库；在MaixVision中打开并上传整个dual文件夹，保持两个模块的目录结构。

队友实际AG32解析器不在本仓库，需同步更新。软件验证和实物待验证项见 [修复与联调清单](GRASP_PROTOCOL_REVIEW.md)。


STACK 直接以当前帧 YOLO 框中心定位，根据当前工位排列编号，输出字段和串口频率保持不变；屏幕仍每处理 3 帧刷新一次。

## HOME 回家角点校准（当前算法1.0.33）

触屏第4个按钮HOME，或发送mode=10、target=07进入，结果使用mode=05。固定目标为蓝色启停区两条相邻蓝色／浅色地面边界的交点（参考照片1左上角、照片2右上角）。红线无需进入画面；可见红边不满足浅色地面检查，因此被排除。无需完整蓝色方块或四个角。

首次或丢失后，将原图1280×720缩小到320×180做蓝色RGB分割；找到后优先在上一帧角点附近约288×288的原图区域中重新检测当前帧，局部区域最长边缩小到160。局部失败时在同一帧回到全图搜索。合并纹理和模糊造成的短折线，检查局部凸角、直线及内蓝外浅的颜色差异；两条原图窄条各最多28次明暗边缘采样，拟合直线求交。

上一帧位置只用于选择搜索区域，输出坐标仍来自当前帧测量。当前帧合格立即输出，不等待历史积累、不用旧点填补丢失，不加时间平滑延迟。相机只取最新解码帧；串口每个处理帧发送，屏幕使用640×360预览、每3帧刷新，串口坐标仍为1280×720原图坐标。无新相机帧时每约100ms发未找到帧。长按OK返回菜单。

目标角必须实际入画，两条真实边需有足够的可见长度供直线检查和拟合，外侧浅色背景也需可见；所需原图长度随全图或局部搜索的缩放比例而变化。只出现蓝色块的一部分而角点仍在画面外、仅一条边、被遮挡，或搜索区域内有多个同样符合条件的角，都发未找到；图像裁切产生的边不作为场地边。如果多个场地角具有相同的局部外观，局部图像无法判断物理身份，须让进场方向或可见场地标记消除歧义。

HOME不加载YOLO，不执行白盘、圆环或物料检测。沿用现有1280×720、请求30FPS的USB相机采集；实际处理帧率受相机、MJPEG解码、显示与设备性能影响。HOME perf日志每约3秒记录process_fps、cv_ms、process_ms、age_ms、skipped，以及mask_ms、candidate_ms、refine_ms、display_ms、wait_ms、capture_fps、decode_ms、decode_failures、valid_frames和local_frames；cv_ms仅为角点检测耗时，不能换算为整机帧率。

主控启动HOME的完整命令为 `A5 5A 10 07 9B 6E`。收到mode=11、target=07、status=0后，继续等待mode=05结果；成功应答只表示已调度启动。

### HOME结果帧：mode=0x05，14字节

| 偏移 | 类型 | 含义 |
| ---: | --- | --- |
| 0～1 | 字节 | A5 5A |
| 2 | uint8 | 05 |
| 3 | uint8 | 00=本帧未找到；81=本帧几何及颜色检查通过 |
| 4～5 | int16 | 原图x，向右为正 |
| 6～7 | int16 | 原图y，向下为正 |
| 8～9 | int16 | dx=x−640 |
| 10～11 | int16 | dy=y−360 |
| 12～13 | uint16 | CRC16-CCITT-FALSE，初值FFFF，覆盖2～11，小端 |

四个int16均小端；未找到时全部为−32768（00 80）。81表示本帧角点有效，不表示机器人已归位或静止。主控按mode选择长度，使用x/y或dx/dy驱动对位，并在未找到或接收超时后撤销旧坐标。dx/dy是相对图像中心的像素偏差；实际归位参考位置应由机械安装与主控标定确定。
