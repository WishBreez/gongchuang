# STM32F103 双电机与滑环安全测试工程

这是从 `sunwanxu/STM32_BLDC_FOC` 的双电机 Keil 工程派生出的首次通电测试版本。

## 测试目标

- 确认水平轴 M0 的 AS5600、驱动板和 2804 电机工作正常。
- 确认俯仰轴 M1 的 3 路电机相线和 4 路 AS5600 线路能经过水平滑环正常工作。
- 任一 AS5600 不在线时保持两个驱动板禁用。
- 校准成功后，两个电机仅在当前位置与 `+20°` 之间缓慢摆动。

## 硬件映射

### M0 水平轴（不经过滑环）

| STM32F103 | SimpleFOCMini / AS5600 |
|---|---|
| PA0 | M0 驱动 IN1 |
| PA1 | M0 驱动 IN2 |
| PA2 | M0 驱动 IN3 |
| PA3 | M0 驱动 EN |
| PB6 | M0 AS5600 SCL |
| PB7 | M0 AS5600 SDA |

### M1 俯仰轴（功率输出和编码器经过水平滑环）

| STM32F103 | 固定端 | 滑环 | 旋转端 |
|---|---|---|---|
| PA6 | M1 驱动 IN1 | 不经过滑环 | - |
| PA7 | M1 驱动 IN2 | 不经过滑环 | - |
| PB0 | M1 驱动 IN3 | 不经过滑环 | - |
| PB1 | M1 驱动 EN | 不经过滑环 | - |
| - | M1 驱动 M1 | 通道1 | 俯仰电机相线1 |
| - | M1 驱动 M2 | 通道2 | 俯仰电机相线2 |
| - | M1 驱动 M3 | 通道3 | 俯仰电机相线3 |
| 3.3V | STM32 3.3V | 通道4 | M1 AS5600 VCC |
| GND | 公共地 | 通道5 | M1 AS5600 GND |
| PB10 | I2C2 SCL | 通道6 | M1 AS5600 SCL |
| PB11 | I2C2 SDA | 通道7 | M1 AS5600 SDA |

滑环颜色可以自定义，只需用万用表确认固定端与旋转端通道一一对应。第8路不用时两端分别绝缘。

## 编译与烧录

1. 用 Keil MDK-ARM V5 打开 `MDK-ARM/BLDC_DUAL_TEST.uvprojx`。
2. 选择 `BLDC_DUAL_TEST` target。
3. 点击 Rebuild。
4. 用 ST-Link 通过 PA13/PA14 烧录。
5. 串口连接 PA9(TX)、PA10(RX)、GND，设置为 `115200 8N1`。

## 上电行为

1. 两块驱动板最初保持禁用。
2. 程序检查 I2C1 和 I2C2 上地址 `0x36` 的 AS5600。
3. 任一传感器失败：串口显示 `FAIL`，电机不会使能。
4. 两个传感器均正常：驱动仍保持禁用，串口显示 `READY`。
5. 确认机构周围安全并接通10.5V后，发送 `G`，程序依次低功率校准 M0、M1。
6. 校准成功：两个轴在 0° 和 +20° 之间慢速摆动，串口每 500ms 输出状态。

## 串口命令

不需要回车，发送单个字符即可：

| 命令 | 功能 |
|---|---|
| `H` | 显示帮助 |
| `S` | 立即打印两个 AS5600 与电机状态 |
| `X` | 急停并禁用两块驱动板 |
| `G` | 首次启动校准；已校准时恢复20°测试 |

## 预期串口输出

```text
Checking AS5600 sensors before enabling motors...
M0 sensor:OK raw=... | M1 sensor:OK raw=...
READY: drivers are disabled. Apply 10.5V, clear the mechanism, then send G.
Calibrating M0. Keep the mechanism clear.
Calibrating M1 through the slip ring.
PASS: calibration complete. Starting a 20-degree test.
M0:OK raw=... angle=...deg | M1:OK raw=... angle=...deg | run=1
```

如果 M1 显示 `FAIL`，优先检查滑环的 3.3V、GND、SCL、SDA 四路；如果 M1 传感器正常但校准失败，检查滑环中的三路电机相线。

## 安全限制

- 测试按实际 10.5V 电源配置，使用2.5V软件输出上限和2.0V校准电压。
- `WX6.5-8PS` 每路额定约1A；若滑环发热，立即断电。
- 首次测试时拆除负载，确保两个轴周围没有障碍物。
- AS5600 使用3.3V，禁止接12V。
