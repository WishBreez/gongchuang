#include "main.h"
#include "i2c.h"
#include "tim.h"
#include "usart.h"
#include "gpio.h"

/*
 * Safe dual-motor hardware test for STM32F103C8T6.
 *
 * M0 (pan):  TIM2 PA0/PA1/PA2, enable PA3, AS5600 on I2C1 PB6/PB7.
 * M1 (tilt): TIM3 PA6/PA7/PB0, enable PB1, AS5600 on I2C2 PB10/PB11.
 * USART1:    PA9 TX, PA10 RX, 115200 8N1.
 *
 * The M1 motor phases and M1 AS5600 normally pass through the pan slip ring.
 * The test moves both axes only 20 degrees and uses a 2.5 V output limit.
 */

#define AS5600_HAL_ADDRESS       (0x36U << 1)
#define FIRMWARE_VERSION          "DIAG-20260718-V2"
#define TEST_ANGLE_RAD           0.349066f   /* 20 degrees */
#define TEST_SPEED_RAD_S         0.50f
#define TEST_HALF_PERIOD_US      3000000L
#define STATUS_PERIOD_US         500000L
#define SENSOR_CHECK_PERIOD_US   50000L

float target;
float target_m1;

static float home_angle;
static float home_angle_m1;
static long status_counter;
static long sensor_check_counter;
static long swing_counter;
static uint8_t swing_high;
static uint8_t test_running;
static uint8_t initialized;
static volatile uint8_t start_requested;

static uint8_t uart_rx_byte;
static volatile uint8_t command_pending;

void SystemClock_Config(void);

static uint8_t sensor_ready(I2C_HandleTypeDef *hi2c)
{
    return HAL_I2C_IsDeviceReady(hi2c, AS5600_HAL_ADDRESS, 2, 20) == HAL_OK;
}

static void print_help(void)
{
    printf("\r\nDual BLDC hardware test %s\r\n", FIRMWARE_VERSION);
    printf("H - help\r\n");
    printf("S - print sensor and test status\r\n");
    printf("X - emergency stop, disable both drivers\r\n");
    printf("G - enable both drivers and resume 20-degree test\r\n\r\n");
}

static void print_status(void)
{
    uint8_t m0_ok = sensor_ready(&hi2c1);
    uint8_t m1_ok = sensor_ready(&hi2c2);
    uint16_t m0_raw = m0_ok ? I2C_getRawCount(I2C1) : 0;
    uint16_t m1_raw = m1_ok ? I2C_getRawCount_M1(I2C2) : 0;

    if(initialized)
    {
        float m0_degrees = m0_ok ? (shaftAngle() - home_angle) * 57.2958f : 0.0f;
        float m1_degrees = m1_ok ? (shaftAngle_M1() - home_angle_m1) * 57.2958f : 0.0f;

        printf("M0:%s raw=%u a=%.1f t=%.1f uq=%.2f | M1:%s raw=%u a=%.1f t=%.1f uq=%.2f | run=%u\r\n",
               m0_ok ? "OK" : "FAIL",
               m0_raw,
               m0_degrees,
               (target - home_angle) * 57.2958f,
               voltage.q,
               m1_ok ? "OK" : "FAIL",
               m1_raw,
               m1_degrees,
               (target_m1 - home_angle_m1) * 57.2958f,
               voltage_m1.q,
               test_running);
    }
    else
    {
        printf("M0 sensor:%s raw=%u | M1 sensor:%s raw=%u\r\n",
               m0_ok ? "OK" : "FAIL", m0_raw,
               m1_ok ? "OK" : "FAIL", m1_raw);
    }
}

void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart)
{
    if(huart->Instance == USART1)
    {
        if((uart_rx_byte != '\r') && (uart_rx_byte != '\n'))
            command_pending = uart_rx_byte;

        HAL_UART_Receive_IT(&huart1, &uart_rx_byte, 1);
    }
}

static void process_command(void)
{
    uint8_t command = command_pending;
    command_pending = 0;

    if((command >= 'a') && (command <= 'z'))
        command = (uint8_t)(command - 'a' + 'A');

    switch(command)
    {
        case 'H':
            print_help();
            break;

        case 'S':
            print_status();
            break;

        case 'X':
            test_running = 0;
            if(initialized)
            {
                setPhaseVoltage(0, 0, 0);
                setPhaseVoltage_M1(0, 0, 0);
            }
            M_Disable;
            M1_Disable;
            printf("STOP: both drivers disabled\r\n");
            break;

        case 'G':
            if(!initialized)
            {
                if(sensor_ready(&hi2c1) && sensor_ready(&hi2c2))
                {
                    start_requested = 1;
                    printf("START: calibration requested\r\n");
                }
                else
                {
                    printf("REFUSED: both AS5600 sensors must report OK\r\n");
                }
            }
            else if(sensor_ready(&hi2c1) && sensor_ready(&hi2c2))
            {
                target = shaftAngle();
                target_m1 = shaftAngle_M1();
                swing_counter = 0;
                swing_high = 0;
                M_Enable;
                M1_Enable;
                test_running = 1;
                printf("GO: 20-degree test resumed\r\n");
            }
            else
            {
                printf("REFUSED: sensor missing or calibration not complete\r\n");
            }
            break;

        default:
            if(command != 0)
                printf("Unknown command. Send H for help.\r\n");
            break;
    }
}

static uint8_t hardware_test_init(void)
{
    HAL_TIM_PWM_Start(&htim2, TIM_CHANNEL_1);
    HAL_TIM_PWM_Start(&htim2, TIM_CHANNEL_2);
    HAL_TIM_PWM_Start(&htim2, TIM_CHANNEL_3);
    HAL_TIM_PWM_Start(&htim3, TIM_CHANNEL_1);
    HAL_TIM_PWM_Start(&htim3, TIM_CHANNEL_2);
    HAL_TIM_PWM_Start(&htim3, TIM_CHANNEL_3);

    M_Disable;
    M1_Disable;
    HAL_UART_Receive_IT(&huart1, &uart_rx_byte, 1);

    printf("\r\nFirmware: %s\r\n", FIRMWARE_VERSION);
    printf("Checking AS5600 sensors before enabling motors...\r\n");
    print_status();

    if(!sensor_ready(&hi2c1) || !sensor_ready(&hi2c2))
    {
        printf("ERROR: both AS5600 sensors must report OK. Motors stay disabled.\r\n");
        return 0;
    }

    torque_controller = Type_voltage;
    controller = Type_angle;
    target = 0;
    MagneticSensor_Init();
    LPF_init();
    PID_init();
    pole_pairs = 7;
    voltage_limit = 2.5f;
    velocity_limit = 1.0f;
    PID_velocity.P = 0.15f;
    PID_velocity.I = 0.30f;
    PID_velocity.D = 0;
    PID_velocity.output_ramp = 0;
    P_angle.P = 12.0f;
    P_angle.I = 0;
    P_angle.D = 0;
    LPF_velocity.Tf = 0.005f;

    torque_controller_m1 = Type_voltage;
    controller_m1 = Type_angle;
    target_m1 = 0;
    MagneticSensor_Init_M1();
    LPF_init_M1();
    PID_init_M1();
    pole_pairs_m1 = 7;
    voltage_limit_m1 = 2.5f;
    velocity_limit_m1 = 1.0f;
    PID_velocity_m1.P = 0.15f;
    PID_velocity_m1.I = 0.30f;
    PID_velocity_m1.D = 0;
    PID_velocity_m1.output_ramp = 0;
    P_angle_m1.P = 12.0f;
    P_angle_m1.I = 0;
    P_angle_m1.D = 0;
    LPF_velocity_m1.Tf = 0.005f;

    voltage_power_supply = 10.5f;
    voltage_sensor_align = 2.0f;

    printf("READY: drivers are disabled. Apply 10.5V, clear the mechanism, then send G.\r\n");
    print_help();
    while(!start_requested)
    {
        process_command();
        HAL_Delay(10);
    }

    if(!sensor_ready(&hi2c1) || !sensor_ready(&hi2c2))
    {
        printf("ERROR: sensor communication was lost before calibration.\r\n");
        return 0;
    }

    printf("Calibrating M0. Keep the mechanism clear.\r\n");
    Motor_init();
    Motor_initFOC(0, UNKNOWN);
    if(sensor_direction == UNKNOWN)
    {
        M_Disable;
        M1_Disable;
        printf("ERROR: M0 calibration failed.\r\n");
        return 0;
    }
    home_angle = shaftAngle();
    target = home_angle;

    printf("Calibrating M1 through the slip ring.\r\n");
    Motor_init_M1();
    Motor_initFOC_M1(0, UNKNOWN);
    if(sensor_direction_m1 == UNKNOWN)
    {
        M_Disable;
        M1_Disable;
        printf("ERROR: M1 calibration failed. Check all seven slip-ring channels.\r\n");
        return 0;
    }
    home_angle_m1 = shaftAngle_M1();
    target_m1 = home_angle_m1;

    initialized = 1;
    test_running = 1;
    systick_CountMode();
    printf("PASS: calibration complete. Starting a 20-degree test.\r\n");
    print_help();
    return 1;
}

int main(void)
{
    HAL_Init();
    SystemClock_Config();

    MX_GPIO_Init();
    MX_I2C1_Init();
    MX_I2C2_Init();
    MX_TIM2_Init();
    MX_TIM3_Init();
    MX_USART1_UART_Init();

    if(!hardware_test_init())
    {
        while(1)
        {
            process_command();
            print_status();
            HAL_Delay(1000);
        }
    }

    while(1)
    {
        long dt = timecount();
        status_counter += dt;
        sensor_check_counter += dt;
        swing_counter += dt;

        process_command();

        if(sensor_check_counter >= SENSOR_CHECK_PERIOD_US)
        {
            sensor_check_counter = 0;

            if(!sensor_ready(&hi2c1) || !sensor_ready(&hi2c2))
            {
                test_running = 0;
                setPhaseVoltage(0, 0, 0);
                setPhaseVoltage_M1(0, 0, 0);
                M_Disable;
                M1_Disable;
                printf("FAULT: AS5600 communication lost. Drivers disabled.\r\n");
            }
        }

        if(status_counter >= STATUS_PERIOD_US)
        {
            status_counter = 0;
            print_status();
        }

        if(test_running)
        {
            float goal0;
            float goal1;
            float ramp;

            if(swing_counter >= TEST_HALF_PERIOD_US)
            {
                swing_counter = 0;
                swing_high = !swing_high;
            }

            goal0 = swing_high ? home_angle + TEST_ANGLE_RAD : home_angle;
            goal1 = swing_high ? home_angle_m1 + TEST_ANGLE_RAD : home_angle_m1;
            ramp = TEST_SPEED_RAD_S * (float)dt * 1e-6f;

            if(target < goal0)
                target = (target + ramp > goal0) ? goal0 : target + ramp;
            else if(target > goal0)
                target = (target - ramp < goal0) ? goal0 : target - ramp;

            if(target_m1 < goal1)
                target_m1 = (target_m1 + ramp > goal1) ? goal1 : target_m1 + ramp;
            else if(target_m1 > goal1)
                target_m1 = (target_m1 - ramp < goal1) ? goal1 : target_m1 - ramp;

            move(target);
            loopFOC();
            move_M1(target_m1);
            loopFOC_M1();
        }
    }
}

void SystemClock_Config(void)
{
    RCC_OscInitTypeDef RCC_OscInitStruct = {0};
    RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

    RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSE;
    RCC_OscInitStruct.HSEState = RCC_HSE_ON;
    RCC_OscInitStruct.HSEPredivValue = RCC_HSE_PREDIV_DIV1;
    RCC_OscInitStruct.HSIState = RCC_HSI_ON;
    RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
    RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSE;
    RCC_OscInitStruct.PLL.PLLMUL = RCC_PLL_MUL9;
    if(HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
        Error_Handler();

    RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK |
                                  RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2;
    RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
    RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
    RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV2;
    RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;
    if(HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_2) != HAL_OK)
        Error_Handler();
}

void Error_Handler(void)
{
    M_Disable;
    M1_Disable;
    __disable_irq();
    while(1) {}
}

#ifdef USE_FULL_ASSERT
void assert_failed(uint8_t *file, uint32_t line)
{
    (void)file;
    (void)line;
}
#endif
