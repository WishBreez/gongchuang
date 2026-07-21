#ifndef __MAIN_H
#define __MAIN_H

#ifdef __cplusplus
extern "C" {
#endif

#include "stm32f1xx_hal.h"

/* USER CODE BEGIN Includes */
#include "my_uart.h"
#include "sys.h"
#include <stdlib.h>
#include <string.h>

/* M0 FOC */
#include "MagneticSensorI2C.h"
#include "MagneticSensorSPI.h"
#include "Sensor.h"
#include "foc_utils.h"
#include "FOCMotor.h"
#include "BLDCmotor.h"
#include "lowpass_filter.h"
#include "pid.h"
#include "InlineCurrentSense.h"
#include "CurrentSense.h"

/* M1 FOC */
#include "MagneticSensorI2C_m1.h"
#include "Sensor_m1.h"
#include "FOCMotor_m1.h"
#include "BLDCMotor_m1.h"
#include "lowpass_filter_m1.h"
#include "pid_m1.h"
/* USER CODE END Includes */

/* USER CODE BEGIN ET */
/* USER CODE END ET */

/* USER CODE BEGIN EC */
/* USER CODE END EC */

/* USER CODE BEGIN EM */
/* USER CODE END EM */

void Error_Handler(void);

/* USER CODE BEGIN EFP */
/* USER CODE END EFP */

/* Private defines -----------------------------------------------------------*/
#define M0_0_Pin GPIO_PIN_0
#define M0_0_GPIO_Port GPIOA
#define M0_1_Pin GPIO_PIN_1
#define M0_1_GPIO_Port GPIOA
#define M0_2_Pin GPIO_PIN_2
#define M0_2_GPIO_Port GPIOA
#define DRV_EN_Pin GPIO_PIN_3
#define DRV_EN_GPIO_Port GPIOA
#define M1_EN_Pin GPIO_PIN_1
#define M1_EN_GPIO_Port GPIOB
#define K2_Pin GPIO_PIN_15
#define K2_GPIO_Port GPIOA
#define K1_Pin GPIO_PIN_3
#define K1_GPIO_Port GPIOB
#define M0_SCL_Pin GPIO_PIN_6
#define M0_SCL_GPIO_Port GPIOB
#define M0_SDA_Pin GPIO_PIN_7
#define M0_SDA_GPIO_Port GPIOB

/* USER CODE BEGIN Private defines */
#define PWM_Period  1440

/* M0 enable */
#define M_Enable   HAL_GPIO_WritePin(DRV_EN_GPIO_Port, DRV_EN_Pin, GPIO_PIN_SET)
#define M_Disable  HAL_GPIO_WritePin(DRV_EN_GPIO_Port, DRV_EN_Pin, GPIO_PIN_RESET)

/* M1 enable */
#define M1_Enable  HAL_GPIO_WritePin(M1_EN_GPIO_Port, M1_EN_Pin, GPIO_PIN_SET)
#define M1_Disable HAL_GPIO_WritePin(M1_EN_GPIO_Port, M1_EN_Pin, GPIO_PIN_RESET)

#define M1_AS5600    1
#define M1_AS5047P   0
#define M1_TLE5012B  0
#define M1_MA730     0

/* LED (PB8/PB9) */
#define LED0_Pin         GPIO_PIN_8
#define LED0_GPIO_Port   GPIOB
#define LED1_Pin         GPIO_PIN_9
#define LED1_GPIO_Port   GPIOB
/* USER CODE END Private defines */

#ifdef __cplusplus
}
#endif

#endif /* __MAIN_H */
