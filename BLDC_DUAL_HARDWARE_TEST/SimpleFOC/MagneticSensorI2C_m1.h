#ifndef MAGNETICSENSORI2C_M1_H
#define MAGNETICSENSORI2C_M1_H

#include "stm32f1xx_hal.h"

#define AS5600_Address 0x36
#define RAW_Angle_Hi   0x0C
#define AS5600_CPR     4096

unsigned short I2C_getRawCount_M1(I2C_TypeDef* I2Cx);

#endif
