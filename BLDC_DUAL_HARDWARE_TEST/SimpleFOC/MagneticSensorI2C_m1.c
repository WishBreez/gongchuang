#include "MagneticSensorI2C_m1.h"

extern I2C_HandleTypeDef hi2c2;

unsigned short I2C_getRawCount_M1(I2C_TypeDef* I2Cx)
{
    uint8_t data[2] = {0};
    HAL_StatusTypeDef status;

    status = HAL_I2C_Mem_Read(&hi2c2, (AS5600_Address << 1), RAW_Angle_Hi, I2C_MEMADD_SIZE_8BIT, data, 2, 10);
    if (status != HAL_OK)
    {
        return 0;
    }

    uint16_t raw_angle = (data[0] << 8) | data[1];
    return raw_angle;
}
