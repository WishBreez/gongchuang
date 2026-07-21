#include "main.h"
#include "MagneticSensorI2C_m1.h"

long  cpr_m1;
float full_rotation_offset_m1;
long  angle_data_prev_m1;
float angle_prev_m1;
unsigned long velocity_calc_timestamp_m1;

void MagneticSensor_Init_M1(void)
{
#if M1_AS5600
    cpr_m1 = AS5600_CPR;
    printf("AS5600 M1\r\n");
#endif

    delay_ms(10);
    angle_data_prev_m1 = I2C_getRawCount_M1(I2C2);
    full_rotation_offset_m1 = 0;
    velocity_calc_timestamp_m1 = 0;
    delay_ms(5);
    angle_prev_m1 = getAngle_M1();
}

float getAngle_M1(void)
{
    long angle_data, d_angle;

    angle_data = I2C_getRawCount_M1(I2C2);

    d_angle = angle_data - angle_data_prev_m1;
    if(fabs(d_angle) > (0.8 * cpr_m1))
        full_rotation_offset_m1 += (d_angle > 0) ? -_2PI : _2PI;
    angle_data_prev_m1 = angle_data;

    if(full_rotation_offset_m1 >= (_2PI * 1000))
    {
        full_rotation_offset_m1 = 0;
        angle_prev_m1 = angle_prev_m1 - _2PI * 1000;
    }
    if(full_rotation_offset_m1 <= (-_2PI * 1000))
    {
        full_rotation_offset_m1 = 0;
        angle_prev_m1 = angle_prev_m1 + _2PI * 1000;
    }

    return (full_rotation_offset_m1 + ((float)angle_data / cpr_m1) * _2PI);
}

float getVelocity_M1(void)
{
    unsigned long now_us;
    float Ts, angle_now, vel;

    now_us = SysTick->VAL;
    if(now_us < velocity_calc_timestamp_m1)
        Ts = (float)(velocity_calc_timestamp_m1 - now_us) / 9 * 1e-6;
    else
        Ts = (float)(0xFFFFFF - now_us + velocity_calc_timestamp_m1) / 9 * 1e-6;
    if(Ts == 0 || Ts > 0.5) Ts = 1e-3;

    angle_now = getAngle_M1();
    vel = (angle_now - angle_prev_m1) / Ts;

    angle_prev_m1 = angle_now;
    velocity_calc_timestamp_m1 = now_us;
    return vel;
}
