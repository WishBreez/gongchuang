#ifndef SENSOR_M1_H
#define SENSOR_M1_H

#include "foc_utils.h"

extern long  cpr_m1;
extern float full_rotation_offset_m1;
extern long  angle_data_prev_m1;
extern float angle_prev_m1;
extern unsigned long velocity_calc_timestamp_m1;

void MagneticSensor_Init_M1(void);
float getAngle_M1(void);
float getVelocity_M1(void);

#endif
