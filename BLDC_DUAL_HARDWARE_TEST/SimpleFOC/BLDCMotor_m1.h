#ifndef BLDCMOTOR_M1_H
#define BLDCMOTOR_M1_H

#include "BLDCmotor.h"  // for Direction type
#include "FOCMotor_m1.h"

extern long sensor_direction_m1;
extern int  pole_pairs_m1;
extern float voltage_power_supply;
extern float voltage_limit_m1;
extern float voltage_sensor_align;
extern unsigned long open_loop_timestamp_m1;
extern float velocity_limit_m1;
extern float current_limit_m1;

void Motor_init_M1(void);
void Motor_initFOC_M1(float zero_electric_offset, Direction _sensor_direction);
void loopFOC_M1(void);
void move_M1(float new_target);
void setPhaseVoltage_M1(float Uq, float Ud, float angle_el);
float velocityOpenloop_M1(float target_velocity);
int alignSensor_M1(void);

#endif
