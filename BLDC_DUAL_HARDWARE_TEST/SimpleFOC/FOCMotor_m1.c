#include "FOCMotor_m1.h"
#include "pid_m1.h"
#include "lowpass_filter_m1.h"
#include "Sensor_m1.h"

float shaft_angle_m1;
float electrical_angle_m1;
float shaft_velocity_m1;
float current_sp_m1;
float shaft_velocity_sp_m1;
float shaft_angle_sp_m1;
DQVoltage_s voltage_m1;
DQCurrent_s current_m1;

float sensor_offset_m1 = 0;
float zero_electric_angle_m1;

extern long sensor_direction_m1;
extern int pole_pairs_m1;

float shaftAngle_M1(void)
{
    return sensor_direction_m1 * getAngle_M1() - sensor_offset_m1;
}

float shaftVelocity_M1(void)
{
    return sensor_direction_m1 * LPFoperator(&LPF_velocity_m1, getVelocity_M1());
}

float electricalAngle_M1(void)
{
    return _normalizeAngle((shaft_angle_m1 + sensor_offset_m1) * pole_pairs_m1 - zero_electric_angle_m1);
}
