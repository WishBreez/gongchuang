#ifndef FOCMOTOR_M1_H
#define FOCMOTOR_M1_H

#include "FOCMotor.h"  // for MotionControlType, TorqueControlType
#include "foc_utils.h"

extern MotionControlType controller_m1;
extern TorqueControlType torque_controller_m1;

extern float shaft_angle_m1;
extern float electrical_angle_m1;
extern float shaft_velocity_m1;
extern float current_sp_m1;
extern float shaft_velocity_sp_m1;
extern float shaft_angle_sp_m1;
extern DQVoltage_s voltage_m1;
extern DQCurrent_s current_m1;

extern float zero_electric_angle_m1;

float shaftAngle_M1(void);
float shaftVelocity_M1(void);
float electricalAngle_M1(void);

#endif
