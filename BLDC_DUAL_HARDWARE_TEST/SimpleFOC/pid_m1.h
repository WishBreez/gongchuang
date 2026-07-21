#ifndef PID_M1_H
#define PID_M1_H

#include "pid.h"

extern PIDController PID_velocity_m1, P_angle_m1, PID_current_q_m1, PID_current_d_m1;

void PID_init_M1(void);

#endif
