#include "pid_m1.h"

PIDController PID_velocity_m1, P_angle_m1, PID_current_q_m1, PID_current_d_m1;

void PID_init_M1(void)
{
    PID_velocity_m1.P = 0.5;
    PID_velocity_m1.I = 0;
    PID_velocity_m1.D = 0;
    PID_velocity_m1.output_ramp = 0;
    PID_velocity_m1.error_prev = 0;
    PID_velocity_m1.output_prev = 0;
    PID_velocity_m1.integral_prev = 0;
    PID_velocity_m1.timestamp_prev = 0;

    P_angle_m1.P = 20;
    P_angle_m1.I = 0;
    P_angle_m1.D = 3.5;
    P_angle_m1.output_ramp = 0;
    P_angle_m1.error_prev = 0;
    P_angle_m1.output_prev = 0;
    P_angle_m1.integral_prev = 0;
    P_angle_m1.timestamp_prev = 0;

    PID_current_q_m1.P = 0.5;
    PID_current_q_m1.I = 0;
    PID_current_q_m1.D = 0;
    PID_current_q_m1.output_ramp = 0;
    PID_current_q_m1.error_prev = 0;
    PID_current_q_m1.output_prev = 0;
    PID_current_q_m1.integral_prev = 0;
    PID_current_q_m1.timestamp_prev = 0;

    PID_current_d_m1.P = 0.5;
    PID_current_d_m1.I = 0;
    PID_current_d_m1.D = 0;
    PID_current_d_m1.output_ramp = 0;
    PID_current_d_m1.error_prev = 0;
    PID_current_d_m1.output_prev = 0;
    PID_current_d_m1.integral_prev = 0;
    PID_current_d_m1.timestamp_prev = 0;
}
