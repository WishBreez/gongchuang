#include "lowpass_filter_m1.h"

LowPassFilter LPF_velocity_m1 = {0.005, 0, 0};
LowPassFilter LPF_current_q_m1 = {0.001, 0, 0};
LowPassFilter LPF_current_d_m1 = {0.001, 0, 0};

void LPF_init_M1(void)
{
    LPF_current_q_m1.Tf = 0.05;
    LPF_current_q_m1.y_prev = 0;
    LPF_current_q_m1.timestamp_prev = 0;

    LPF_current_d_m1.Tf = 0.05;
    LPF_current_d_m1.y_prev = 0;
    LPF_current_d_m1.timestamp_prev = 0;

    LPF_velocity_m1.Tf = 0.0001;
    LPF_velocity_m1.y_prev = 0;
    LPF_velocity_m1.timestamp_prev = 0;
}
