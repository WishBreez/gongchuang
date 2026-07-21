#ifndef LOWPASS_FILTER_M1_H
#define LOWPASS_FILTER_M1_H

#include "lowpass_filter.h"

extern LowPassFilter LPF_velocity_m1, LPF_current_q_m1, LPF_current_d_m1;

void LPF_init_M1(void);

#endif
