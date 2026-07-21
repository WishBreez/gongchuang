#include "main.h"

#ifdef HAL_ADC_MODULE_ENABLED

float getDCCurrent(float motor_electrical_angle)
{
    PhaseCurrent_s current;
    float sign=1;
    float i_alpha, i_beta;

    current = getPhaseCurrents();

    if(!current.c)
    {
        i_alpha = current.a;
        i_beta = _1_SQRT3 * current.a + _2_SQRT3 * current.b;
    }
    else
    {
        float mid = (1.f/3) * (current.a + current.b + current.c);
        float a = current.a - mid;
        float b = current.b - mid;
        i_alpha = a;
        i_beta = _1_SQRT3 * a + _2_SQRT3 * b;
    }

    if(motor_electrical_angle)sign = (i_beta * _cos(motor_electrical_angle) - i_alpha*_sin(motor_electrical_angle)) > 0 ? 1 : -1;
    return sign*_sqrt(i_alpha*i_alpha + i_beta*i_beta);
}

DQCurrent_s getFOCCurrents(float angle_el)
{
    PhaseCurrent_s current;
    float i_alpha, i_beta;
    float ct,st;
    DQCurrent_s ret;

    current = getPhaseCurrents();

    if(!current.c)
    {
        i_alpha = current.a;
        i_beta = _1_SQRT3 * current.a + _2_SQRT3 * current.b;
    }
    else
    {
        float mid = (1.f/3) * (current.a + current.b + current.c);
        float a = current.a - mid;
        float b = current.b - mid;
        i_alpha = a;
        i_beta = _1_SQRT3 * a + _2_SQRT3 * b;
    }

    ct = _cos(angle_el);
    st = _sin(angle_el);
    ret.d = i_alpha * ct + i_beta * st;
    ret.q = i_beta * ct - i_alpha * st;
    return ret;
}

#else

float getDCCurrent(float motor_electrical_angle) { (void)motor_electrical_angle; return 0; }
DQCurrent_s getFOCCurrents(float angle_el) { (void)angle_el; DQCurrent_s r = {0,0}; return r; }

#endif
