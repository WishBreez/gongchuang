#include "main.h"
#include "BLDCMotor_m1.h"
#include "FOCMotor_m1.h"
#include "Sensor_m1.h"
#include "pid_m1.h"
#include "lowpass_filter_m1.h"

extern float target_m1;

long sensor_direction_m1;
float voltage_limit_m1;
unsigned long open_loop_timestamp_m1;
float velocity_limit_m1;
float current_limit_m1;
int  pole_pairs_m1;

MotionControlType controller_m1;
TorqueControlType torque_controller_m1;

int alignSensor_M1(void);
float velocityOpenloop_M1(float target_velocity);

void Motor_init_M1(void)
{
    printf("M1: Init\r\n");

    if(voltage_sensor_align > voltage_limit_m1) voltage_sensor_align = voltage_limit_m1;

    PID_current_q_m1.limit = voltage_limit_m1;
    PID_current_d_m1.limit = voltage_limit_m1;
    if(torque_controller_m1 == Type_voltage) PID_velocity_m1.limit = voltage_limit_m1;
    else  PID_velocity_m1.limit = current_limit_m1;
    P_angle_m1.limit = velocity_limit_m1;

    M1_Enable;
    printf("M1: Enable driver.\r\n");
}

void Motor_initFOC_M1(float zero_electric_offset, Direction _sensor_direction)
{
    if(zero_electric_offset != 0)
    {
        zero_electric_angle_m1 = zero_electric_offset;
        sensor_direction_m1 = _sensor_direction;
    }

    if(controller_m1 == Type_velocity_openloop || controller_m1 == Type_angle_openloop)
    {
        if(controller_m1 == Type_velocity_openloop)
            printf("M1: Type_velocity_openloop\n");
        if(controller_m1 == Type_angle_openloop)
            printf("M1: Type_angle_openloop\n");
    }
    else
    {
        alignSensor_M1();
        angle_prev_m1 = getAngle_M1();
        delay_ms(50);
        shaft_velocity_m1 = shaftVelocity_M1();
        delay_ms(5);
        shaft_angle_m1 = shaftAngle_M1();
    }

    delay_ms(200);
}

int alignSensor_M1(void)
{
    long i;
    float angle;
    float mid_angle, end_angle;
    float moved, expected_moved;

    printf("M1: Align sensor.\r\n");

    if(sensor_direction_m1 == UNKNOWN)
    {
        for(i = 0; i <= 500; i++)
        {
            angle = _3PI_2 + _2PI * i / 500.0;
            setPhaseVoltage_M1(voltage_sensor_align, 0, angle);
            delay_ms(2);
        }
        mid_angle = getAngle_M1();

        for(i = 500; i >= 0; i--)
        {
            angle = _3PI_2 + _2PI * i / 500.0;
            setPhaseVoltage_M1(voltage_sensor_align, 0, angle);
            delay_ms(2);
        }
        end_angle = getAngle_M1();
        setPhaseVoltage_M1(0, 0, 0);
        delay_ms(200);

        printf("M1: mid=%.4f end=%.4f\r\n", mid_angle, end_angle);

        moved = fabs(mid_angle - end_angle);
        expected_moved = _2PI / (float)pole_pairs_m1;
        if((mid_angle == end_angle) ||
           (moved < expected_moved * 0.6f) ||
           (moved > expected_moved * 1.4f))
        {
            printf("M1: Invalid calibration movement %.4f, expected about %.4f.\r\n",
                   moved, expected_moved);
            M1_Disable;
            return 0;
        }
        else if(mid_angle < end_angle)
        {
            printf("M1: sensor_direction==CCW\r\n");
            sensor_direction_m1 = CCW;
        }
        else
        {
            printf("M1: sensor_direction==CW\r\n");
            sensor_direction_m1 = CW;
        }

        printf("M1: PP check: ");
        if(fabs(moved * pole_pairs_m1 - _2PI) > 0.5)
        {
            printf("warning - estimated pp:%d, keeping configured pp:%d\r\n",
                   (int)(_2PI / moved + 0.5), pole_pairs_m1);
        }
        else printf("OK!\r\n");
    }
    else
        printf("M1: Skip dir calib.\r\n");

    if(zero_electric_angle_m1 == 0)
    {
        setPhaseVoltage_M1(voltage_sensor_align, 0, _3PI_2);
        delay_ms(700);
        zero_electric_angle_m1 = _normalizeAngle(_electricalAngle(sensor_direction_m1 * getAngle_M1(), pole_pairs_m1));
        delay_ms(20);
        printf("M1: Zero elec. angle: %.4f\r\n", zero_electric_angle_m1);
        setPhaseVoltage_M1(0, 0, 0);
        delay_ms(200);
    }
    else
        printf("M1: Skip offset calib.\r\n");

    return 1;
}

void loopFOC_M1(void)
{
    if(controller_m1 == Type_angle_openloop || controller_m1 == Type_velocity_openloop) return;

    shaft_angle_m1 = shaftAngle_M1();
    electrical_angle_m1 = electricalAngle_M1();

    switch(torque_controller_m1)
    {
        case Type_voltage:
            break;
        case Type_dc_current:
            current_m1.q = getDCCurrent(electrical_angle_m1);
            current_m1.q = LPFoperator(&LPF_current_q_m1, current_m1.q);
            voltage_m1.q = PIDoperator(&PID_current_q_m1, (current_sp_m1 - current_m1.q));
            voltage_m1.d = 0;
            break;
        case Type_foc_current:
            current_m1 = getFOCCurrents(electrical_angle_m1);
            current_m1.q = LPFoperator(&LPF_current_q_m1, current_m1.q);
            current_m1.d = LPFoperator(&LPF_current_d_m1, current_m1.d);
            voltage_m1.q = PIDoperator(&PID_current_q_m1, (current_sp_m1 - current_m1.q));
            voltage_m1.d = PIDoperator(&PID_current_d_m1, -current_m1.d);
            break;
        default:
            break;
    }
    setPhaseVoltage_M1(voltage_m1.q, voltage_m1.d, electrical_angle_m1);
}

void move_M1(float new_target)
{
    shaft_velocity_m1 = shaftVelocity_M1();

    switch(controller_m1)
    {
        case Type_torque:
            if(torque_controller_m1 == Type_voltage) voltage_m1.q = new_target;
            else current_sp_m1 = new_target;
            break;
        case Type_angle:
            shaft_angle_sp_m1 = new_target;
            shaft_velocity_sp_m1 = PIDoperator(&P_angle_m1, (shaft_angle_sp_m1 - shaft_angle_m1));
            current_sp_m1 = PIDoperator(&PID_velocity_m1, (shaft_velocity_sp_m1 - shaft_velocity_m1));
            if(torque_controller_m1 == Type_voltage)
            {
                voltage_m1.q = current_sp_m1;
                voltage_m1.d = 0;
            }
            break;
        case Type_velocity:
            shaft_velocity_sp_m1 = new_target;
            current_sp_m1 = PIDoperator(&PID_velocity_m1, (shaft_velocity_sp_m1 - shaft_velocity_m1));
            if(torque_controller_m1 == Type_voltage)
            {
                voltage_m1.q = current_sp_m1;
                voltage_m1.d = 0;
            }
            break;
        case Type_velocity_openloop:
            shaft_velocity_sp_m1 = new_target;
            voltage_m1.q = velocityOpenloop_M1(shaft_velocity_sp_m1);
            voltage_m1.d = 0;
            break;
        case Type_angle_openloop:
            shaft_angle_sp_m1 = new_target;
            voltage_m1.q = velocityOpenloop_M1(shaft_velocity_sp_m1);
            voltage_m1.d = 0;
            break;
    }
}

void setPhaseVoltage_M1(float Uq, float Ud, float angle_el)
{
    float Uout;
    uint32_t sector;
    float T0, T1, T2;
    float Ta, Tb, Tc;

    if(Uq >  voltage_limit_m1) Uq =  voltage_limit_m1;
    if(Uq < -voltage_limit_m1) Uq = -voltage_limit_m1;
    if(Ud >  voltage_limit_m1) Ud =  voltage_limit_m1;
    if(Ud < -voltage_limit_m1) Ud = -voltage_limit_m1;

    if(Ud)
    {
        Uout = _sqrt(Ud * Ud + Uq * Uq) / voltage_power_supply;
        angle_el = _normalizeAngle(angle_el + atan2(Uq, Ud));
    }
    else
    {
        Uout = Uq / voltage_power_supply;
        angle_el = _normalizeAngle(angle_el + _PI_2);
    }
    if(Uout >  0.577) Uout =  0.577;
    if(Uout < -0.577) Uout = -0.577;

    sector = (angle_el / _PI_3) + 1;
    T1 = _SQRT3 * _sin(sector * _PI_3 - angle_el) * Uout;
    T2 = _SQRT3 * _sin(angle_el - (sector - 1.0) * _PI_3) * Uout;
    T0 = 1 - T1 - T2;

    switch(sector)
    {
        case 1: Ta = T1 + T2 + T0 / 2; Tb = T2 + T0 / 2; Tc = T0 / 2; break;
        case 2: Ta = T1 + T0 / 2; Tb = T1 + T2 + T0 / 2; Tc = T0 / 2; break;
        case 3: Ta = T0 / 2; Tb = T1 + T2 + T0 / 2; Tc = T2 + T0 / 2; break;
        case 4: Ta = T0 / 2; Tb = T1 + T0 / 2; Tc = T1 + T2 + T0 / 2; break;
        case 5: Ta = T2 + T0 / 2; Tb = T0 / 2; Tc = T1 + T2 + T0 / 2; break;
        case 6: Ta = T1 + T2 + T0 / 2; Tb = T0 / 2; Tc = T1 + T0 / 2; break;
        default: Ta = 0; Tb = 0; Tc = 0;
    }

    TIM3->CCR1 = Ta * PWM_Period;
    TIM3->CCR2 = Tb * PWM_Period;
    TIM3->CCR3 = Tc * PWM_Period;
}

float velocityOpenloop_M1(float target_velocity)
{
    unsigned long now_us;
    float Ts, Uq;

    now_us = SysTick->VAL;
    if(now_us < open_loop_timestamp_m1)
        Ts = (float)(open_loop_timestamp_m1 - now_us) / 9 * 1e-6;
    else
        Ts = (float)(0xFFFFFF - now_us + open_loop_timestamp_m1) / 9 * 1e-6;
    open_loop_timestamp_m1 = now_us;
    if(Ts == 0 || Ts > 0.5) Ts = 1e-3;

    shaft_angle_m1 = _normalizeAngle(shaft_angle_m1 + target_velocity * Ts);

    Uq = voltage_limit_m1;
    setPhaseVoltage_M1(Uq, 0, _electricalAngle(shaft_angle_m1, pole_pairs_m1));

    return Uq;
}
