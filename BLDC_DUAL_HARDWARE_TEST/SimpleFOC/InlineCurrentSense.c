#include "main.h"

int pinA,pinB,pinC;
float gain_a,gain_b,gain_c;
float offset_ia,offset_ib,offset_ic;

void CurrentSense_config(float _shunt_resistor, float _gain)
{
    float volts_to_amps_ratio;

    volts_to_amps_ratio = 1.0 /_shunt_resistor / _gain;

    gain_a = volts_to_amps_ratio;
    gain_b =-volts_to_amps_ratio;
    gain_c = volts_to_amps_ratio;

    printf("gain_a:%.2f\r\n",gain_a);
    printf("gain_b:%.2f\r\n",gain_b);
    printf("gain_c:%.2f\r\n",gain_c);
    printf("\r\n");
}

#ifdef HAL_ADC_MODULE_ENABLED
extern ADC_HandleTypeDef hadc1;

void InlineCurrentSense_Init(void)
{
    uint16_t offset[3];
    calibrateOffsets(hadc1,offset);
    offset_ia = offset[0];
    offset_ib = offset[1];
    offset_ic = offset[2];

    printf("offset_ia:%.2fmV\r\n",offset[0]*3.3/4096*1000);
    printf("offset_ib:%.2fmV\r\n",offset[1]*3.3/4096*1000);
    printf("offset_ic:%.2fmV\r\n",offset[2]*3.3/4096*1000);
    printf("\r\n");
}

void calibrateOffsets(ADC_HandleTypeDef hadc1,uint16_t *offset)
{
    const int calibration_rounds = 1000;
    uint16_t cal_current[3]={0,0,0};

    for (int i = 0; i < calibration_rounds; i++)
    {
        read_ADC_voltage(hadc1,cal_current);
        for (int j=0;j<3;j++)
        {
            offset[j]=(offset[j]*i+cal_current[j])/(i+1);
        }
        offset[2]=0;
        HAL_Delay(1);
    }
}

PhaseCurrent_s getPhaseCurrents(void)
{
    PhaseCurrent_s current;
    uint16_t cal_current[3];
    read_ADC_voltage(hadc1,cal_current);

    current.a = (cal_current[0]-offset_ia)*3.3/4095*gain_a;
    current.b = (cal_current[1]-offset_ib)*3.3/4095*gain_b;
    current.c = 0-current.a-current.b;

    return current;
}

void ADC_Select_CH0 (ADC_HandleTypeDef hadc1)
{
    ADC_ChannelConfTypeDef sConfig = {0};
    sConfig.Channel = ADC_CHANNEL_4;
    sConfig.Rank = 1;
    sConfig.SamplingTime = ADC_SAMPLETIME_1CYCLE_5;
    if (HAL_ADC_ConfigChannel(&hadc1, &sConfig) != HAL_OK)
    {
        Error_Handler();
    }
}

void ADC_Select_CH1 (ADC_HandleTypeDef hadc1)
{
    ADC_ChannelConfTypeDef sConfig = {0};
    sConfig.Channel = ADC_CHANNEL_5;
    sConfig.Rank = 1;
    sConfig.SamplingTime = ADC_SAMPLETIME_1CYCLE_5;
    if (HAL_ADC_ConfigChannel(&hadc1, &sConfig) != HAL_OK)
    {
        Error_Handler();
    }
}

void read_ADC_voltage(ADC_HandleTypeDef hadc1,uint16_t *ADC_VAL){
    ADC_Select_CH0(hadc1);
    HAL_ADC_Start(&hadc1);
    HAL_ADC_PollForConversion(&hadc1, 10);
    ADC_VAL[0] = HAL_ADC_GetValue(&hadc1);
    HAL_ADC_Stop(&hadc1);

    ADC_Select_CH1(hadc1);
    HAL_ADC_Start(&hadc1);
    HAL_ADC_PollForConversion(&hadc1, 10);
    ADC_VAL[1] = HAL_ADC_GetValue(&hadc1);
    HAL_ADC_Stop(&hadc1);
}
#endif
