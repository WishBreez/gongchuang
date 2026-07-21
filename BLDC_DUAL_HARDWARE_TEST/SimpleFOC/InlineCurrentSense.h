#ifndef INLINE_CS_LIB_H
#define INLINE_CS_LIB_H

#include "foc_utils.h"

void CurrentSense_config(float _shunt_resistor, float _gain);

#ifdef HAL_ADC_MODULE_ENABLED
void InlineCurrentSense(float _shunt_resistor, float _gain, int _pinA, int _pinB, int _pinC);
void InlineCurrentSense_Init(void);
PhaseCurrent_s getPhaseCurrents(void);
void ADC_Select_CH0(ADC_HandleTypeDef);
void ADC_Select_CH1(ADC_HandleTypeDef);
void ADC_Select_CH2(ADC_HandleTypeDef);
void read_ADC_voltage(ADC_HandleTypeDef, uint16_t *);
void calibrateOffsets(ADC_HandleTypeDef, uint16_t *);
#endif

#endif
