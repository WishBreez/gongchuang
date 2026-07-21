#ifndef __DEBUG_USART_H
#define	__DEBUG_USART_H
#include "stm32f1xx_hal.h"
#include <stdio.h>
#include "usart.h"
#define UartHandle  huart1

void Usart_SendString(uint8_t *str);
void DEBUG_USART_Config(void);
int fputc(int ch, FILE *f);
int fgetc(FILE *f);



#endif 


