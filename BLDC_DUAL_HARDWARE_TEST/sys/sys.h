#ifndef     __sys_H
#define     __sys_H
/*
	阻塞式延时：阻塞延时方式，就是延时期间，什么都不能干，这样很浪费资源。
1.HAL库 有自带的 ms级 延时函数： HAL_Delay();
2.循环延时，阻塞式
3.滴答定时器延时


	非阻塞式延时
1.定时器中断延时
2.定时器非中断延时
3.Systick滴答定时器中断延时     uwTick每ms自动减1
Systick滴答定时器中断每1ms调用一次SysTick_Handler(void)
*/
/**
  *@功能：获取以毫秒为单位的tick值
  *@参数：无
  *@返回值：以毫秒为单位的tick值
 
__weak uint32_t HAL_GetTick(void)
{
  return uwTick;
}
*/
#include "stm32f1xx_hal.h"
#include "main.h"
typedef unsigned           char u8;
typedef unsigned short     int u16;
typedef unsigned           int u32;



/*阻塞式延时*/
//******************滴答定时器延时****************************//
void Systick_delay_init(u8 SYSCLK);//滴答定时器延时初始化 参数：SYSCLK:系统时钟
void Systick_delay_us(u32 nus);
void Systick_delay_ms(u16 nms);
//******************滴答定时器延时****************************//

//******************循环延时*********************************//
void delay_us(uint32_t delay_us);
void delay_ms(uint16_t delay_ms);
//******************循环延时*********************************//

/***************非阻塞式延时    uwTick每ms自动加1*************/
uint8_t Get_Time_Interval(uint32_t Current_Time, uint32_t Past_Time, uint32_t Delay_Time);
void Non_blocking_delay_example(void);

void my_uwTick(void);//定时扫描函数


/***************非阻塞式延时    uwTick每ms自动加1************/


extern long timecntr_pre;
extern long time_cntr;

void systick_CountMode(void);
int timecount(void);


//位带操作,实现51类似的GPIO控制功能
//具体实现思想,参考<<CM3权威指南>>第五章(87页~92页).
//IO口操作宏定义
#define BITBAND(addr, bitnum) ((addr & 0xF0000000)+0x2000000+((addr &0xFFFFF)<<5)+(bitnum<<2)) 
#define MEM_ADDR(addr)  *((volatile unsigned long  *)(addr)) 
#define BIT_ADDR(addr, bitnum)   MEM_ADDR(BITBAND(addr, bitnum)) 
//IO口地址映射
#define GPIOA_ODR_Addr    (GPIOA_BASE+12) //0x4001080C 
#define GPIOB_ODR_Addr    (GPIOB_BASE+12) //0x40010C0C 
#define GPIOC_ODR_Addr    (GPIOC_BASE+12) //0x4001100C 
#define GPIOD_ODR_Addr    (GPIOD_BASE+12) //0x4001140C 
#define GPIOE_ODR_Addr    (GPIOE_BASE+12) //0x4001180C 
#define GPIOF_ODR_Addr    (GPIOF_BASE+12) //0x40011A0C    
#define GPIOG_ODR_Addr    (GPIOG_BASE+12) //0x40011E0C    

#define GPIOA_IDR_Addr    (GPIOA_BASE+8) //0x40010808 
#define GPIOB_IDR_Addr    (GPIOB_BASE+8) //0x40010C08 
#define GPIOC_IDR_Addr    (GPIOC_BASE+8) //0x40011008 
#define GPIOD_IDR_Addr    (GPIOD_BASE+8) //0x40011408 
#define GPIOE_IDR_Addr    (GPIOE_BASE+8) //0x40011808 
#define GPIOF_IDR_Addr    (GPIOF_BASE+8) //0x40011A08 
#define GPIOG_IDR_Addr    (GPIOG_BASE+8) //0x40011E08 
 
//IO口操作,只对单一的IO口!
//确保n的值小于16!
#define PAout(n)   BIT_ADDR(GPIOA_ODR_Addr,n)  //输出 
#define PAin(n)    BIT_ADDR(GPIOA_IDR_Addr,n)  //输入 

#define PBout(n)   BIT_ADDR(GPIOB_ODR_Addr,n)  //输出 
#define PBin(n)    BIT_ADDR(GPIOB_IDR_Addr,n)  //输入 

#define PCout(n)   BIT_ADDR(GPIOC_ODR_Addr,n)  //输出 
#define PCin(n)    BIT_ADDR(GPIOC_IDR_Addr,n)  //输入 

#define PDout(n)   BIT_ADDR(GPIOD_ODR_Addr,n)  //输出 
#define PDin(n)    BIT_ADDR(GPIOD_IDR_Addr,n)  //输入 

#define PEout(n)   BIT_ADDR(GPIOE_ODR_Addr,n)  //输出 
#define PEin(n)    BIT_ADDR(GPIOE_IDR_Addr,n)  //输入

#define PFout(n)   BIT_ADDR(GPIOF_ODR_Addr,n)  //输出 
#define PFin(n)    BIT_ADDR(GPIOF_IDR_Addr,n)  //输入

#define PGout(n)   BIT_ADDR(GPIOG_ODR_Addr,n)  //输出 
#define PGin(n)    BIT_ADDR(GPIOG_IDR_Addr,n)  //输入

typedef enum {FALSE = 0, TRUE = !FALSE} bool;


#endif






























