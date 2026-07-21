#include  "sys.h"

static u32 fac_us=0;	//us延时倍乘数
//static u16 fac_ms=0;//ms延时倍乘数

//0xFFFFFF到0循环计数 
void systick_CountMode(void)
{
	SysTick->LOAD = 0xFFFFFF-1;      //set reload register
	SysTick->VAL  = 0;
	SysTick->CTRL = SysTick_CTRL_ENABLE_Msk; //Enable SysTick Timer
}
long timecntr_pre=0;
long time_cntr=0;
//这个函数用于计算自上次调用以来的时间间隔（以微秒为单位）
int timecount(void)//
{
	long Ts,now_us;
	
	now_us = SysTick->VAL;
	if(now_us<timecntr_pre)
		Ts =(timecntr_pre - now_us)/9;   //us
	else
		Ts = (0xFFFFFF - now_us + timecntr_pre)/9;
	if(Ts > 500000) Ts = 0;	// >0.5S 第一次上电或错误
	timecntr_pre = now_us;
	
	return Ts;
}



//********************************滴答定时器延时****************************//
//初始化延迟函数
//Systick的时钟固定为HCLK时钟的1分频或者8分频      HCLK是为AHB总线提供的时钟信号
//SYSCLK:系统时钟

//SYSCLK（系统时钟）和HCLK（高速总线时钟）

//HCLK的频率与SYSCLK紧密相关。在默认情况下，HCLK的频率等于SYSCLK的频率。
//但是，通过AHB预分频器的配置，可以对HCLK进行分频处理

//HCLK提供给存储器、DMA（直接存储器访问）以及Cortex内核等高速部件使用。
//对于Cortex内核而言，HCLK就是其运行的时钟信号，即CPU的主频
void Systick_delay_init(u8 SYSCLK)
{
    HAL_SYSTICK_CLKSourceConfig(SYSTICK_CLKSOURCE_HCLK);//SysTick频率为HCLK
	fac_us=SYSCLK;						//不论是否使用OS,fac_us都需要使用
}


//延时nus
//nus为要延时的us数.		    								   
void Systick_delay_us(u32 nus)
{		
	u32 ticks;
	u32 told,tnow,tcnt=0;
	u32 reload=SysTick->LOAD;				//LOAD的值	    	 
	ticks=nus*fac_us; 						//需要的节拍数 
	told=SysTick->VAL;        				//刚进入时的计数器值
	while(1)
	{
		tnow=SysTick->VAL;	
		if(tnow!=told)
		{	    
			if(tnow<told)tcnt+=told-tnow;	//这里注意一下SYSTICK是一个递减的计数器就可以了.
			else tcnt+=reload-tnow+told;	    
			told=tnow;
			if(tcnt>=ticks)break;			//时间超过/等于要延迟的时间,则退出.
		}  
	}
}

// void delay_us(uint32_t us) //利用CPU循环实现的非精准应用的微秒延时函数
// {
//     uint32_t delay = (HAL_RCC_GetHCLKFreq() / 8000000 * us); //使用HAL_RCC_GetHCLKFreq()函数获取主频值，经算法得到1微秒的循环次数
//     while (delay--); //循环delay次，达到1微秒延时
// }

//延时nms
//nms:要延时的ms数
void Systick_delay_ms(u16 nms)
{
	u32 i;
	for(i=0;i<nms;i++) Systick_delay_us(1000);
}
//********************************滴答定时器延时****************************//



//**************************循环延时，阻塞式*************************//
//微秒级的延时
void delay_us(uint32_t delay_us)
{    
  volatile unsigned int num;
  volatile unsigned int t;
 
  
  for (num = 0; num < delay_us; num++)
  {
    t = 11;
    while (t != 0)
    {
      t--;
    }
  }
}
//毫秒级的延时
void delay_ms(uint16_t delay_ms)
{    
  volatile unsigned int num;
  for (num = 0; num < delay_ms; num++)
  {
    delay_us(1000);
  }
}
//**************************循环延时*************************//

//**************************非阻塞延时——1*************************//
/**
  *@功能： 获取2个时间点之间是否达到期望的延时
  *@参数1：现在的实时时间
  *@参数2：开始计时的时间
  *@参数3：要延时的时间间隔
  *@返回值：0-延时时间未到，1-延时时间已到
  */
uint8_t Get_Time_Interval(uint32_t Current_Time, uint32_t Past_Time, uint32_t Delay_Time)
{
    if(Current_Time < Past_Time)//实时时间小于开始时间，时间计数发生回滚
    {
        if(0xFFFFFFFF - Past_Time + Current_Time >= Delay_Time)
        {
            return 1;
        }
        else
        {
            return 0;
        }
    }
    else        //实时时间大于开始时间
    {
        if(Current_Time - Past_Time >= Delay_Time)
        {
            return 1;
        }
        else
        {
            return 0;
        }
    }
}
//非阻塞延时实验举例
void Non_blocking_delay_example(void)
{
      static  uint32_t  Static_Time = 0;//创建一个时间数静态变量
    
      if(Get_Time_Interval(HAL_GetTick(),Static_Time,1000)==1)
      {
        Static_Time = HAL_GetTick();
        printf("工欲善其事，必先利其器。");
      }
}

//**************************非阻塞延时——2*************************//
// uwTick每ms自动减1
__IO uint32_t uwTick_1;

void my_uwTick(void)//定时扫描函数
{
	//方式1
	if((uwTick - uwTick_1)<1000) return;	//每隔1s运行一下（1000ms）
	uwTick_1 = uwTick;						//迭代
	
	//方式2
	// if((uwTick - uwTick_1)<1000) 	//每隔1s运行一下（1000ms）
	// {
	// 	uwTick_1 = uwTick;	//迭代
	// }
	// else
	// {

	// }					
	
}


