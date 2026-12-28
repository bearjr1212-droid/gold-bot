#property indicator_chart_window
#property indicator_buffers 1
#property indicator_plots 1
#property indicator_label1 "GoldSwingTrend"
#property indicator_type1 DRAW_LINE
#property indicator_color1 clrDodgerBlue

double TrendBuffer[];
int handleFastEMA=INVALID_HANDLE;
int handleSlowEMA=INVALID_HANDLE;
int handleADX=INVALID_HANDLE;
int handleATR=INVALID_HANDLE;

int OnInit()
{
   SetIndexBuffer(0,TrendBuffer,INDICATOR_DATA);
   handleFastEMA=iMA(_Symbol,_Period,20,0,MODE_EMA,PRICE_CLOSE);
   handleSlowEMA=iMA(_Symbol,_Period,50,0,MODE_EMA,PRICE_CLOSE);
   handleADX=iADX(_Symbol,_Period,14);
   handleATR=iATR(_Symbol,_Period,14);
   if(handleFastEMA==INVALID_HANDLE || handleSlowEMA==INVALID_HANDLE ||
      handleADX==INVALID_HANDLE || handleATR==INVALID_HANDLE)
      return(INIT_FAILED);
   return(INIT_SUCCEEDED);
}

void OnDeinit(const int reason)
{
   IndicatorRelease(handleFastEMA);
   IndicatorRelease(handleSlowEMA);
   IndicatorRelease(handleADX);
   IndicatorRelease(handleATR);
}

int OnCalculate(const int rates_total,
                const int prev_calculated,
                const datetime &time[],
                const double &open[],
                const double &high[],
                const double &low[],
                const double &close[],
                const long &tick_volume[],
                const long &volume[],
                const int &spread[])
{
   if(rates_total<60)
      return(0);

   double fastEMA[],slowEMA[],adx[],atr[];
   ArraySetAsSeries(fastEMA,true);
   ArraySetAsSeries(slowEMA,true);
   ArraySetAsSeries(adx,true);
   ArraySetAsSeries(atr,true);

   int start=prev_calculated==0 ? 0 : prev_calculated-1;
   if(start<0)
      start=0;

   for(int i=start;i<rates_total;i++)
   {
      int shift=rates_total-1-i;
      if(CopyBuffer(handleFastEMA,0,shift,1,fastEMA)<=0 ||
         CopyBuffer(handleSlowEMA,0,shift,1,slowEMA)<=0 ||
         CopyBuffer(handleADX,0,shift,1,adx)<=0 ||
         CopyBuffer(handleATR,0,shift,1,atr)<=0)
      {
         TrendBuffer[i]=0.0;
         continue;
      }
      double emaGap=(slowEMA[0]!=0.0) ? (fastEMA[0]-slowEMA[0])/slowEMA[0]*100.0 : 0.0;
      double slope=(i>0 && slowEMA[0]!=0.0) ? emaGap-TrendBuffer[i-1] : emaGap;
      double adxStrength=MathMax(0.0,MathMin(1.0,(adx[0]-18.0)/32.0));
      double atrNorm=MathMax(0.0001,atr[0]);
      double normalizedGap=MathMax(-1.0,MathMin(1.0,emaGap/(atrNorm*0.5+0.0001)));
      TrendBuffer[i]=normalizedGap*0.45+adxStrength*0.35+slope*0.20;
   }
   return(rates_total);
}