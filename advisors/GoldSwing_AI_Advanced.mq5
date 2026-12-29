#property copyright "Custom MQL5 Strategy"
#property version   "2.10"
#property strict

#include <Trade\Trade.mqh>
CTrade trade;

input group "=== Capital & Daily Targets ==="
input double DailyProfitTarget=500.0;
input double DailyMaxLoss=500.0;
input double RiskPercentPerTrade=5.0;
input double FixedLotSize=0.0;

input group "=== Strategy Parameters (M15/H1) ==="
input int FastEMA_Period=21;
input int SlowEMA_Period=50;
input int RSI_Period=14;
input int ATR_Period=14;
input double ATR_SL_Multiplier=1.5;
input double ATR_TP_Multiplier=3.0;
input bool UseBreakEven=true;

input group "=== Safety & Execution Filters ==="
input double MaxSpreadUSD=1.00;
input int MagicNumber=4000100;
input int SlippagePoints=30;
input double StopLevelPadding=1.0;

input group "=== Session & News Filters (Server Time) ==="
input bool UseSessionFilter=false;
input int StartHour=9;
input int EndHour=18;
input bool UseNewsPause=false;
input int NewsPauseStartHour=15;
input int NewsPauseStartMin=15;
input int NewsPauseEndHour=15;
input int NewsPauseEndMin=45;
input bool UseEconomicCalendarFilter=false;
input string EconomicCalendarCurrency="USD";
input int CalendarPauseMinutesBefore=30;
input int CalendarPauseMinutesAfter=30;
input ENUM_CALENDAR_EVENT_IMPORTANCE MinimumCalendarImportance=CALENDAR_IMPORTANCE_HIGH;
input bool CalendarFailClosed=false;

input group "=== ONNX AI Gate & Dynamic Sizing ==="
input bool UseONNXModel=true;
input bool UseAutoModelSelection=true;
input string AutoModelSuffix="_swing_model.onnx";
input string ONNXModelFile="gold_swing_model.onnx";
input bool ONNXCommonFolder=false;
input double MinONNXConfidence=0.50;
input double MinCombinedProbability=0.50;
input double WeightONNX=0.40;
input double WeightTrend=0.20;
input double WeightMomentum=0.15;
input double WeightRSI=0.15;
input double WeightEMA=0.10;
input bool ONNX_FailOpen=true;
input double MinRiskPercent=2.0;
input double MaxRiskPercent=10.0;
input double FallbackRiskPct=1.0;

int handleFastEMA=INVALID_HANDLE;
int handleSlowEMA=INVALID_HANDLE;
int handleRSI=INVALID_HANDLE;
int handleATR=INVALID_HANDLE;
int handleCustomTrend=INVALID_HANDLE;
int handleMomentum=INVALID_HANDLE;
int handleLongATR=INVALID_HANDLE;
const double FeatureMaxSpread=0.60;
void UpdateDynamicConfig(double atr);
long onnxHandle=INVALID_HANDLE;
bool onnxReady=false;
string activeModelFile="";
double lastCombinedProbability=0.0;
double lastATR=0.0;
double lastSpreadUSD=0.0;
double lastTrendStrength=0.0;
double lastMomentumStrength=0.0;
double effectiveMaxSpreadUSD=0.0;
datetime lastBarTime=0;
datetime lastDayCheck=0;
bool dailyLimitReached=false;
datetime lastCalendarErrorLog=0;
bool calendarFilterDisabled=false;
datetime calendarRetryTime=0;

const long ONNX_INPUT_SHAPE[]={1,10};
const long ONNX_OUTPUT_SHAPE[]={1,1};

int OnInit()
{
trade.SetExpertMagicNumber(MagicNumber);
    trade.SetDeviationInPoints(SlippagePoints);
    trade.SetAsyncMode(false);

    if(UseAutoModelSelection)
    {
       string symbolName=_Symbol;
       StringToLower(symbolName);
       activeModelFile=symbolName+AutoModelSuffix;
    }
    else
       activeModelFile=ONNXModelFile;
    effectiveMaxSpreadUSD=MaxSpreadUSD;

   if(DailyMaxLoss<=0.0 || DailyProfitTarget<0.0 ||
      ATR_SL_Multiplier<=0.0 || ATR_TP_Multiplier<=0.0 ||
      MinONNXConfidence<0.0 || MinONNXConfidence>1.0 ||
      CalendarPauseMinutesBefore<0 || CalendarPauseMinutesAfter<0 ||
      StartHour<0 || StartHour>23 || EndHour<0 || EndHour>23 ||
      NewsPauseStartHour<0 || NewsPauseStartHour>23 ||
      NewsPauseEndHour<0 || NewsPauseEndHour>23 ||
      FastEMA_Period<=0 || SlowEMA_Period<=0 || FastEMA_Period>=SlowEMA_Period ||
      NewsPauseEndMin<0 || NewsPauseEndMin>59)
      return(INIT_PARAMETERS_INCORRECT);

handleFastEMA=iMA(_Symbol,_Period,FastEMA_Period,0,MODE_EMA,PRICE_CLOSE);
    handleSlowEMA=iMA(_Symbol,_Period,SlowEMA_Period,0,MODE_EMA,PRICE_CLOSE);
    handleRSI=iRSI(_Symbol,_Period,RSI_Period,PRICE_CLOSE);
    handleATR=iATR(_Symbol,_Period,ATR_Period);
    handleLongATR=iATR(_Symbol,_Period,50);
    handleCustomTrend=iCustom(_Symbol,_Period,"GoldSwing_CustomTrend");
    handleMomentum=iCustom(_Symbol,_Period,"GoldSwing_Momentum");

    if(handleFastEMA==INVALID_HANDLE || handleSlowEMA==INVALID_HANDLE ||
       handleRSI==INVALID_HANDLE || handleATR==INVALID_HANDLE ||
       handleLongATR==INVALID_HANDLE ||
       handleCustomTrend==INVALID_HANDLE || handleMomentum==INVALID_HANDLE)
    {
      Print("Error creating indicator handles.");
      return(INIT_FAILED);
   }

   if(UseONNXModel)
      onnxReady=InitONNXModel();
   return(INIT_SUCCEEDED);
}

void OnDeinit(const int reason)
{
   IndicatorRelease(handleFastEMA);
   IndicatorRelease(handleSlowEMA);
   IndicatorRelease(handleRSI);
   IndicatorRelease(handleATR);
   IndicatorRelease(handleLongATR);
    IndicatorRelease(handleCustomTrend);
    IndicatorRelease(handleMomentum);
   ReleaseONNXModel();
}

void OnTick()
{
   MqlDateTime dt;
   TimeCurrent(dt);
   datetime todayStart=StringToTime(
      StringFormat("%04d.%02d.%02d 00:00",dt.year,dt.mon,dt.day));

   if(todayStart!=lastDayCheck)
   {
      lastDayCheck=todayStart;
      dailyLimitReached=false;
   }

   double dailyPnL=GetDailyProfit(todayStart)+GetFloatingProfit();
   if(!dailyLimitReached &&
      (dailyPnL>=DailyProfitTarget || dailyPnL<=-DailyMaxLoss))
   {
      dailyLimitReached=true;
      CloseAllPositions();
      PrintFormat("Daily limit hit. Net P&L: $%.2f.",dailyPnL);
      return;
   }
   if(dailyLimitReached)
      return;

   if(UseBreakEven)
      ManageBreakEven();

   datetime currentBarTime=iTime(_Symbol,_Period,0);
   if(currentBarTime==0 || currentBarTime==lastBarTime)
      return;
   if(CountOpenPositions()>0)
      return;

   double spreadUSD=SymbolInfoDouble(_Symbol,SYMBOL_ASK)-
                    SymbolInfoDouble(_Symbol,SYMBOL_BID);
   if(spreadUSD>MaxSpreadUSD)
      return;
   if(UseSessionFilter && !IsWithinTradingHours(dt))
      return;
   if(UseNewsPause && IsNewsPauseWindow(dt))
      return;
   if(UseEconomicCalendarFilter && IsEconomicCalendarPause(TimeTradeServer()))
      return;

double fastEMA[7],slowEMA[7],rsi[1],atr[1],longATR[1];
    ArraySetAsSeries(fastEMA,true);
    ArraySetAsSeries(slowEMA,true);
    ArraySetAsSeries(rsi,true);
    ArraySetAsSeries(atr,true);
    ArraySetAsSeries(longATR,true);

    if(CopyBuffer(handleFastEMA,0,1,7,fastEMA)!=7 ||
       CopyBuffer(handleSlowEMA,0,1,7,slowEMA)!=7 ||
       CopyBuffer(handleRSI,0,1,1,rsi)!=1 ||
       CopyBuffer(handleATR,0,1,1,atr)!=1 ||
       CopyBuffer(handleLongATR,0,1,1,longATR)!=1)
       return;
    UpdateDynamicConfig(atr[0]);

    double customTrend[2];
    ArraySetAsSeries(customTrend,true);
    if(CopyBuffer(handleCustomTrend,0,1,2,customTrend)!=2)
       return;

    double momentum[1];
    ArraySetAsSeries(momentum,true);
    if(CopyBuffer(handleMomentum,0,1,1,momentum)!=1)
       return;

    double close1=iClose(_Symbol,_Period,1);
    if(close1==0.0)
       return;

    bool buySignal=fastEMA[2]<=slowEMA[2] &&
                   fastEMA[1]>slowEMA[1] &&
                   rsi[0]>50.0 && rsi[0]<72.0 &&
                   close1>fastEMA[1] &&
                   customTrend[0]>customTrend[1] &&
                   momentum[0]>0.0;
    bool sellSignal=fastEMA[2]>=slowEMA[2] &&
                    fastEMA[1]<slowEMA[1] &&
                    rsi[0]<50.0 && rsi[0]>28.0 &&
                    close1<fastEMA[1] &&
                    customTrend[0]<customTrend[1] &&
                    momentum[0]<0.0;

   double slDistance=atr[0]*ATR_SL_Multiplier;
   double tpDistance=atr[0]*ATR_TP_Multiplier;
   double onnxScore=0.0;
   double tradeRiskPct=RiskPercentPerTrade;

if(buySignal &&
       PassesONNXGate("BUY",fastEMA[1],slowEMA[1],rsi[0],atr[0],
                      fastEMA[6],longATR[0],close1,
                      spreadUSD,dt,customTrend[0],customTrend[1],
                      momentum[0],onnxScore,tradeRiskPct))
       TryEnterBuy(slDistance,tpDistance,tradeRiskPct,todayStart,currentBarTime);
    else if(sellSignal &&
            PassesONNXGate("SELL",fastEMA[1],slowEMA[1],rsi[0],atr[0],
                           fastEMA[6],longATR[0],close1,
                           spreadUSD,dt,customTrend[0],customTrend[1],
                           momentum[0],onnxScore,tradeRiskPct))
       TryEnterSell(slDistance,tpDistance,tradeRiskPct,todayStart,currentBarTime);
}

bool InitONNXModel()
{
   uint flags=ONNXCommonFolder ? ONNX_COMMON_FOLDER : ONNX_DEFAULT;
onnxHandle=OnnxCreate(activeModelFile,flags);
    if(onnxHandle==INVALID_HANDLE)
    {
       PrintFormat("ONNX: failed to load %s (error %d)",
                   activeModelFile,GetLastError());
      return(false);
   }
   if(!OnnxSetInputShape(onnxHandle,0,ONNX_INPUT_SHAPE) ||
      !OnnxSetOutputShape(onnxHandle,0,ONNX_OUTPUT_SHAPE))
   {
      Print("ONNX: failed setting tensor shapes.");
      OnnxRelease(onnxHandle);
      onnxHandle=INVALID_HANDLE;
      return(false);
   }
   return(true);
}

bool PassesONNXGate(const string direction,
                     double fastEma,double slowEma,double rsi,
                     double atr,double fastEma5,double longAtr,double closePrice,
                     double spreadUSD,const MqlDateTime &dt,
                     double customTrend0,double customTrend1,double momentumValue,
                     double &outScore,double &outRiskPct)
{
    outScore=0.0;
    outRiskPct=RiskPercentPerTrade;
    if(!UseONNXModel)
       return(true);

    if(!onnxReady)
    {
       if(!InitONNXModel())
       {
          outRiskPct=ComputeDynamicRiskPercent(0.0,true);
          return(ONNX_FailOpen);
       }
       onnxReady=true;
    }

    double dirFlag=(direction=="BUY") ? 1.0 : -1.0;
    double emaGapPct=(slowEma!=0.0) ?
                     ((fastEma-slowEma)/slowEma)*100.0 : 0.0;
    double rsiNorm=(rsi-50.0)/50.0;
    double atrNorm=(slowEma!=0.0) ? (atr/slowEma)*100.0 : 0.0;
    double maxSpread=MathMax(FeatureMaxSpread,0.01);
    double spreadNorm=spreadUSD/maxSpread;
    double hourNorm=dt.hour/23.0;
    double momSlopeNorm=(atr!=0.0) ? (fastEma-fastEma5)/atr : 0.0;
    double volRegime=(longAtr!=0.0) ?
        MathMax(0.25,MathMin(4.0,atr/longAtr)) : 1.0;
    double spreadTrend=(spreadUSD-lastSpreadUSD)/maxSpread;
    double emaDistancePct=(slowEma!=0.0) ?
        ((closePrice-slowEma)/slowEma)*100.0 : 0.0;

    matrixf x(1,10);
    vectorf y(1);
    x[0,0]=(float)dirFlag;
    x[0,1]=(float)emaGapPct;
    x[0,2]=(float)rsiNorm;
    x[0,3]=(float)atrNorm;
    x[0,4]=(float)spreadNorm;
    x[0,5]=(float)hourNorm;
    x[0,6]=(float)momSlopeNorm;
    x[0,7]=(float)volRegime;
    x[0,8]=(float)spreadTrend;
    x[0,9]=(float)emaDistancePct;

    ResetLastError();
    if(!OnnxRun(onnxHandle,ONNX_NO_CONVERSION,x,y))
    {
       outRiskPct=ComputeDynamicRiskPercent(0.0,true);
       return(ONNX_FailOpen);
    }

    double score=(double)y[0];
    if(!MathIsValidNumber(score))
    {
       outRiskPct=ComputeDynamicRiskPercent(0.0,true);
       return(ONNX_FailOpen);
    }

    score=MathMax(0.0,MathMin(score,1.0));
    outScore=score;

    double trendProb=MathMax(0.0,MathMin(1.0,
       0.5+(customTrend0-customTrend1)/MathMax(MathAbs(customTrend0)+MathAbs(customTrend1),1e-6)));
    double momentumProb=MathMax(0.0,MathMin(1.0,
       0.5+momentumValue/MathMax(MathAbs(momentumValue)+1.0,1e-6)));
    double rsiProb=MathMax(0.0,MathMin(1.0,
       (direction=="BUY") ? (rsi-50.0)/22.0 : (50.0-rsi)/22.0));
    double emaProb=MathMax(0.0,MathMin(1.0,
       (direction=="BUY") ? emaGapPct/2.0 : -emaGapPct/2.0));
    double combinedProb=WeightONNX*score+
                        WeightTrend*trendProb+
                        WeightMomentum*momentumProb+
                        WeightRSI*rsiProb+
                        WeightEMA*emaProb;
    double weightSum=WeightONNX+WeightTrend+WeightMomentum+WeightRSI+WeightEMA;
    if(weightSum>0.0)
       combinedProb/=weightSum;

    lastCombinedProbability=combinedProb;
    lastATR=atr;
    lastSpreadUSD=spreadUSD;
    lastTrendStrength=customTrend0-customTrend1;
    lastMomentumStrength=momentumValue;

    outRiskPct=ComputeDynamicRiskPercent(combinedProb,false);
    return(score>=MinONNXConfidence && combinedProb>=MinCombinedProbability);
}

double ComputeDynamicRiskPercent(double score,bool usedFallback)
{
    if(usedFallback)
       return(MathMax(0.1,MathMin(FallbackRiskPct,MaxRiskPercent)));
    double probability=MathMax(score,lastCombinedProbability);
    double denom=1.0-MinONNXConfidence;
    double t=0.0;
    if(denom>1e-6)
       t=MathMax(0.0,MathMin(1.0,(probability-MinONNXConfidence)/denom));
    double base=MinRiskPercent+t*(MaxRiskPercent-MinRiskPercent);

    double trendBoost=MathMax(0.0,MathMin(0.5,
       MathAbs(lastTrendStrength)/MathMax(MathAbs(lastTrendStrength)+1.0,1e-6)));
    double momentumBoost=MathMax(0.0,MathMin(0.25,
       MathAbs(lastMomentumStrength)/MathMax(MathAbs(lastMomentumStrength)+1.0,1e-6)));
    double spreadPressure=MathMax(0.0,MathMin(1.0,
       lastSpreadUSD/MathMax(effectiveMaxSpreadUSD,0.01)));
    double spreadPenalty=0.5*spreadPressure;
    double volatility=lastATR/MathMax(SymbolInfoDouble(_Symbol,SYMBOL_BID),0.0001);
    double volatilityPenalty=MathMax(0.0,MathMin(0.5,volatility*2.0));

    double risk=base*(1.0+trendBoost+momentumBoost)*(1.0-spreadPenalty)/(1.0+volatilityPenalty);
    risk=MathMax(MinRiskPercent,MathMin(MaxRiskPercent,risk));
    return(risk);
}

void ReleaseONNXModel()
{
   if(onnxHandle!=INVALID_HANDLE)
   {
      OnnxRelease(onnxHandle);
      onnxHandle=INVALID_HANDLE;
      onnxReady=false;
   }
}

void TryEnterBuy(double slDistance,double tpDistance,
                 double riskPct,datetime todayStart,datetime barTime)
{
   bool budgetOk=false;
   double lot=CalculateLotSize(slDistance,riskPct,todayStart,budgetOk);
   if(!budgetOk || lot<=0.0)
      return;

   double ask=SymbolInfoDouble(_Symbol,SYMBOL_ASK);
   double sl=NormalizeDouble(ask-slDistance,_Digits);
   double tp=NormalizeDouble(ask+tpDistance,_Digits);
   if(IsStopLevelValid(ORDER_TYPE_BUY,ask,sl,tp) &&
      trade.Buy(lot,_Symbol,ask,sl,tp,
                StringFormat("GoldSwing Buy %.1f%%",riskPct)))
      lastBarTime=barTime;
}

void TryEnterSell(double slDistance,double tpDistance,
                  double riskPct,datetime todayStart,datetime barTime)
{
   bool budgetOk=false;
   double lot=CalculateLotSize(slDistance,riskPct,todayStart,budgetOk);
   if(!budgetOk || lot<=0.0)
      return;

   double bid=SymbolInfoDouble(_Symbol,SYMBOL_BID);
   double sl=NormalizeDouble(bid+slDistance,_Digits);
   double tp=NormalizeDouble(bid-tpDistance,_Digits);
   if(IsStopLevelValid(ORDER_TYPE_SELL,bid,sl,tp) &&
      trade.Sell(lot,_Symbol,bid,sl,tp,
                 StringFormat("GoldSwing Sell %.1f%%",riskPct)))
      lastBarTime=barTime;
}

bool IsStopLevelValid(long type,double price,double sl,double tp)
{
   long stopLevelPoints=SymbolInfoInteger(_Symbol,SYMBOL_TRADE_STOPS_LEVEL);
   double minimumDistance=(stopLevelPoints+StopLevelPadding)*_Point;
   if(type==ORDER_TYPE_BUY)
      return((price-sl)>=minimumDistance && (tp-price)>=minimumDistance);
   return((sl-price)>=minimumDistance && (price-tp)>=minimumDistance);
}

double CalculateLotSize(double slDistance,double riskPercent,
                        datetime todayStart,bool &outBudgetOk)
{
   outBudgetOk=true;
   double balance=AccountInfoDouble(ACCOUNT_BALANCE);
   double riskAmount=balance*(riskPercent/100.0);
   double dailyPnL=GetDailyProfit(todayStart)+GetFloatingProfit();
   double remainingBudget=DailyMaxLoss+dailyPnL;

   if(remainingBudget<=0.0)
   {
      outBudgetOk=false;
      return(0.0);
   }
   if(riskAmount>remainingBudget)
      riskAmount=remainingBudget;

   double lot;
   if(FixedLotSize>0.0)
      lot=FixedLotSize;
   else
   {
      double tickValue=SymbolInfoDouble(_Symbol,SYMBOL_TRADE_TICK_VALUE);
      double tickSize=SymbolInfoDouble(_Symbol,SYMBOL_TRADE_TICK_SIZE);
      if(tickSize<=0.0 || tickValue<=0.0 || slDistance<=0.0)
         lot=SymbolInfoDouble(_Symbol,SYMBOL_VOLUME_MIN);
      else
         lot=riskAmount/(slDistance/tickSize*tickValue);
   }

   double normLot=NormalizeLot(lot);
   double tickValue=SymbolInfoDouble(_Symbol,SYMBOL_TRADE_TICK_VALUE);
   double tickSize=SymbolInfoDouble(_Symbol,SYMBOL_TRADE_TICK_SIZE);
   if(tickSize>0.0 && tickValue>0.0 &&
      slDistance/tickSize*tickValue*normLot>remainingBudget)
   {
      outBudgetOk=false;
      return(0.0);
   }
   return(normLot);
}

double NormalizeLot(double lot)
{
   double minLot=SymbolInfoDouble(_Symbol,SYMBOL_VOLUME_MIN);
   double maxLot=SymbolInfoDouble(_Symbol,SYMBOL_VOLUME_MAX);
   double lotStep=SymbolInfoDouble(_Symbol,SYMBOL_VOLUME_STEP);
   if(lotStep<=0.0)
      return(0.0);
   lot=MathFloor(lot/lotStep)*lotStep;
   lot=MathMax(minLot,MathMin(lot,maxLot));
   return(NormalizeDouble(lot,8));
}

void ManageBreakEven()
{
   for(int i=PositionsTotal()-1;i>=0;i--)
   {
      ulong ticket=PositionGetTicket(i);
      if(!PositionSelectByTicket(ticket))
         continue;
      if(PositionGetString(POSITION_SYMBOL)!=_Symbol ||
         PositionGetInteger(POSITION_MAGIC)!=MagicNumber)
         continue;

      long type=PositionGetInteger(POSITION_TYPE);
      double openPrice=PositionGetDouble(POSITION_PRICE_OPEN);
      double currentSL=PositionGetDouble(POSITION_SL);
      double currentTP=PositionGetDouble(POSITION_TP);
      double bid=SymbolInfoDouble(_Symbol,SYMBOL_BID);
      double ask=SymbolInfoDouble(_Symbol,SYMBOL_ASK);

      if(type==POSITION_TYPE_BUY &&
         currentSL<openPrice &&
         bid-openPrice>=openPrice-currentSL)
      {
         trade.PositionModify(ticket,
            NormalizeDouble(openPrice+10.0*_Point,_Digits),currentTP);
      }
      else if(type==POSITION_TYPE_SELL &&
              currentSL>openPrice &&
              openPrice-ask>=currentSL-openPrice)
      {
         trade.PositionModify(ticket,
            NormalizeDouble(openPrice-10.0*_Point,_Digits),currentTP);
      }
   }
}

bool IsWithinTradingHours(const MqlDateTime &dt)
{
   if(StartHour<=EndHour)
      return(dt.hour>=StartHour && dt.hour<EndHour);
   return(dt.hour>=StartHour || dt.hour<EndHour);
}

bool IsNewsPauseWindow(const MqlDateTime &dt)
{
   int currentMin=dt.hour*60+dt.min;
   int startMin=NewsPauseStartHour*60+NewsPauseStartMin;
   int endMin=NewsPauseEndHour*60+NewsPauseEndMin;
   if(startMin<=endMin)
      return(currentMin>=startMin && currentMin<=endMin);
   return(currentMin>=startMin || currentMin<=endMin);
}

bool IsEconomicCalendarPause(datetime now)
{
   if(!UseEconomicCalendarFilter)
      return(false);
   if(calendarFilterDisabled && now<calendarRetryTime)
      return(false);

   if(CalendarPauseMinutesBefore<0 || CalendarPauseMinutesAfter<0)
      return(true);

   MqlCalendarValue values[];
   datetime from=now-CalendarPauseMinutesBefore*60;
   datetime to=now+CalendarPauseMinutesAfter*60;
   ResetLastError();
   int count=CalendarValueHistory(values,from,to,"",EconomicCalendarCurrency);
   if(count<0)
   {
       int error=GetLastError();
       if(now-lastCalendarErrorLog>=60)
       {
          PrintFormat("Economic calendar query failed (error %d).",error);
          lastCalendarErrorLog=now;
       }
       calendarFilterDisabled=true;
       calendarRetryTime=now+3600;
       return(false);
   }

   for(int i=0;i<count;i++)
   {
      MqlCalendarEvent event;
      if(!CalendarEventById(values[i].event_id,event))
      {
         int error=GetLastError();
         if(now-lastCalendarErrorLog>=60)
         {
            PrintFormat("Economic calendar event lookup failed (error %d).",error);
            lastCalendarErrorLog=now;
         }
         if(CalendarFailClosed)
            return(true);
         continue;
      }
       if(event.importance>=MinimumCalendarImportance)
          return(true);
    }
    calendarFilterDisabled=false;
    return(false);
}

int CountOpenPositions()
{
   int count=0;
   for(int i=PositionsTotal()-1;i>=0;i--)
   {
      ulong ticket=PositionGetTicket(i);
      if(PositionSelectByTicket(ticket) &&
         PositionGetString(POSITION_SYMBOL)==_Symbol &&
         PositionGetInteger(POSITION_MAGIC)==MagicNumber)
         count++;
   }
   return(count);
}

double GetFloatingProfit()
{
   double profit=0.0;
   for(int i=PositionsTotal()-1;i>=0;i--)
   {
      ulong ticket=PositionGetTicket(i);
      if(PositionSelectByTicket(ticket) &&
         PositionGetString(POSITION_SYMBOL)==_Symbol &&
         PositionGetInteger(POSITION_MAGIC)==MagicNumber)
         profit+=PositionGetDouble(POSITION_PROFIT)+
                 PositionGetDouble(POSITION_SWAP);
   }
   return(profit);
}

double GetDailyProfit(datetime todayStart)
{
   if(!HistorySelect(todayStart,TimeCurrent()))
      return(0.0);
   double profit=0.0;
   for(int i=HistoryDealsTotal()-1;i>=0;i--)
   {
      ulong ticket=HistoryDealGetTicket(i);
      if(ticket>0 &&
         HistoryDealGetString(ticket,DEAL_SYMBOL)==_Symbol &&
         HistoryDealGetInteger(ticket,DEAL_MAGIC)==MagicNumber &&
         HistoryDealGetInteger(ticket,DEAL_ENTRY)==DEAL_ENTRY_OUT)
      {
         profit+=HistoryDealGetDouble(ticket,DEAL_PROFIT)+
                 HistoryDealGetDouble(ticket,DEAL_COMMISSION)+
                 HistoryDealGetDouble(ticket,DEAL_SWAP);
      }
   }
   return(profit);
}

void CloseAllPositions()
{
   for(int i=PositionsTotal()-1;i>=0;i--)
   {
      ulong ticket=PositionGetTicket(i);
      if(PositionSelectByTicket(ticket) &&
         PositionGetString(POSITION_SYMBOL)==_Symbol &&
         PositionGetInteger(POSITION_MAGIC)==MagicNumber)
         trade.PositionClose(ticket);
   }
}

double OnTester(){
   double profit=TesterStatistics(STAT_PROFIT);
   double dd=TesterStatistics(STAT_EQUITY_DDREL_PERCENT);
   if(dd<=0) dd=1;
   return profit/dd;
}


void UpdateDynamicConfig(double atr)
{
   double volatilityFactor=MathMax(1.0, atr / MathMax(SymbolInfoDouble(_Symbol, SYMBOL_BID), 0.0001));
   effectiveMaxSpreadUSD=MathMax(MaxSpreadUSD, MaxSpreadUSD * MathMin(2.0, volatilityFactor));
}

