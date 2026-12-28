#property copyright "Custom MQL5 Strategy"
#property version   "2.11"
#property strict

#include <Trade\Trade.mqh>
CTrade trade;

input group "=== Capital & Daily Targets ==="
input double DailyProfitTarget=100.0;
input double DailyMaxLoss=150.0;
input double RiskPercentPerTrade=2.0;
input double FixedLotSize=0.0;

input group "=== Strategy Parameters (M15/H1) ==="
input int FastEMA_Period=21;
input int SlowEMA_Period=50;
input int RSI_Period=14;
input int ATR_Period=14;
input double ATR_SL_Multiplier=1.5;
input double ATR_TP_Multiplier=3.0;
input bool UseBreakEven=true;
input bool UseExternalKillSwitch=true;

input group "=== Safety & Execution Filters ==="
input double MaxSpreadUSD=0.60;
input int MagicNumber=4000100;
input int SlippagePoints=30;
input double StopLevelPadding=1.0;
input bool VerboseDebugLogs=true;

input group "=== Session & News Filters (Server Time) ==="
input bool UseSessionFilter=true;
input int StartHour=9;
input int EndHour=18;
input bool UseNewsPause=true;
input int NewsPauseStartHour=15;
input int NewsPauseStartMin=15;
input int NewsPauseEndHour=15;
input int NewsPauseEndMin=45;
input bool UseEconomicCalendarFilter=true;
input string EconomicCalendarCurrency="USD";
input int CalendarPauseMinutesBefore=30;
input int CalendarPauseMinutesAfter=30;
input ENUM_CALENDAR_EVENT_IMPORTANCE MinimumCalendarImportance=CALENDAR_IMPORTANCE_HIGH;
input bool CalendarFailClosed=false;

input group "=== ONNX AI Gate & Dynamic Sizing ==="
input bool UseONNXModel=true;
input string ONNXModelFile="gold_swing_model.onnx";
input bool ONNXCommonFolder=false;
input double MinONNXConfidence=0.60;
input bool ONNX_FailOpen=false;
input double MinRiskPercent=1.0;
input double MaxRiskPercent=2.5;
input double FallbackRiskPct=1.0;

int handleFastEMA=INVALID_HANDLE;
int handleSlowEMA=INVALID_HANDLE;
int handleRSI=INVALID_HANDLE;
int handleATR=INVALID_HANDLE;
long onnxHandle=INVALID_HANDLE;
bool onnxReady=false;
datetime lastBarTime=0;
datetime lastDayCheck=0;
bool dailyLimitReached=false;
datetime lastCalendarErrorLog=0;
datetime lastOnnxErrorLog=0;
datetime lastSkipLog=0;
datetime lastDiagnosticBarTime=0;
bool calendarFilterDisabled=false;
datetime calendarRetryTime=0;

const long ONNX_INPUT_SHAPE[]={1,6};
const long ONNX_OUTPUT_SHAPE[]={1,1};

int OnInit()
{
   trade.SetExpertMagicNumber(MagicNumber);
   trade.SetDeviationInPoints(SlippagePoints);
   trade.SetAsyncMode(false);

   if(DailyMaxLoss<=0.0 || DailyProfitTarget<0.0 ||
      RiskPercentPerTrade<=0.0 || FixedLotSize<0.0 ||
      MaxSpreadUSD<=0.0 || StopLevelPadding<0.0 ||
      ATR_SL_Multiplier<=0.0 || ATR_TP_Multiplier<=0.0 ||
      RSI_Period<=0 || ATR_Period<=0 ||
      MinONNXConfidence<0.0 || MinONNXConfidence>1.0 ||
      MinRiskPercent<=0.0 || MaxRiskPercent>100.0 ||
      MaxRiskPercent<MinRiskPercent || FallbackRiskPct<0.0 ||
      CalendarPauseMinutesBefore<0 || CalendarPauseMinutesAfter<0 ||
      StartHour<0 || StartHour>23 || EndHour<0 || EndHour>23 ||
      NewsPauseStartHour<0 || NewsPauseStartHour>23 ||
      NewsPauseEndHour<0 || NewsPauseEndHour>23 ||
      NewsPauseStartMin<0 || NewsPauseStartMin>59 ||
      FastEMA_Period<=0 || SlowEMA_Period<=0 || FastEMA_Period>=SlowEMA_Period ||
      NewsPauseEndMin<0 || NewsPauseEndMin>59)
      return(INIT_PARAMETERS_INCORRECT);

   handleFastEMA=iMA(_Symbol,_Period,FastEMA_Period,0,MODE_EMA,PRICE_CLOSE);
   handleSlowEMA=iMA(_Symbol,_Period,SlowEMA_Period,0,MODE_EMA,PRICE_CLOSE);
   handleRSI=iRSI(_Symbol,_Period,RSI_Period,PRICE_CLOSE);
   handleATR=iATR(_Symbol,_Period,ATR_Period);

   if(handleFastEMA==INVALID_HANDLE || handleSlowEMA==INVALID_HANDLE ||
      handleRSI==INVALID_HANDLE || handleATR==INVALID_HANDLE)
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
   ReleaseONNXModel();
}

void OnTick()
{
   datetime serverNow=TimeTradeServer();
   if(serverNow==0)
      serverNow=TimeCurrent();

   MqlDateTime dt;
   TimeToStruct(serverNow,dt);
   datetime todayStart=StringToTime(
      StringFormat("%04d.%02d.%02d 00:00",dt.year,dt.mon,dt.day));

   if(todayStart!=lastDayCheck)
   {
      lastDayCheck=todayStart;
      dailyLimitReached=false;
   }

   bool historyAvailable=false;
   double dailyPnL=GetDailyProfit(todayStart,serverNow,historyAvailable)+
                   GetFloatingProfit();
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
   if(UseExternalKillSwitch && IsExternalKillSwitchLocked())
      return;
   if(!historyAvailable)
      return;

   datetime currentBarTime=iTime(_Symbol,_Period,0);
   if(currentBarTime==0 || currentBarTime==lastBarTime)
      return;
   if(CountOpenPositions()>0)
      return;

   double spreadUSD=SymbolInfoDouble(_Symbol,SYMBOL_ASK)-
                    SymbolInfoDouble(_Symbol,SYMBOL_BID);
   if(spreadUSD>MaxSpreadUSD)
   {
      LogSkipThrottled(StringFormat("Spread %.5f > MaxSpreadUSD %.5f",
                                    spreadUSD,MaxSpreadUSD));
      return;
   }
   if(UseSessionFilter && !IsWithinTradingHours(dt))
   {
      LogSkipThrottled(StringFormat("Outside session (%02d:00)",dt.hour));
      return;
   }
   if(UseNewsPause && IsNewsPauseWindow(dt))
   {
      LogSkipThrottled("In manual news pause window");
      return;
   }
   if(UseEconomicCalendarFilter && IsEconomicCalendarPause(serverNow))
   {
      LogSkipThrottled("Paused by economic calendar filter");
      return;
   }

   double fastEMA[3],slowEMA[3],rsi[1],atr[1];
   ArraySetAsSeries(fastEMA,true);
   ArraySetAsSeries(slowEMA,true);
   ArraySetAsSeries(rsi,true);
   ArraySetAsSeries(atr,true);

   ResetLastError();
   if(CopyBuffer(handleFastEMA,0,1,3,fastEMA)!=3 ||
      CopyBuffer(handleSlowEMA,0,1,3,slowEMA)!=3 ||
      CopyBuffer(handleRSI,0,1,1,rsi)!=1 ||
      CopyBuffer(handleATR,0,1,1,atr)!=1)
   {
      LogSkipThrottled(StringFormat("Indicator data unavailable (error=%d)",
                                    GetLastError()));
      return;
   }

   double close1=iClose(_Symbol,_Period,1);
   if(close1==0.0)
   {
      LogSkipThrottled("Closed-bar price unavailable");
      return;
   }

   bool buySignal=fastEMA[2]<=slowEMA[2] &&
                  fastEMA[1]>slowEMA[1] &&
                  rsi[0]>50.0 && rsi[0]<72.0 &&
                  close1>fastEMA[1];
   bool sellSignal=fastEMA[2]>=slowEMA[2] &&
                   fastEMA[1]<slowEMA[1] &&
                   rsi[0]<50.0 && rsi[0]>28.0 &&
                   close1<fastEMA[1];

   if(VerboseDebugLogs && currentBarTime!=lastDiagnosticBarTime)
   {
      PrintFormat("[SIGNAL %s %s] spreadUSD=%.5f buySignal=%s sellSignal=%s",
                  _Symbol,EnumToString(_Period),spreadUSD,
                  buySignal ? "true" : "false",
                  sellSignal ? "true" : "false");
      lastDiagnosticBarTime=currentBarTime;
   }

   double slDistance=atr[0]*ATR_SL_Multiplier;
   double tpDistance=atr[0]*ATR_TP_Multiplier;
   double onnxScore=0.0;
   double tradeRiskPct=RiskPercentPerTrade;

   if(buySignal)
   {
      if(PassesONNXGate("BUY",fastEMA[1],slowEMA[1],rsi[0],atr[0],
                        spreadUSD,dt,onnxScore,tradeRiskPct))
         TryEnterBuy(slDistance,tpDistance,tradeRiskPct,todayStart,serverNow,
                     currentBarTime);
      else
         LogSkipThrottled(StringFormat("BUY blocked by ONNX gate (score=%.3f)",
                                       onnxScore));
   }
   else if(sellSignal)
   {
      if(PassesONNXGate("SELL",fastEMA[1],slowEMA[1],rsi[0],atr[0],
                        spreadUSD,dt,onnxScore,tradeRiskPct))
         TryEnterSell(slDistance,tpDistance,tradeRiskPct,todayStart,serverNow,
                      currentBarTime);
      else
         LogSkipThrottled(StringFormat("SELL blocked by ONNX gate (score=%.3f)",
                                       onnxScore));
   }
}

void LogSkipThrottled(const string reason)
{
   if(!VerboseDebugLogs)
      return;
   datetime now=TimeCurrent();
   if(lastSkipLog==0 || now-lastSkipLog>=300)
   {
      PrintFormat("[SKIP %s %s] %s",_Symbol,EnumToString(_Period),reason);
      lastSkipLog=now;
   }
}

void LogOnnxErrorThrottled(const string msg)
{
   datetime now=TimeCurrent();
   if(lastOnnxErrorLog==0 || now-lastOnnxErrorLog>=60)
   {
      PrintFormat("ONNX: %s (err=%d)",msg,GetLastError());
      lastOnnxErrorLog=now;
   }
}

bool IsExternalKillSwitchLocked()
{
   int handle=FileOpen("GoldBotKillSwitch.txt",FILE_READ|FILE_TXT|FILE_ANSI);
   if(handle==INVALID_HANDLE)
      return(true);
   string state=FileReadString(handle);
   FileClose(handle);
   int separator=StringFind(state,":");
   if(separator<0 || StringSubstr(state,0,separator)!="ENABLED")
      return(true);
   long heartbeat=StringToInteger(StringSubstr(state,separator+1));
   long now=(long)TimeLocal();
   return(heartbeat<=0 || now-heartbeat>10 || heartbeat-now>5);
}

bool InitONNXModel()
{
   uint flags=ONNXCommonFolder ? ONNX_COMMON_FOLDER : ONNX_DEFAULT;
   ResetLastError();
   onnxHandle=OnnxCreate(ONNXModelFile,flags);
   if(onnxHandle==INVALID_HANDLE)
   {
      LogOnnxErrorThrottled(StringFormat("failed to load %s",ONNXModelFile));
      return(false);
   }
   ResetLastError();
   if(!OnnxSetInputShape(onnxHandle,0,ONNX_INPUT_SHAPE) ||
      !OnnxSetOutputShape(onnxHandle,0,ONNX_OUTPUT_SHAPE))
   {
      LogOnnxErrorThrottled("failed setting tensor shapes [1,6] -> [1,1]");
      OnnxRelease(onnxHandle);
      onnxHandle=INVALID_HANDLE;
      return(false);
   }
   return(true);
}

bool PassesONNXGate(const string direction,
                    double fastEma,double slowEma,double rsi,
                    double atr,double spreadUSD,const MqlDateTime &dt,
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
   double spreadNorm=spreadUSD/MathMax(MaxSpreadUSD,0.01);
   double hourNorm=dt.hour/23.0;

   matrixf x(1,6);
   vectorf y(1);
   x[0,0]=(float)dirFlag;
   x[0,1]=(float)emaGapPct;
   x[0,2]=(float)rsiNorm;
   x[0,3]=(float)atrNorm;
   x[0,4]=(float)spreadNorm;
   x[0,5]=(float)hourNorm;

   ResetLastError();
   if(!OnnxRun(onnxHandle,ONNX_NO_CONVERSION,x,y))
   {
      LogOnnxErrorThrottled("OnnxRun failed");
      outRiskPct=ComputeDynamicRiskPercent(0.0,true);
      return(ONNX_FailOpen);
   }

   double score=(double)y[0];
   if(!MathIsValidNumber(score))
   {
      LogOnnxErrorThrottled("OnnxRun returned NaN/Inf");
      outRiskPct=ComputeDynamicRiskPercent(0.0,true);
      return(ONNX_FailOpen);
   }

   score=MathMax(0.0,MathMin(score,1.0));
   outScore=score;
   outRiskPct=ComputeDynamicRiskPercent(score,false);
   if(VerboseDebugLogs)
      PrintFormat("ONNX: score=%.3f threshold=%.3f direction=%s",
                  score,MinONNXConfidence,direction);
   return(score>=MinONNXConfidence);
}

double ComputeDynamicRiskPercent(double score,bool usedFallback)
{
   if(usedFallback)
      return(MathMax(0.1,MathMin(FallbackRiskPct,MaxRiskPercent)));
   double denom=1.0-MinONNXConfidence;
   if(denom<=1e-6)
      return(MaxRiskPercent);
   double t=MathMax(0.0,
                    MathMin(1.0,(score-MinONNXConfidence)/denom));
   return(MinRiskPercent+t*(MaxRiskPercent-MinRiskPercent));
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
                 double riskPct,datetime todayStart,datetime serverNow,
                 datetime barTime)
{
   bool budgetOk=false;
   double lot=CalculateLotSize(slDistance,riskPct,todayStart,serverNow,budgetOk);
   if(!budgetOk || lot<=0.0)
   {
      LogSkipThrottled("BUY rejected by daily risk budget / lot calculation");
      return;
   }

   double ask=SymbolInfoDouble(_Symbol,SYMBOL_ASK);
   double sl=NormalizeDouble(ask-slDistance,_Digits);
   double tp=NormalizeDouble(ask+tpDistance,_Digits);
   if(!IsStopLevelValid(ORDER_TYPE_BUY,ask,sl,tp))
   {
      LogSkipThrottled("BUY rejected by IsStopLevelValid");
      return;
   }
   if(trade.Buy(lot,_Symbol,ask,sl,tp,
                StringFormat("GoldSwing Buy %.1f%%",riskPct)))
      lastBarTime=barTime;
   else
      PrintFormat("BUY failed: retcode=%d (%s)",trade.ResultRetcode(),
                  trade.ResultRetcodeDescription());
}

void TryEnterSell(double slDistance,double tpDistance,
                  double riskPct,datetime todayStart,datetime serverNow,
                  datetime barTime)
{
   bool budgetOk=false;
   double lot=CalculateLotSize(slDistance,riskPct,todayStart,serverNow,budgetOk);
   if(!budgetOk || lot<=0.0)
   {
      LogSkipThrottled("SELL rejected by daily risk budget / lot calculation");
      return;
   }

   double bid=SymbolInfoDouble(_Symbol,SYMBOL_BID);
   double sl=NormalizeDouble(bid+slDistance,_Digits);
   double tp=NormalizeDouble(bid-tpDistance,_Digits);
   if(!IsStopLevelValid(ORDER_TYPE_SELL,bid,sl,tp))
   {
      LogSkipThrottled("SELL rejected by IsStopLevelValid");
      return;
   }
   if(trade.Sell(lot,_Symbol,bid,sl,tp,
                 StringFormat("GoldSwing Sell %.1f%%",riskPct)))
      lastBarTime=barTime;
   else
      PrintFormat("SELL failed: retcode=%d (%s)",trade.ResultRetcode(),
                  trade.ResultRetcodeDescription());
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
                        datetime todayStart,datetime serverNow,
                        bool &outBudgetOk)
{
   outBudgetOk=true;
   double balance=AccountInfoDouble(ACCOUNT_BALANCE);
   double riskAmount=balance*(riskPercent/100.0);
   bool historyAvailable=false;
   double dailyPnL=GetDailyProfit(todayStart,serverNow,historyAvailable)+
                   GetFloatingProfit();
   if(!historyAvailable)
   {
      outBudgetOk=false;
      LogSkipThrottled("Daily history unavailable; refusing new entry");
      return(0.0);
   }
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
      {
         outBudgetOk=false;
         LogSkipThrottled("Lot sizing unavailable: invalid tick value/size or stop distance");
         return(0.0);
      }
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
      return(CalendarFailClosed);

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
       if(lastCalendarErrorLog==0 || now-lastCalendarErrorLog>=60)
       {
          PrintFormat("Economic calendar query failed (error %d).",error);
          lastCalendarErrorLog=now;
       }
       calendarFilterDisabled=true;
       calendarRetryTime=now+3600;
       return(CalendarFailClosed);
   }

   for(int i=0;i<count;i++)
   {
      MqlCalendarEvent event;
      if(!CalendarEventById(values[i].event_id,event))
      {
         int error=GetLastError();
         if(lastCalendarErrorLog==0 || now-lastCalendarErrorLog>=60)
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

double GetDailyProfit(datetime todayStart,datetime serverNow,
                      bool &outHistoryAvailable)
{
   ResetLastError();
   if(!HistorySelect(todayStart,serverNow))
   {
      outHistoryAvailable=false;
      LogSkipThrottled(StringFormat("HistorySelect failed (error=%d)",
                                    GetLastError()));
      return(0.0);
   }
   outHistoryAvailable=true;
   double profit=0.0;
   for(int i=HistoryDealsTotal()-1;i>=0;i--)
   {
      ulong ticket=HistoryDealGetTicket(i);
      if(ticket>0 &&
         HistoryDealGetString(ticket,DEAL_SYMBOL)==_Symbol &&
         HistoryDealGetInteger(ticket,DEAL_MAGIC)==MagicNumber &&
         (HistoryDealGetInteger(ticket,DEAL_ENTRY)==DEAL_ENTRY_OUT ||
          HistoryDealGetInteger(ticket,DEAL_ENTRY)==DEAL_ENTRY_INOUT))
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

