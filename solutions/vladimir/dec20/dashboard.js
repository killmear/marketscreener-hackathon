'use strict'
const offlineData=document.getElementById('sample')?JSON.parse(document.getElementById('sample').textContent):null
if(offlineData){
 document.getElementById('source').hidden=true
 document.getElementById('upload').hidden=true
 document.getElementById('ticker').disabled=true
 document.getElementById('guide').hidden=false
}
const $=id=>document.getElementById(id), txt=(id,v)=>$(id).textContent=v
const times=['1m','5m','15m','1h','4h','1D'], labels=['1м','5м','15м','1ч','4ч','1д']
const fmt=(x,n=8)=>x.toLocaleString('ru-RU',{maximumFractionDigits:n}), pct=x=>fmt(x*100,2)+'%'
const date=(t,long=false)=>new Date(t).toLocaleString('ru-RU',{timeZone:'Europe/Moscow',day:'2-digit',month:'2-digit',year:long?'numeric':undefined,hour:'2-digit',minute:'2-digit'})
const hour=t=>date(t).slice(-5), side=a=>a>0?'Покупка':'Продажа', color=a=>a>0?'up':a<0?'down':''
let D,B=[],pos=0,tf='1m',count=110,timer,tab=0,seq=0,file,hover=-1,from=0,edge=0,replay=false,dx=0,busy=false
function notice(s=''){$('notice').hidden=!s;txt('notice',s)}
function stop(){clearInterval(timer);timer=null;txt('play',pos===B.length-1?'▶ Повтор':'▶ Старт')}
async function load(src='',s='',interval='1m',auto=false){
 const id=++seq
 busy=true;stop();if(!auto)notice('Загружаем данные…')
 try{
 const r=offlineData?null:await fetch('/data?'+new URLSearchParams({src,s,tf:interval}),src==='csv'?{method:'POST',body:file}:{})
 const d=offlineData?offlineData[interval]:await r.json()
 if(id!==seq||auto&&(timer||pos!==B.length-1))return
 if(d.error)throw Error(d.error)
 $('tip').hidden=true;D=d;B=d.bars;tf=interval;pos=B.length-1;edge=pos;replay=false;hover=-1
 if(!auto)count=110
 $('source').value=d.src
 $('basis').hidden=!d.rank
 $('scoreLabel').hidden=!!d.rank
 if(!d.rank)$('basis').value='score'
 for(const k of ['archive','record'])$('source').querySelector('[value='+k+']').disabled=!d[k]
 $('ticker').replaceChildren(...d.symbols.map(x=>new Option(x,x)));$('ticker').value=d.symbol
 $('range').max=pos;preparePeriod(auto)
 $('tf').replaceChildren(...times.map((x,i)=>{
 const b=document.createElement('button');b.textContent=labels[i];b.className=x===tf?'active':''
 b.onclick=()=>{
 if(x===tf)return
 if(['live','record'].includes(D.src)){
 const next=D.archive?'archive':'demo'
 dialog('Сменить источник?', '<p>API передаёт минутные окна. Для '+labels[i]+' откроется '+(D.archive?'осенний архив. Если монеты там нет, выберем AKE.':'учебный ряд DEMO.')+'</p><button id="switch" class="primary">Открыть '+labels[i]+'</button>')
 $('switch').onclick=()=>{$('modal').close();load(next,D.symbol,x)}
 }else load(D.src,D.symbol,x)
 };return b}))
 const feedMessage={EMPTY:'Сейчас API не вернул готовых окон.',NO_UPDATE:'Новых окон пока нет.'}[d.feedStatus]
 notice(feedMessage?feedMessage+' На экране последние полученные данные.':'');stop();render()
 }catch(e){if(id===seq){notice(e.message+' '+(D?'На экране остались предыдущие данные.':''));if(D){$('source').value=D.src;$('ticker').value=D.symbol}}}
 finally{if(seq===id)busy=false}
}
function dialog(title,html){$('info').innerHTML='<h2>'+title+'</h2>'+html;$('file').hidden=true;$('modal').showModal()}
$('help').onclick=()=>dialog('Как читать экран','<p>Задайте период в блоке «Баланс». На старте 1 000 монет и 1 000 денег. Ползунок задаёт порог допуска к сделке. Доля определяет её размер. Кнопка «По графику» выбирает видимый диапазон. На старших интервалах сделки рассчитываются по меткам разворотов.</p><p><b>1. Выберите монету.</b> Каждая свеча показывает движение цены за интервал. Зелёная означает рост, красная — снижение. Тонкие линии показывают максимум и минимум. Столбики внизу — объём.</p><p><b>2. Нажмите на треугольник или запись журнала.</b> Справа появится объяснение на закрытии этой свечи. Синяя линия отмечает выбранную свечу. Масштаб меняют «+» и «−». «Сброс» возвращает исходный вид. Серая полоса отмечает пропуск данных.</p><p><b>3. Запустите повтор.</b> Свечи открываются по одной. В журнале сделок видны виртуальные входы и выходы до выбранного момента. «К концу» возвращает последний кадр.</p><p>'+(offlineData?'В демо используются синтетические свечи и заранее рассчитанные прогнозы.':'Эфир обновляется каждые 35 секунд на последнем кадре.')+' Все часы указаны по Москве. Реальные заявки не отправляются.</p>')
$('upload').onclick=()=>{dialog('Загрузка CSV','<p>Один инструмент, одна строка на минуту. Разделитель — запятая, дроби через точку. Время открытия в миллисекундах Unix, без повторов.</p><code>timestamp,rd_value,open,high,low,close,volume</code><p>До 10 МБ и 100 000 строк. Для прогноза нужно 64 минуты подряд. Файл обрабатывается локально в памяти.</p>');$('file').hidden=false;$('file').value=''}
$('file').onchange=e=>{if(e.target.files.length){file=e.target.files[0];$('modal').close();load('csv')}}
$('source').onchange=e=>load(e.target.value,D?.symbol)
$('ticker').onchange=e=>load(D.src,e.target.value,tf)
function go(i){
 if(!D)return
 pos=Math.max(0,Math.min(B.length-1,i))
 if(pos===B.length-1)replay=false
 if(replay)edge=pos
 hover=-1;$('tip').hidden=true;stop();render()}
$('range').oninput=e=>go(+e.target.value)
$('end').onclick=()=>go(B.length-1)
$('step').onclick=()=>go(pos+1)
$('play').onclick=()=>{
 if(!D||timer)return stop()
 if(pos===B.length-1)pos=startTime===null?0:Math.max(0,B.findIndex(r=>r[0]>=startTime))
 replay=true;edge=pos;hover=-1;$('tip').hidden=true;txt('play','Ⅱ Пауза');render()
 timer=setInterval(()=>{if(pos<B.length-1)pos++;edge=pos;if(pos===B.length-1){replay=false;stop()}render()},800)
}
$('reset').onclick=()=>{startTime=null;count=110;go(B.length-1)}
$('plus').onclick=()=>{count=Math.max(20,Math.min(count,B.length)-25);render()}
$('minus').onclick=()=>{count=Math.min(300,count+25);render()}
Array.from($('tabs').children).forEach((b,i)=>b.onclick=()=>{tab=i;logs()})
function missingReason(r){
 const message={
  LOW_LIQUIDITY:'В окне из '+D.length+' свечей больше половины без объёма. Модель пропускает такое окно.',
  WARMUP:'Идёт накопление истории. Для прогноза нужно '+D.length+' полных свечей подряд.',
  GAP:'В истории есть разрыв. После него нужно '+D.length+' полных свечей подряд.',
  UNAVAILABLE:'Для этой свечи прогноз недоступен.',
  STALE:'Окно пришло слишком поздно.',
  NOT_READY:'Данные для прогноза ещё не готовы.',
  INVALID_FEATURES:'В окне есть некорректные данные.'
 }[D.reasons?.[r[0]]]
 if(typeof message==='string')return message
 return ['record','live'].includes(D.src)?'Для этой свечи нет сохранённого ответа. Выберите метку на графике.':'Для расчёта нужно '+D.length+' полных свечей подряд. Проверьте пропуски или выберите меньший интервал.'
}
function explain(r){
 const x=r[6], one=tf==='1m'
 txt('stamp',hour(r[0]+D.step))
 $('rules').textContent='Изменение за 5 свечей описывает прошлое. Продолжение движения предполагается, если направление совпадает с этим изменением и его оценка выше нейтральной. Полоса показывает оценку выбранного класса. '+(one?'Пороги для разворота и направления — '+D.thresholds.slice(0,2).map(pct).join(' и ')+'. Для сигнала оценка по стороне разворота должна достигнуть '+pct(D.thresholds[2])+' и превысить противоположную. Поэтому класс ожидания может иметь больший вес.':'Для каждого прогноза показан класс с наибольшей оценкой.')
 if(!x){$('result').innerHTML='<div class="call"><b>Нет прогноза</b><p>'+missingReason(r)+'</p></div>';return}
 const [a,b,c,p,q,d,reason]=x
 // Compare completed closes only. The five-bar change is context, not a model output.
 const prev=B[pos-5]
 const past=prev&&r[0]-prev[0]===5*D.step?Math.sign(r[4]-prev[4]):null
 const span=one?'5 минут':'5 свечей'
 const horizon=one?'10 минут':tf==='1D'?'3 дня':'10 свечей'
 const history=past===null?'':!past?'За '+span+' цена не изменилась. ':'За '+span+' цена '+(past>0?'выросла':'снизилась')+' с '+fmt(prev[4])+' до '+fmt(r[4])+'. '
 const turn=a>0?'Прогноз модели — разворот вверх от локального минимума.':a<0?'Прогноз модели — разворот вниз от локального максимума.':'Признаков разворота нет.'
 const weak=b!==0&&q[1]>=q[b+1]
 const direction=b>0?'рост':'снижение'

 let outlook='На ближайшие '+horizon+' нет явного прогноза устойчивого движения.'
 if(weak)outlook='Слабый сигнал на '+direction+'. Преобладает нейтральный сценарий.'
 else if(b)outlook=past===b?'Модель прогнозирует продолжение '+(b>0?'роста':'падения')+'.':'Модель ожидает '+(b>0?'устойчивый рост':'устойчивое снижение')+'.'
 const action=reason==='LATE'?'Данные опоздали более чем на две минуты. Вход пропущен.':reason==='ZERO_VOLUME'?'Объём равен нулю. Вход пропущен.':!a?'Без признаков разворота система не открывает новую позицию.':!c?'Модель не подтвердила вход.':c>0?'Сигнал на виртуальную покупку. Эмулятор проверит условия входа.':'Сигнал на виртуальную продажу. Эмулятор проверит условия входа.'
 let html='<div class="call '+(c>0?'buy':c?'sell':'')+'"><b>'+(c?side(c):one?'Нет сигнала':a?'Разворот '+(a>0?'вверх':'вниз'):'Нет разворота')+'</b><p>'+history+outlook+'</p></div>'
 function row(name,v,arr,words,summary,label){
 const score=arr[v+1]
 html+='<div class="model"><div class="row"><b>'+name+'</b><b class="'+color(v)+'">'+(label||words[v+1])+' '+pct(score)+'</b></div><p>'+summary+'</p><div class="meter"><div style="width:'+score*100+'%"></div></div><small>'+words.map((word,i)=>word+' '+pct(arr[i])).join(' · ')+'</small></div>'
 }
 row('1. Разворот',a,p,['Вниз','Нет','Вверх'],turn)
 const detail=weak?'На горизонте '+horizon+' оценка '+(b>0?'роста':'снижения')+' прошла порог '+pct(D.thresholds[1])+', но нейтральный сценарий получил больше.':b?'В следующие '+horizon+' модель ожидает, что большинство свечей закроется '+(b>0?'выше':'ниже')+' '+fmt(r[4])+'.':'Устойчивого движения модель не выделяет.'
 row('2. Направление',b,q,['Вниз','Нейтрально','Вверх'],detail,weak?(b>0?'Слабый сигнал ↑':'Слабый сигнал ↓'):null)
 if(d)row('3. Решение',c,d,['Продажа','Ожидание','Покупка'],c?'Модель дала сигнал на '+(c>0?'покупку.':'продажу.'):action)
 else html+='<p class="muted">Баланс рассчитан по разворотам. Третья модель работает на 1м.</p>'
 const plan=sizing(x,$('portion').value)
 if(plan&&D.rank)html+='<p style="margin-top:8px">Оценка '+pct(plan.score)+' · ранг '+pct(plan.rank)+' среди '+D.rank.n+' сигналов.</p>'
 if(plan&&!plan.allowed)html+='<p style="margin-top:10px"><b>Сделка пропущена.</b> Для входа нужен показатель выше '+$('cutoff').value+'%.</p>'
 else if(plan)html+='<p style="margin-top:10px"><b>Доля по сигналу · '+pct(plan.part)+'</b> '+(plan.side>0?'свободных денег':'оставшихся монет')+'</p>'
 $('result').innerHTML=html
}
let startTime=null
const START=1000,FEE=0.0006
function preparePeriod(auto){
 if(!auto)startTime=null
 $('wallet').hidden=false
 for(const id of ['begin','finish']){
  $(id).replaceChildren(...B.map((r,i)=>new Option(date(r[0]+D.step),i)))
 }
}
$('begin').onchange=e=>{
 const i=+e.target.value
 startTime=B[i][0]
 go(Math.max(i,pos))
}
$('finish').onchange=e=>go(+e.target.value)
$('whole').onclick=()=>{startTime=null;go(B.length-1)}
$('visiblePeriod').onclick=()=>{startTime=B[from][0];go(edge)}
function refreshStrategy(){
 const value=$('cutoff').value
 txt('cutoffValue',value==='100'?'100% · без сделок':'выше '+value+'%')
 if(D){wallet();logs();explain(B[pos])}
}
$('portion').onchange=refreshStrategy
$('basis').onchange=()=>{sweep=null;preview=null;refreshStrategy()}
function useRank(){return !!D?.rank&&$('basis').value==='rank'}
function relativeRank(score){
 if(!D?.rank)return null
 const cut=D.rank.cut
 let lo=0,hi=cut.length
 while(lo<hi){
  const mid=(lo+hi)>>1
  if(cut[mid]<score)lo=mid+1
  else hi=mid
 }
 return lo/100
}
$('cutoff').oninput=refreshStrategy
$('defaultCutoff').onclick=()=>{$('cutoff').value='60';refreshStrategy()}
function sizing(x,mode,limit=+$('cutoff').value){
 const signal=x?.[tf==='1m'?2:0]
 if(!signal)return null
 const score=x[tf==='1m'?5:3][signal+1]
 const rank=relativeRank(score),value=useRank()?rank:score
 return {side:signal,score,rank,value,allowed:value>limit/100,part:mode==='auto'?score:Number(mode)}
}
function describe(o){
 return date(o.time)+' · '+side(o.side)+' · оценка '+pct(o.score)+(o.rank===null?'':' · ранг '+pct(o.rank))+(o.allowed?' · доля '+pct(o.part):'')+' · '+o.msg
}
function simulate(bars,first,last,mode='auto',limit=+$('cutoff').value,summary=false){
 const base=bars[first][4]
 let units=START,cash=START,filled=0
 const events=[],orders=new Map()
 for(let i=first;i<=last;i++){
  const [t,,,,raw,volume,x]=bars[i]
  const price=raw/base
  for(const order of orders.get(t)||[]){
   if(!volume){order.msg='На свече исполнения нет объёма';continue}
   if(tf==='1m'&&!x){order.msg='Нет прогноза на свече исполнения. '+missingReason(bars[i]);continue}
   if(tf==='1m'&&x[6]==='LATE'){order.msg='Окно исполнения опоздало более чем на две минуты';continue}
   if(order.side<0&&!units){order.msg='Все монеты уже проданы';continue}
   if(order.side>0&&!cash){order.msg='Нет денег для покупки';continue}
   const part=order.part
   const before=units
   if(order.side<0){cash+=units*part*price*(1-FEE);units*=1-part}
   else{units+=cash*part*(1-FEE)/price;cash*=1-part}
   order.executed=true;filled++
   if(!summary)order.msg='Исполнено '+fmt(Math.abs(units-before),5)+' ед. в '+date(t+D.step)+' по '+fmt(price)+' · остаток '+fmt(units,4)+' ед. и '+fmt(cash)+' в деньгах'
  }
  const signal=sizing(x,mode,limit)
  if(!signal)continue
  const target=tf==='1m'?(Math.floor(x[7]/60000)+1)*60000:t+D.step
  if(summary&&!signal.allowed)continue
  const order={...signal,index:i,time:t+D.step,msg:target>bars[last][0]?'Исполнение за пределами периода':'Пропуск данных'}
  if(!summary)events.push(order)
  if(!order.allowed){order.msg="Пропуск · показатель не выше "+limit+"%";continue}
  if(!orders.has(target))orders.set(target,[])
  orders.get(target).push(order)
 }
 const rate=bars[last][4]/base
 return {units,cash,filled,events,rate,total:units*rate+cash}
}
const plot=$('profitChart')
let sweep,preview=null
const signed=v=>(v>0?'+':'')+fmt(v,2)
function profitCurve(first,last,mode){
 if(!sweep||sweep.bars!==B||first!==sweep.first||last!==sweep.last||mode!==sweep.mode){
  // Only crossing a signal score can change the set of eligible trades.
  const changes=new Set([0])
  for(let i=first;i<=last;i++){
   const signal=sizing(B[i][6],mode,0)
   if(signal)changes.add(Math.ceil(Number((signal.value*100).toFixed(10))))
  }
  let previous
  const values=Array.from({length:101},(_,limit)=>{
   if(!changes.has(limit))return previous
   const r=simulate(B,first,last,mode,limit,true)
   return previous={gain:r.total-2*START,n:r.filled}
  })
  const best=values.reduce((k,r,i)=>r.gain>values[k].gain?i:k,0)
  sweep={bars:B,first,last,mode,values,best}
  preview=null
 }
 drawProfit()
}
function drawProfit(){
 if(!sweep||!plot.clientWidth)return
 const {values,best,first,last}=sweep,hold=values[100].gain
 const w=plot.clientWidth,left=62,right=w-20,width=right-left
 const gains=values.map(r=>r.gain),min=Math.min(0,...gains),max=Math.max(0,...gains)
 const span=max-min||2,low=min-span*.08,high=max+span*.08
 const X=i=>left+width*i/100,Y=v=>173-155*(v-low)/(high-low)
 const selected=+$('cutoff').value,k=preview??selected
 const r=values[k]
 txt('profitPeriod',D.symbol+' · '+labels[times.indexOf(tf)]+' · '+date(B[first][0]+D.step)+' — '+date(B[last][0]+D.step)+' МСК')
 txt('holdResult','┄ Без сделок '+signed(hold))
 txt('profitInfo',k+'% · '+signed(r.gain)+' денег · к хранению '+signed(r.gain-hold)+' · сделок '+r.n)
 txt('comparison','При пороге '+best+'% из 2 000 получилось бы '+fmt(2000+gains[best],2)+'. Разница с хранением монет '+signed(gains[best]-hold)+'.')
 txt('peak',max===min||Math.max(...gains)===Math.min(...gains)?'Все пороги равны':'Выбрать порог '+best+'% · максимум за период '+signed(gains[best])+' денег')
 $('peak').disabled=Math.max(...gains)===Math.min(...gains)
 let svg='<g font-size="12" fill="#53627d">'
 for(let i=0;i<5;i++){
  const v=low+(high-low)*i/4,y=Y(v)
  svg+='<path stroke="#e4e9f1" d="M'+left+' '+y+'H'+right+'"/><text text-anchor="end" x="'+(left-7)+'" y="'+(y+4)+'">'+fmt(v,1)+'</text>'
 }
 for(let i=0;i<=100;i+=w<600?25:10)svg+='<text text-anchor="middle" x="'+X(i)+'" y="196">'+i+'%</text>'
 const path=gains.map((v,i)=>i?'H'+X(i)+'V'+Y(v):'M'+left+' '+Y(v)).join('')
 svg+='<path fill="#305bed10" d="'+path+'V'+Y(hold)+'H'+left+'Z"/><path stroke="#aab5c5" d="M'+left+' '+Y(0)+'H'+right+'"/><path stroke="#305bed" stroke-width="2.5" fill="none" d="'+path+'"/><path stroke="#65758d" stroke-width="1.5" stroke-dasharray="6 5" d="M'+left+' '+Y(hold)+'H'+right+'"/>'
 for(const i of new Set([selected,k])){
  const c=i===selected?'#305bed':'#162544'
  svg+='<path stroke="'+c+'" stroke-dasharray="3 3" d="M'+X(i)+' 10V177"/><circle fill="'+c+'" stroke="white" stroke-width="2" cx="'+X(i)+'" cy="'+Y(gains[i])+'" r="5"/>'
 }
 plot.innerHTML=svg+'</g>'
}
function thresholdAt(e){return Math.max(0,Math.min(100,Math.round((e.clientX-plot.getBoundingClientRect().left-62)*100/(plot.clientWidth-82))))}
function selectLimit(n){preview=null;$('cutoff').value=n;refreshStrategy()}
plot.onpointermove=e=>{const n=thresholdAt(e);if(n!==preview){preview=n;drawProfit()}}
plot.onpointerleave=()=>{preview=null;drawProfit()}
plot.onclick=e=>selectLimit(thresholdAt(e))
$('peak').onclick=()=>selectLimit(sweep.best)
new ResizeObserver(drawProfit).observe(plot)
function wallet(){
 if(startTime!==null&&startTime>B[pos][0])startTime=B[pos][0]
 const first=startTime===null?0:B.findIndex(r=>r[0]>=startTime)
 profitCurve(first,pos,$('portion').value)
 $('begin').value=first;$('finish').value=pos
 const {units,cash,filled,events,total,rate}=simulate(B,first,pos,$('portion').value)
 const diff=total-2*START,sign=diff>0?'+':'',symbol=' '+D.symbol
 txt('portfolio','Баланс · '+D.symbol)
 txt('strategy',tf==='1m'?'1м · Итоговые сигналы третьей модели.':labels[times.indexOf(tf)]+' · По разворотам первой модели. ▲ Покупка, ▼ продажа по закрытию следующей свечи.')
 txt('initial',fmt(START)+symbol)
 txt('finalQty',fmt(units,4)+symbol)
 txt('cashEnd','+ '+fmt(cash,4)+' денег')
 txt('valueEnd','Итого '+fmt(total,4))
 txt('diff',sign+fmt(diff,4)+' ('+sign+pct(diff/(2*START))+')')
 $('diff').className=color(diff)
 txt('filled',events.length)
 const buys=events.filter(o=>o.executed&&o.side>0).length
 txt('trades',filled)
 txt('breakdown','Покупок '+buys+' · Продаж '+(filled-buys))
 if($('portion').value==='auto')$('strategy').textContent+=' Доля сделки равна оценке сигнала.'
 const blocked=events.filter(o=>!o.allowed).length
 const allFiltered=events.length>0&&blocked===events.length
 const maxScore=events.reduce((max,e)=>Math.max(max,e.value),0)
 txt('profitTitle',useRank()?'Изменение капитала по рангу сигнала':'Изменение капитала по порогу оценки')
 $('rankNote').hidden=!D.rank
 if(D.rank)txt('rankNote',useRank()?'Ранг сравнивает оценку с '+D.rank.n+' сигналами от '+D.rank.date+' с шагом в один процентиль. Ранг 80% означает, что около 80% опорных оценок ниже. Это не вероятность успеха. Доля «По уверенности» использует исходную оценку.':'Фильтр сравнивает порог с оценкой совпадения разворота и направления. Для сравнения по силе выберите «Порог по рангу».')
 const pending=events.length-blocked-filled
 txt('skipSummary',allFiltered?'Все сигналы ниже порога или равны ему. Максимум за период '+pct(maxScore)+', порог выше '+$('cutoff').value+'%.':pending?'Без исполнения после фильтра — '+pending+'. Подробности ниже в «Как считали».':!events.length?'В выбранном периоде нет сигналов.':'')
 $('skipSummary').hidden=!$('skipSummary').textContent
 txt('blocked','По порогу пропущено '+blocked)
 txt('balance','Цена в расчёте 1 → '+fmt(rate,5)+'. Без сделок капитал составил бы '+fmt(START*(1+rate),4)+'. '+(!filled?'Сделок нет. Изменение капитала зависит только от цены монет.':'Комиссии учтены.'))
 $('ledger').replaceChildren(...events.map(o=>{
  const line=document.createElement('div')
  line.textContent=describe(o)
  return line
 }))
}
function logs(){
 if(!D)return
 $('tabs').children[2].hidden=tf!=='1m'
 if(tab===2&&tf!=='1m'){
  tab=1
  Array.from($('tabs').children).forEach((el,i)=>el.classList.toggle('active',i===tab))
 }
 if(tab===1){
  const items=simulate(B,+$('begin').value,pos,$('portion').value).events.filter(o=>o.executed)
  txt('hint','Исполненные сделки за выбранный период')
  $('logs').replaceChildren(...items.reverse().map(o=>{
   const b=document.createElement('button')
   b.style.display='block';b.textContent=describe(o)
   b.onclick=()=>go(o.index)
   return b
  }))
  if(!items.length)txt('logs','За период нет исполненных сделок.')
  txt('note','Каждая покупка или продажа считается отдельно. Комиссия 0,06% за операцию.')
  return
 }
 let rows=[],trade
 // All journals use the same selected period. During replay the cursor is its right edge.
 for(let i=+$('begin').value;i<=pos;i++){
 const [t,,,,price,v,x]=B[i]
 if(tab&&trade&&t>=trade.target){
 if(t!==trade.target||!x||!v||x[6]==='LATE'){trade.msg='Пропуск данных · '+(trade.entry?'выход':'вход')+' не подтверждён';trade=null}
 else if(!trade.entry){trade.entry=price;trade.target+=600000;trade.msg='Вход '+hour(t+D.step)+' по '+fmt(price)+' · позиция открыта'}
 else{trade.msg=trade.msg.split(' ·')[0]+' → выход '+hour(t+D.step)+' по '+fmt(price);trade=null}
 continue
 }
 if(!x)continue
 const a=tf==='1m'?x[2]:x[0]
 if(!a||tab&&(trade||tf!=='1m'||!sizing(x,'auto')?.allowed))continue
 const item={i,a,t:t+D.step,msg:'Разворот '+(a>0?'вверх':'вниз')+' · цена '+fmt(price)}
 if(tab){trade=item;trade.target=(Math.floor(x[7]/60000)+1)*60000;trade.msg='Ожидается вход'}
 rows.push(item)
 }
 txt('hint',tab?'Выбранный период · отдельная стратегия выхода':'Сигналы за период до фильтра · нажмите для разбора')
 $('logs').replaceChildren(...rows.reverse().map(o=>{
 const b=document.createElement('button');b.className='row '+(pos===o.i?'sel':'')
 b.innerHTML='<time>'+date(o.t)+'</time><b class="'+color(o.a)+'">'+(o.a>0?'▲ ':'▼ ')+(tf==='1m'?side(o.a):'Разворот')+'</b><span>'+o.msg+'</span><span class="push muted">Разобрать →</span>'
 b.onclick=()=>{go(o.i);$('chart').scrollIntoView({block:'center'})};return b}))
 if(!rows.length)txt('logs','Здесь пока нет событий. Выберите другой инструмент или момент.')
 txt('note',tab?'Эта стратегия не участвует в расчёте баланса. Вход по закрытию свечи, открывшейся в следующую минуту после получения сигнала. Выход через 10 минут. При пропуске нужного окна результат не рассчитывается.':'Время закрытия свечей указано по Москве. Изменение цены считается от открытия первой видимой свечи. Сигналы используются только для эмуляции.')
}
function render(){
 if(!D)return
 $('play').title='Запуск и пауза эмуляции'
 const r=B[pos];// The selected candle is independent of the visible time window.
 if(!replay)edge=Math.min(B.length-1,Math.max(edge,pos,Math.min(count,B.length)-1))
 if(pos<edge-count+1)edge=pos+count-1
 from=Math.max(0,edge-count+1)
 const delta=r[4]/B[from][1]-1
 txt('price',fmt(r[4]));txt('change',(delta>0?'+':'')+pct(delta));$('change').className=color(delta)
 txt('clock',date(r[0]+D.step));$('range').value=pos
 txt('status',({record:'Запись API',archive:'Осенний архив · ретроспектива',demo:'Синтетический ряд',csv:'Локальный CSV',live:Date.now()-r[0]-D.step>120000?'API · данные устарели':timer||pos!==B.length-1?'API · повтор':'API · автообновление'})[D.src]+'  /  '+date(r[0]+D.step,true)+' МСК')
 $('minus').disabled=count>=B.length
 $('plus').disabled=Math.min(count,B.length)<=20
 $('reset').disabled=startTime===null&&count===110&&pos===B.length-1
 $('step').disabled=pos===B.length-1;$('end').disabled=pos===B.length-1
 $('legend').children[0].textContent=tf==='1m'?'▲ Покупка':'▲ Разворот вверх'
 $('legend').children[1].textContent=tf==='1m'?'▼ Продажа':'▼ Разворот вниз'
 wallet();explain(r);draw();logs()
}

const chart=$('chart'),canvas=chart.firstElementChild,tip=$('tip')
function draw(){
 if(!D)return
 const w=chart.clientWidth,h=chart.clientHeight,k=devicePixelRatio,ctx=canvas.getContext('2d')
 canvas.width=w*k;canvas.height=h*k;ctx.scale(k,k);ctx.font='12px Segoe UI'
 const slice=B.slice(from,edge+1),hi=Math.max(...slice.map(r=>r[2])),lo=Math.min(...slice.map(r=>r[3])),vol=Math.max(1,...slice.map(r=>r[5]))
 const right=w-Math.max(64,ctx.measureText(fmt(hi)).width+18),bottom=h-90
 const y=p=>30+(hi-p)/(hi-lo||1)*(bottom-55)
 dx=right/Math.min(count,B.length)
 function line(x,y,a,b,c){ctx.strokeStyle=c;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(a,b);ctx.stroke()}
 for(let i=0;i<6;i++){
 const p=lo+(hi-lo)*i/5
 line(0,y(p),right,y(p),'#e9edf4');ctx.fillStyle='#66768e';ctx.fillText(fmt(p,Math.min(8,Math.max(2,2-Math.floor(Math.log10(hi-lo||1))))),right+8,y(p)+4)
 }
 let gap=false
 slice.forEach(([t,o,u,l,c,v,m],i)=>{
 const x=(i+.5)*dx,col=c>=o?'#06977d':'#e04e62',width=Math.min(18,Math.max(1,dx*.68))
 if(i&&t-slice[i-1][0]>D.step){gap=true;ctx.fillStyle='#d9dfeb';ctx.fillRect(x-dx/2-2,0,4,h-25)}
 if(i%Math.ceil(Math.min(count,B.length)/Math.max(1,Math.floor(right/85)))===0){
 ctx.fillStyle='#64748b';ctx.fillText(D.step>=3600000?date(t+D.step).slice(0,5):hour(t+D.step),Math.max(0,x-14),h-6)}
 line(x,y(u),x,y(l),col);ctx.fillStyle=col;ctx.fillRect(x-width/2,y(Math.max(c,o)),width,Math.max(1,Math.abs(y(c)-y(o))))
 ctx.fillStyle=col+'60';ctx.fillRect(x-width/2,h-27,width,-v/vol*56)
 const a=m?.[tf==='1m'?2:0]
 if(a){
 const z=a>0?y(l)+5:y(u)-5
 ctx.fillStyle=a>0?'#007d64':'#ce2e4a';ctx.beginPath();ctx.moveTo(x,z);ctx.lineTo(x-6,z+10*a);ctx.lineTo(x+6,z+10*a);ctx.closePath();ctx.fill();ctx.strokeStyle='white';ctx.stroke()
 }
 })
 txt('gap',gap?'│ Пропуск':'')
 const selected=(pos-from+.5)*dx
 ctx.fillStyle='#305bed12';ctx.fillRect(selected-Math.max(5,dx/2),0,Math.max(10,dx),h-24)
 line(selected,0,selected,h-24,'#305bed99')
 const last=B[pos][4],z=y(last)
 ctx.setLineDash([4,4]);line(0,z,right,z,'#4266df');ctx.fillStyle='#335ce7';ctx.fillRect(right,z-11,w-right,22);ctx.fillStyle='white';ctx.fillText(fmt(last),right+5,z+4)
 if(hover>=from&&hover<=edge){const x=(hover-from+.5)*dx;line(x,0,x,h-25,'#53627d')}
}
chart.onpointermove=e=>{
 const x=e.clientX-chart.getBoundingClientRect().left
 hover=from+Math.floor(x/dx)
 if(!B[hover]||hover>edge){tip.hidden=true;return draw()}
 const [t,o,h,l,c,v,m]=B[hover]
 tip.innerHTML=date(t+D.step)+' МСК<br>Открытие '+fmt(o)+'<br>Макс. '+fmt(h)+' · мин. '+fmt(l)+'<br>Закрытие '+fmt(c)+'<br>Объём '+fmt(v,2)+(m?.[2]?'<br>'+side(m[2]):'')
 tip.hidden=false;tip.style.top='12px';tip.style.left=Math.max(0,x+tip.offsetWidth+15>chart.clientWidth?x-tip.offsetWidth-12:x+12)+'px';draw()
}
chart.onpointerleave=()=>{hover=-1;tip.hidden=true;draw()}
chart.onclick=e=>{const i=from+Math.floor((e.clientX-chart.getBoundingClientRect().left)/dx);if(i<=edge)go(i)}
chart.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();go(pos+(e.key==='ArrowRight'?1:-1))}}
new ResizeObserver(draw).observe(chart)
setInterval(()=>{if(D?.src==='live'&&!busy&&!timer&&pos===B.length-1)load('live',D.symbol,tf,true)},35000)
async function openPeriod(){
 if(offlineData)return load("demo","DEMO","5m")
 const query=new URLSearchParams(location.search)
 const interval=query.get('tf')
 const source=query.get('src')
 if(!['archive','record'].includes(source)||!times.includes(interval)||source==='record'&&interval!=='1m')return load()
 await load(source,query.get('s'),interval)
 if(!D){await load();if(D)notice('Выбранный источник недоступен. Открыты данные по умолчанию.');return}
 if(D.symbol!==query.get('s')){notice('Выбранный инструмент недоступен. Открыт '+D.symbol+'.');return}
 if(!query.has('from')||!query.has('to'))return
 const i=B.findIndex(r=>r[0]+D.step===Number(query.get('from')))
 const j=B.findIndex(r=>r[0]+D.step===Number(query.get('to')))
 if(i>=0&&j>=i){startTime=B[i][0];go(j)}
}
openPeriod()
