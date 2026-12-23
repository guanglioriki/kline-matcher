const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const html=fs.readFileSync(process.argv[2]||'static/index.html','utf8'),script=html.split('<script>')[1].split('</script>')[0].split("(async()=>{try{const d=await api('/api/status')")[0];
const calls=[],elements=new Map();
class El{
 constructor(tag='div'){this.tagName=tag.toUpperCase();this.textContent='';this.style={};this.options=[];this.children=[];this.disabled=false;this.checked=true;this.classList={add(){},remove(){}};this.width=800;this.height=400;this.value='';this.scrollLeft=0;this.labels=[];this.commands=[];this.handlers={};this.context2d=new Proxy({fillText:(...args)=>this.labels.push(args),...Object.fromEntries(['beginPath','moveTo','lineTo','fillRect','arc','stroke','fill'].map(name=>[name,(...args)=>this.commands.push({name,args,color:this.context2d.strokeStyle,fillColor:this.context2d.fillStyle})]))},{get:(target,key)=>target[key]||(()=>{})})}
 get clientWidth(){return this.className==='mini-scroll'?(El.plotWidth||320):(parseFloat(this.style.width)||800)}
 getContext(){return this.context2d}getBoundingClientRect(){return{width:this.className==='price-axis'?54:this.clientWidth,height:400,left:0,top:0}}
 replaceChildren(...x){this.children=x;this.textContent=''}append(...x){this.children.push(...x)}addEventListener(name,fn){this.handlers[name]=fn}setAttribute(){}setPointerCapture(){}
}
const document={querySelector:s=>{if(!elements.has(s)){const e=new El();if(s==='#mainScroll')e.className='mini-scroll';if(s==='#mainAxis')e.className='price-axis';elements.set(s,e)}return elements.get(s)},querySelectorAll:()=>[],createElement:tag=>new El(tag)};
const ctx=vm.createContext({document,window:{devicePixelRatio:2},setInterval:()=>1,clearInterval(){},fetch:(url,opt)=>new Promise(resolve=>calls.push({url,opt,resolve})),console});vm.runInContext(script,ctx);const run=s=>vm.runInContext(s,ctx),box=document.querySelector('#results');
const date=i=>new Date(Date.UTC(2000,0,i+1)).toISOString().slice(0,10),bars=Array.from({length:8000},(_,i)=>({date:date(i),open:100,high:105,low:95,close:100}));bars[160].high=120;bars[165].low=90;bars[7000].high=160;bars[450].low=80;
const e={basis:'entry_close_next_20_trading_days_ohlc',status:'ok',horizon_bars:20,available_future_bars:7852,entry_price:100,entry_date:date(147),entry_absolute_index:5000,observed_end_date:date(167),observed_end_absolute_index:5020,observed_future_bars:20,large_date_gaps:[],max_gain:{pct:20,price:120,date:date(160),absolute_index:5013},max_loss:{pct:-10,price:90,date:date(165),absolute_index:5018}};
ctx.item={symbol:'TEST',name:'固定软件控制',score:90,match_start:100,match_end:147,bars,followup_horizon:20,followup_return_pct:-2,followup_max_gain_pct:20,followup_extremes:e};ctx.good={source:'deepseek+pixels',verified:true,pixel_verified:true,analysis_id:'ui-control-token',candles:Array.from({length:8},(_,i)=>({open:8,high:9,low:6,close:7,x:(i+.5)/8,pixel:{open_y:.2,high_y:.1,low_y:.4,close_y:.3}})),bounds:[0,0,1,1],warnings:[],price_basis:'calibrated',price_calibration:{scale:'linear',anchors:[{price:10,y:.1},{price:1,y:.9}],source:'deepseek',value_source:'deepseek_api'},range_change_pct:0};
const nodes=()=>{const card=box.children.find(n=>n.className==='result'),controls=card.children[1],plot=card.children[2].children[1],canvas=plot.children[0].className==='chart-spacer'?plot.children[0].children[0]:plot.children[0];return{card,controls,plot,canvas,select:controls.children.find(n=>n.tagName==='SELECT'),note:card.children.find(n=>n.className==='future-note')}};
const yellow=c=>c.commands.filter(x=>x.name==='fillRect'&&x.fillColor==='rgba(255,211,112,.13)').at(-1);
(async()=>{
 assert.match(html,/匹配相似区间（最多20只）/);assert.match(html,/min="0" max="100"/);assert.match(html,/3 分 = 0.03 系数/);
 run('applyRecognition(good);renderResults([item])');let n=nodes(),step=(n.canvas._logicalWidth-8)/bars.length;
 assert.equal(n.canvas._virtualPlot,n.plot);assert.equal(n.canvas.width,640);assert.equal(parseFloat(n.canvas.style.width),320);assert.ok(4+161*step<=n.plot.scrollLeft+n.plot.clientWidth+1e-9,'initial viewport includes the selected gain target');assert.equal(n.select.value,'gain');assert.equal(n.select.children.length,2);assert.equal(yellow(n.canvas).args[2],13*step,'yellow retains its complete absolute gain span');assert.match(n.note.textContent,/\+20\.00%/);assert.match(n.note.textContent,new RegExp(date(160)));assert.match(n.note.textContent,/入场 100\.00/);assert.match(n.card.children[3].textContent,/第20日收盘涨跌 -2\.00%/);assert.match(n.card.children[3].textContent,/20交易日内最高涨幅 \+20\.00%/);assert.match(n.note.textContent,/20交易日内/);assert.match(n.note.textContent,/20\/20 根/);assert.ok(4+100*step>=n.plot.scrollLeft,'initial viewport includes match start');
 const observation=n.controls.children.find(c=>c.textContent==='定位20日内波段');assert.ok(observation);observation.onclick();step=(n.canvas._logicalWidth-8)/bars.length;assert.ok(4+161*step<=n.plot.scrollLeft+n.plot.clientWidth+1e-9,'explicit observation control still fits the distant gain target');
 const token=run('analysisId'),beforeCalls=calls.length;n.canvas.commands.length=0;n.select.value='loss';n.select.onchange();step=(n.canvas._logicalWidth-8)/bars.length;assert.equal(yellow(n.canvas).args[2],18*step);assert.ok(4+166*step<=n.plot.scrollLeft+n.plot.clientWidth+1e-9,'loss selector includes the target bar');assert.match(n.note.textContent,/-10\.00%/);assert.equal(calls.length,beforeCalls);assert.equal(run('analysisId'),token,'selector must neither reidentify nor reorder');assert.equal(box.children.filter(x=>x.className==='result').length,1);
 n.controls.children[2].onclick();assert.ok(n.canvas._logicalWidth<=328,'show all covers complete history');assert.ok(n.canvas.width<=16384);n.controls.children[3].onclick();step=(n.canvas._logicalWidth-8)/bars.length;assert.ok(Math.abs(48*step-n.plot.clientWidth)<1e-9,'48 matching bars must fill viewport at 8000-bar scale');assert.ok(n.canvas._logicalWidth>50000);assert.ok(n.canvas.width<=16384,'zoom must not allocate full history');
 const oldLeft=n.plot.scrollLeft;n.plot.onpointerdown({clientX:100,pointerId:1});n.plot.onpointermove({clientX:50});n.plot.onpointerup();assert.equal(n.plot.scrollLeft,oldLeft+50);n.plot.handlers.scroll();const x=140,index=Math.floor((x-4+n.plot.scrollLeft)/step);n.canvas.handlers.pointermove({clientX:x});assert.match(n.card.children[6].textContent,new RegExp(bars[index].date));assert.match(n.card.children[6].textContent,/收 100\.00/);assert.ok(n.canvas.commands.every(c=>c.args.every(v=>typeof v!=='number'||Number.isFinite(v))));
 El.plotWidth=1200;n.plot.handlers.scroll();assert.equal(n.canvas.width,2400,'resize uses the actual viewport');El.plotWidth=320;n.plot.handlers.scroll();for(let i=0;i<4;i++)n.controls.children[1].onclick();assert.equal(n.canvas.width,640);assert.ok(n.canvas._logicalWidth>100000,'zoom remains usable rather than capped to full-canvas limit');
 ctx.zero={...ctx.item,followup_extremes:{...e,max_loss:{pct:0,price:100,date:date(147),absolute_index:5000}}};run('renderResults([zero])');n=nodes();n.select.value='loss';n.canvas.commands.length=0;n.select.onchange();assert.match(n.note.textContent,/0\.00%/);assert.equal(yellow(n.canvas),undefined,'zero drawdown has entry target and no false yellow observation span');assert.match(n.note.textContent,/20交易日内未跌破入场价/);const zeroStep=(n.canvas._logicalWidth-8)/bars.length;assert.ok(Math.abs(68*zeroStep-n.plot.clientWidth)<1e-9,'zero loss fits match plus twenty context bars, with no yellow');
 for(const status of ['no_future','invalid_price']){ctx.unknown={...ctx.item,followup_extremes:{...e,status,entry_price:null,max_gain:null,max_loss:null}};run('renderResults([unknown])');n=nodes();assert.equal(yellow(n.canvas),undefined);assert.match(n.note.textContent,/涨幅 —/);assert.match(n.note.textContent,/入场 —/);assert.doesNotMatch(n.note.textContent,/0\.00%/);n.select.value='loss';n.select.onchange();assert.match(n.note.textContent,/浮亏） —/)}
 ctx.unknown={...ctx.item,followup_extremes:{...e,max_gain:null,max_loss:null}};run('renderResults([unknown])');assert.equal(yellow(nodes().canvas),undefined,'null extrema cannot be replaced with zero');
 // An old unlimited-horizon API result must never paint years of yellow as 20-day evidence.
 let actualFarExtreme=0;const actualSearchPath=process.env.FOLLOWUP_ACTUAL_SEARCH;if(actualSearchPath&&fs.existsSync(actualSearchPath)){const actual=JSON.parse(fs.readFileSync(actualSearchPath,'utf8')),hit=actual.results.find(r=>r.followup_extremes?.basis==='entry_close_all_observed_future_ohlc');if(hit){ctx.actualFarHit=hit;ctx.actualFarStats=actual;const original=JSON.stringify(hit);run('renderResults([actualFarHit],actualFarStats)');const real=nodes();assert.equal(yellow(real.canvas),undefined,'legacy unlimited observation cannot be treated as a 20-day wave');assert.match(real.note.textContent,/无法核实/);assert.equal(JSON.stringify(hit),original);actualFarExtreme++}}
 // Later all-history highs/lows do not qualify as the 20-day target.
 for(const patch of [{max_gain:{pct:60,price:160,date:date(7000),absolute_index:11853}},{observed_future_bars:7852,observed_end_date:date(7999),observed_end_absolute_index:12852},{available_future_bars:20},{horizon_bars:21}]){ctx.invalidHorizon={...ctx.item,followup_extremes:{...e,...patch}};run('renderResults([invalidHorizon])');assert.equal(yellow(nodes().canvas),undefined);assert.match(nodes().note.textContent,/无法核实/)}
 let actualRows=0;const contractDir=process.env.FOLLOWUP_CONTRACT_DIR;if(contractDir)for(const name of ['fixture-scalar-calibrated.json','fixture-positioned-ink.json','fixture-image-X90.json','fixture-image-Xauto.json','fixture-scalar-body.json']){const actual=JSON.parse(fs.readFileSync(contractDir+'/'+name,'utf8'));ctx.actual=actual;run('renderResults(actual.results,actual)');assert.equal(box.children.filter(x=>x.className==='result').length,actual.results.length);for(const item of actual.results){ctx.actualItem=item;for(const kind of ['gain','loss']){ctx.extremeKind=kind;const selected=run('futureSelection(actualItem,actualItem.bars,[actualItem.match_start,actualItem.match_end+1],extremeKind)'),target=kind==='loss'?item.followup_extremes.max_loss:item.followup_extremes.max_gain;assert.equal(selected.count,target.absolute_index-item.followup_extremes.entry_absolute_index);assert.doesNotMatch(selected.text,/无法核实/);assert.match(selected.text,new RegExp(item.followup_extremes.observed_end_date))}actualRows++}}
 const fixture=process.env.SELECTION_CONTRACT_PATH?JSON.parse(fs.readFileSync(process.env.SELECTION_CONTRACT_PATH,'utf8')):{examples:{cap20:{selection:{max_results:20,max_score_gap:3,returned_count:20,break_after_rank:null,break_gap_points:null}},ohlc:{selection:{max_results:20,max_score_gap:3,returned_count:4,break_after_rank:4,break_gap_points:4}}}};ctx.selection=fixture.examples.cap20.selection;ctx.small={...ctx.item,bars:bars.slice(0,200),followup_extremes:undefined};run('renderResults(Array(25).fill(small),{selection})');assert.equal(box.children.filter(x=>x.className==='result').length,20);assert.match(box.children[0].textContent,/服务端返回 20 只/);ctx.selection=fixture.examples.ohlc.selection;run('renderResults([small],{selection})');assert.match(box.children[0].textContent,/第 4 名后差距 4\.00 分/);assert.match(box.children[0].textContent,/上限 3 分/);
 run('applyRecognition(good)');for(const gap of [3,0,100]){document.querySelector('#maxScoreGap').value=String(gap);const p=run('search()'),call=calls.shift(),payload=JSON.parse(call.opt.body);assert.equal(payload.top_k,20);assert.equal(payload.max_score_gap,gap);assert.equal(payload.analysis_id,token);assert.equal('candles' in payload,false);call.resolve({ok:true,json:async()=>({results:[]})});await p}
 for(const invalid of ['-1','101','NaN']){document.querySelector('#maxScoreGap').value=invalid;await run('search()');assert.equal(calls.length,0);assert.match(box.textContent,/0–100/)}
 document.querySelector('#maxScoreGap').value='3';const stale=run('search()'),call=calls.shift();document.querySelector('#maxScoreGap').value='4';document.querySelector('#maxScoreGap').oninput();call.resolve({ok:true,json:async()=>({results:[ctx.small]})});await stale;assert.match(box.textContent,/上限已改变/);assert.equal(run('analysisId'),token);
 // Effective rise is a sustained close outcome, separate from intraday highs.
 const fiveBars=bars.map(b=>({...b}));fiveBars[151].high=110;fiveBars[152].low=88;
 ctx.five={...ctx.item,bars:fiveBars,followup_horizon:5,followup_extremes:{...e,
   basis:'entry_close_next_5_trading_days_ohlc',horizon_bars:5,observed_end_date:date(152),
   observed_end_absolute_index:5005,observed_future_bars:5,
   max_gain:{pct:10,price:110,date:date(151),absolute_index:5004},
   max_loss:{pct:-12,price:88,date:date(152),absolute_index:5005}}};
 run('renderResults([five],{screening:true})');n=nodes();
 assert.match(n.note.textContent,/5交易日内最高涨幅.*5\/5 根/);
 assert.ok(n.controls.children.some(c=>c.textContent==='查看完整 5 日'));
 const fiveWidth=()=>5*((n.canvas._logicalWidth-8)/bars.length);
 assert.equal(yellow(n.canvas).args[2],fiveWidth(),'a day-4 high still highlights all five observations');
 assert.ok(n.canvas.commands.some(c=>c.name==='arc'));
 assert.match(n.card.children[3].textContent,/第 2 日涨跌未核实/);
 n.select.value='loss';n.select.onchange();assert.match(n.note.textContent,/5交易日内最大回撤.*-12\.00%/);
 assert.equal(yellow(n.canvas).args[2],5*((n.canvas._logicalWidth-8)/bars.length));
 // First-day high, negative T+1 trade, positive day-5 close. The three outcomes must stay distinct.
 const divergent=fiveBars.map(b=>({...b}));divergent[148].high=115;divergent[149].close=98;divergent[152].close=104;
 ctx.divergent={...ctx.five,bars:divergent,followup_return_pct:4,outcome:{qualified:true},followup_extremes:{...ctx.five.followup_extremes,
   max_gain:{pct:15,price:115,date:date(148),absolute_index:5001}},
   t1:{buy_date:date(148),sell_date:date(149),buy_open:100,sell_close:98,blocked:false,return_pct:-2,market_return_pct:-.5,excess_return_pct:-1.5}};
 run('renderResults([divergent],{screening:true})');n=nodes();
 assert.equal(yellow(n.canvas).args[2],fiveWidth());assert.match(n.note.textContent,/第 1 日/);
 assert.match(box.children[0].textContent,/蓝底为匹配区间/);
 assert.ok(n.canvas.labels.some(([text])=>text===date(152).slice(2)),'last observation day is visible');
 assert.equal(n.card.children[5].hidden,true);
 assert.match(n.card.children[3].textContent,/第 2 日涨跌 -2.00%/);assert.doesNotMatch(n.card.children[3].textContent,/模拟|回测|未达标|判定待核实/);
 const read=patch=>{ctx.patch=patch;return run('screeningChange({...divergent,t1:{...divergent.t1,...patch}},divergent.bars,148)')};
 assert.match(read({}),/-2.00%/);assert.match(read({return_pct:4}),/未核实/);assert.match(read({buy_date:date(147)}),/未核实/);
 assert.match(read({blocked:true,return_pct:0,excess_return_pct:.5}),/开盘受限/);
 for(const pct of [2.99999,3]){
   const sell_close=100+pct;
   divergent[149].close=sell_close;
   const label=read({sell_close,return_pct:pct,excess_return_pct:pct+.5});
   assert.match(label,/3\.00%/);
   assert.equal(label.includes('未满 3%'),pct<3);
 }
 divergent[149].close=98;
 ctx.wrong={...ctx.five,followup_extremes:e};
 assert.equal(run("futureSelection(wrong,wrong.bars,[100,148],'gain').count"),0);
 const outcomeBars=bars.map(b=>({...b}));for(let i=163;i<=167;i++)outcomeBars[i].close=104;
 ctx.effectiveItem={...ctx.item,bars:outcomeBars,followup_return_pct:4,outcome:{basis:'day20_close_ge3pct_and_last5_mean_above_entry',status:'ok',qualified:true,day20_return_pct:4,last5_mean_return_pct:4,entry_price:100,entry_date:date(147),observed_end_date:date(167),observed_future_bars:20,minimum_close_return_pct:3}};
 run('renderResults([effectiveItem],{screening:true})');assert.match(nodes().card.children[3].textContent,/有效上涨 · 第20日收益 \+4\.00% · 末5日均价收益 \+4\.00%/);
 const weakBars=outcomeBars.map(b=>({...b}));for(let i=163;i<167;i++)weakBars[i].close=99.2425;weakBars[167].close=101.77;
 ctx.weakItem={...ctx.effectiveItem,bars:weakBars,followup_return_pct:1.77,outcome:{...ctx.effectiveItem.outcome,qualified:false,day20_return_pct:1.77,last5_mean_return_pct:-.252}};
 run('renderResults([weakItem],{screening:true})');assert.match(nodes().card.children[3].textContent,/未达标 · 第20日收益 \+1\.77% · 末5日均价收益 -0\.25%/);assert.match(nodes().card.children[3].textContent,/20交易日内最高涨幅 \+20\.00%/,'a high cannot certify effective rise');
 ctx.falseRise={...ctx.weakItem,outcome:{...ctx.weakItem.outcome,qualified:true}};run('renderResults([falseRise],{screening:true})');assert.match(nodes().card.children[3].textContent,/上涨判定待核实/);
 outcomeBars[168].close=1000;ctx.afterTwenty={...ctx.effectiveItem,bars:outcomeBars};assert.match(run('effectiveRiseText(afterTwenty,afterTwenty.bars,[100,148])'),/^有效上涨/,'day21 must not influence sustained outcome');
 console.log(JSON.stringify({ok:true,actual_backend_rows:actualRows,actual_multiyear_extreme_fixtures:actualFarExtreme,selector_no_api:true,initial_match_plus_followup:true,explicit_observation_target_visible:true,absolute_gain_bars:13,absolute_loss_bars:18,twenty_day_wave_only:true,zero_loss_entry_no_yellow:true,null_never_zero:true,history_bars:8000,max_backing_width:640,logical_width_exceeds:100000,top_k:20,gap_range:[0,100],legacy_small_dom:true}));
})().catch(e=>{console.error(e);process.exitCode=1});
