const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const script=fs.readFileSync(process.argv[2]||'static/index.html','utf8').split('<script>')[1].split('</script>')[0].split("(async()=>{try{const d=await api('/api/status')")[0];
const calls=[],elements=new Map();
class El {
  constructor(){this.textContent='';this.style={};this.options=[];this.children=[];this.disabled=false;this.checked=true;this.classList={add(){},remove(){}};this.width=800;this.height=400;this.value='';this.scrollLeft=0;this.labels=[];this.commands=[];this.handlers={};this.context2d=new Proxy({fillText:(...args)=>this.labels.push(args),...Object.fromEntries(['beginPath','moveTo','lineTo','fillRect','arc','stroke','fill'].map(name=>[name,(...args)=>this.commands.push({name,args,color:this.context2d.strokeStyle,fillColor:this.context2d.fillStyle})]))},{get:(target,key)=>target[key]||(()=>{})});}
  get clientWidth(){return this.className==='mini-scroll'?(El.plotWidth||320):(parseFloat(this.style.width)||800)}
  getContext(){return this.context2d}getBoundingClientRect(){return{width:this.className==='price-axis'?54:this.clientWidth,height:400,left:0,top:0}}
  replaceChildren(...x){this.children=x;this.textContent=''}append(...x){this.children.push(...x)}addEventListener(name,callback){this.handlers[name]=callback}setAttribute(){}scrollIntoView(){}setPointerCapture(){}
}
const document={querySelector:s=>{if(!elements.has(s)){const el=new El();if(s==='#mainScroll')el.className='mini-scroll';if(s==='#mainAxis')el.className='price-axis';elements.set(s,el)}return elements.get(s)},querySelectorAll:()=>[],createElement:()=>new El()};
const timers=new Map();let timerId=0;
const ctx=vm.createContext({document,window:{devicePixelRatio:1},setInterval:fn=>{timers.set(++timerId,fn);return timerId},clearInterval:id=>timers.delete(id),fetch:(url,opt)=>new Promise(resolve=>calls.push({url,opt,resolve})),console});
vm.runInContext(script,ctx);const run=s=>vm.runInContext(s,ctx);
const candle={open:8,close:7,high:9,low:6,x:.2,pixel:{open_y:.2,close_y:.3,high_y:.1,low_y:.4}};
const good={source:'deepseek+pixels',verified:true,pixel_verified:true,analysis_id:'verified-chart-1',candles:Array.from({length:8},(_,i)=>({...candle,x:(i+.5)/8})),bounds:[0,0,1,1],warnings:[],price_basis:'calibrated',price_calibration:{scale:'linear',anchors:[{price:10,y:.1},{price:1,y:.9}],source:'deepseek',value_source:'deepseek_api'},range_change_pct:0};
ctx.good=good;
const respond=(call,data)=>call.resolve({ok:true,json:async()=>data});
const path=require('node:path'),cp=require('node:child_process');
const root=process.env.KLINE_TEST_ROOT||__dirname;
const candidate=process.argv[2]||path.join(root,'static/index.html');
const clone=x=>JSON.parse(JSON.stringify(x));
const nullKeys=['candles','query_candle_count','query_length','query_positions','query_ohlc','query_dates','query_returns','query_range_change_pct','date','price','price_calibration','range_change_pct','coverage'];
const ids=[0,4,8,12,16,20,24,31],missing=Array.from({length:32},(_,i)=>i).filter(i=>!ids.includes(i));
const imageX={analysis_kind:'image_x_profile_v1',source:'deepseek+pixels',verified:true,pixel_verified:false,image_evidence_verified:true,time_grid_verified:false,field_mode:'image_x_profile',price_basis:'unmeasured',analysis_id:'image-x-cached-token',width:240,height:120,...Object.fromEntries(nullKeys.map(k=>[k,null])),image_profile:{kind:'normalized_image_x_profile_v1',query_candle_count:null,query_ohlc:null,image_feature_bin_count:32,observed_bins:ids,x_fraction:ids.map(i=>(i+.5)/32),x_px:ids.map(i=>20+200*(i+.5)/32),y_px:ids.map((_,i)=>30+i*5),pixel_counts:ids.map(()=>7),source_image_sha256:'a'.repeat(64),image_size_px:[240,120],primary_plot_bounds_px:[20,10,220,110],image_x_bounds_px:[20,220],x_scope:'fixed_image_span',scope_source:'deepseek_primary_plot',bounds_coordinate_system:'half_open_original_pixels'},evidence_coverage:{image_feature_bin_count:32,observed_feature_bin_count:8,missing_feature_bins:missing},crop_advice:'保留主图范围',crop_advice_source:'verified_image_x_profile',warnings:['原始主图提示','48 根窗口缺口计数','64 根窗口缺口计数']};
ctx.imageX=imageX;
const checked=x=>{ctx.probe=x;return run('isImageXProfileRecognition(probe)')};
const makeResult=n=>({symbol:'B00001',name:'真实候选',image_x_profile_correlation:.73125,candidate_window_length:n,query_candle_count:null,query_length:null,missing_query_bars:null,match_start:80,match_end:79+n,start_date:'2025-03-22',end_date:'2025-06-20',followup_horizon:20,followup_bars:20,followup_return_pct:4.2,range_change_pct:12.3,end_of_followup_date:'2025-07-10',bars:Array.from({length:100+n},(_,i)=>({open:10+i*.01,close:10.1+i*.01,high:10.5+i*.01,low:9.5+i*.01,date:new Date(Date.UTC(2025,0,i+1)).toISOString().slice(0,10)}))});
const makeSearch=n=>({score_method:'image-x-profile-correlation-v1',score_unit:'correlation',field_mode:'image_x_profile',search_basis:'image_reference',recognition_price_basis:'unmeasured',candidate_window_length:n==='auto'?null:n,...(n==='auto'?{candidate_window_lengths:[48,64,90,128]}:{}),...Object.fromEntries(['query_candle_count','query_length','query_positions','query_ohlc','query_returns','query_range_change_pct','missing_query_bars'].map(k=>[k,null])),observed_feature_bins:8,warnings:['原始窗口提示','48 根窗口缺口计数','64 根窗口缺口计数'],min_followup_bars:20,results:n==='auto'?[makeResult(48),makeResult(128)]:[makeResult(n)]});
const forwardV2=method=>['image-forward-reference-v2','image-forward-cap-reference-v2'].includes(method);
// Consecutive observed image bins support seven actual adjacent-bin pairs;
// the original sparse recognition is retained for all legacy/missing-bin tests.
const directionImageX=clone(imageX),directionIds=Array.from({length:8},(_,i)=>i);
directionImageX.image_profile.observed_bins=directionIds;
directionImageX.image_profile.x_fraction=directionIds.map(i=>(i+.5)/32);
directionImageX.image_profile.x_px=directionIds.map(i=>20+200*(i+.5)/32);
directionImageX.evidence_coverage.missing_feature_bins=Array.from({length:24},(_,i)=>i+8);
ctx.directionImageX=directionImageX;
const makeForwardSearch=(method,n)=>{
  const d=makeSearch(n);d.score_method=method;d.score_unit='reference_index';
  for(const hit of d.results){
    delete hit.image_x_profile_correlation;
    if(!forwardV2(method)){hit.reference_index=.81234;hit.forward_comparison={mean_loss:.1,mass_loss:.2,spread_loss:.263};continue}
    const components={mean_loss:.1,mass_loss:.2,spread_loss:.3},old=(components.mean_loss+components.mass_loss+components.spread_loss)/3,cap=method==='image-forward-cap-reference-v2',base=cap?Math.max(old,.3):old;
    const direction={status:'defined',reason:null,adjacent_pair_count:7,cosine:-.6,raw_distance:.8,distance:.4,query_centroid_variance_fraction:.75,candidate_centroid_variance_fraction:.5,base_distance:base,floor_applied:true};
    hit.distance=Math.max(base,direction.distance);hit.reference_index=1-hit.distance;
    hit.forward_comparison={components,mean_correlation:.8,style:'FF',direction_comparison:direction,...(cap?{cap_geometry_comparison:{geometry_distance:.3,old_distance:old,floor_applied:true}}:{})};
  }
  return d;
};
const makeUndefinedForwardSearch=(method,n)=>{
  const d=makeForwardSearch(method,n);for(const hit of d.results){const f=hit.forward_comparison,x=f.direction_comparison;Object.assign(x,{status:'undefined',reason:'insufficient_contiguous_pairs',adjacent_pair_count:0,cosine:null,raw_distance:null,distance:null,floor_applied:false});hit.distance=x.base_distance;hit.reference_index=1-hit.distance}return d;
};
const recursiveText=n=>[n.textContent,...n.children.filter(x=>typeof x==='object').map(recursiveText)].join(' ');
(async()=>{
  assert.equal(checked(imageX),true);assert.equal(run('isVerifiedRecognition(imageX)'),false);assert.equal(run('isPixelInkRecognition(imageX)'),false);assert.equal(run('isImageReferenceRecognition(imageX)'),false);
  let rejected=0;const reject=(change,label)=>{const d=clone(imageX);change(d);assert.equal(checked(d),false,label);rejected++};
  for(const k of nullKeys)reject(d=>d[k]=k==='candles'?[]:99,`${k} must be explicit null`);
  for(const k of nullKeys)reject(d=>delete d[k],`${k} missing is not null`);
  for(const [k,value]of [['analysis_kind','bad'],['time_grid_verified',true],['verified',false],['pixel_verified',true],['image_evidence_verified',false],['field_mode','ohlc'],['price_basis','shape_only'],['analysis_id',''],['width',239]])reject(d=>d[k]=value,k);
  for(const [k,value]of [['kind','pixel_ink_v1'],['query_candle_count',32],['query_ohlc',[]],['image_feature_bin_count',90],['scope_source','client'],['x_scope','observed_ink_extent'],['bounds_coordinate_system','inclusive'],['source_image_sha256','bad'],['image_size_px',[true,120]],['primary_plot_bounds_px',[20,10,241,110]],['image_x_bounds_px',[0,220]],['observed_bins',[0,4,8,12,16,20,24,24]],['y_px',Array(8).fill(30)],['pixel_counts',Array(8).fill(0)],['x_px',Array(8).fill(30)]])reject(d=>d.image_profile[k]=value,k);
  reject(d=>d.image_profile.x_fraction[0]=NaN,'NaN fraction');reject(d=>d.image_profile.y_px[0]=Infinity,'infinite y');reject(d=>d.image_profile.x_px[0]=true,'boolean x');reject(d=>d.image_profile.x_px[0]='23','string x');reject(d=>d.image_profile.y_px[0]=110,'exclusive bottom');reject(d=>d.image_profile.x_fraction[0]=.2,'wrong bin');reject(d=>d.evidence_coverage.missing_feature_bins.pop(),'missing bin readback');reject(d=>delete d.image_profile.x_px,'x actual coordinate required');
  for(const tag of ['unknown','',false,0]){ctx.tag=tag;assert.equal(run('isVerifiedRecognition({...good,analysis_kind:tag})'),false)}
  run("imageData='data:image/png;base64,original';$('#image').src=imageData;$('#preview').hidden=false;applyRecognition(imageX)");
  assert.equal(run('isImageXProfile()'),true);assert.equal(run('queryCandles.length'),0);assert.equal(run('mainBars.length'),0);assert.equal(run('canMatch()'),true);assert.equal(run('priceBasis'),'unmeasured');assert.equal(run('analysisId'),imageX.analysis_id);assert.equal(run('imageData'),'data:image/png;base64,original');assert.equal(document.querySelector('#image').src,'data:image/png;base64,original');assert.equal(document.querySelector('#preview').hidden,false);assert.equal(document.querySelector('#mainFrame').hidden,true);assert.equal(document.querySelector('#mainControls').hidden,true);assert.equal(document.querySelector('#candleDetails').hidden,true);assert.equal(document.querySelector('#candleRows').children.length,0);assert.equal(document.querySelector('#candidateWindowControls').hidden,false);assert.equal(document.querySelector('#candidateWindowLength').value,'auto');assert.equal(document.querySelector('#showPoints').disabled,true);assert.equal(document.querySelector('#searchBasis').value,'image_reference');assert.equal(document.querySelector('#searchBasis').disabled,true);assert.equal(document.querySelector('#matchMode').disabled,true);assert.deepEqual(JSON.parse(run('JSON.stringify(analysisBounds)')),[20/240,10/120,220/240,110/120]);assert.match(document.querySelector('#analysis').children[0].textContent,/蜡烛根数、日期与价格无法核实/);assert.match(document.querySelector('#priceSummary').textContent,/OHLC — · 价格 — · 涨幅 —/);assert.match(document.querySelector('#priceSummary').textContent,/系数不是相似率/);const analysisDetails=document.querySelector('#analysis').children[1];assert.equal(analysisDetails.className,'data-details image-x-details');assert.equal(analysisDetails.open,false);assert.equal(analysisDetails.children[0].textContent,'检索范围与数据说明');assert.match(analysisDetails.children[1].textContent,/32 个固定图片空间分区/);assert.match(analysisDetails.children[1].textContent,/分区不是 K 线或交易日/);assert.equal(analysisDetails.children[2].textContent,imageX.warnings.join('；'));assert.equal(document.querySelector('#analysis').children[0].textContent.includes('缺口计数'),false);assert.equal(run('comparisonPaths([],good.candles,[0,8]).query.length'),0);
  const sourceToken=run('analysisId');
  for(const n of ['auto',48,64,90,128]){
    document.querySelector('#candidateWindowLength').value=String(n);const pending=run('search()'),call=calls.shift(),payload=JSON.parse(call.opt.body);assert.equal(call.url,'/api/search');assert.equal(payload.analysis_id,sourceToken);assert.equal(payload.search_basis,'image_reference');assert.equal(payload.candidate_window_length,n);assert.equal(payload.top_k,20);assert.equal(payload.min_followup_bars,20);for(const forbidden of ['candles','query_candle_count','query_length','image_profile'])assert.equal(Object.hasOwn(payload,forbidden),false);
    respond(call,makeSearch(n));await pending;assert.equal(calls.length,0,'image reference must not request numeric-score advice');assert.equal(run('results.length'),n==='auto'?2:1);const box=document.querySelector('#results'),cards=box.children.filter(x=>x.className==='result');assert.match(box.children[0].textContent,/蜡烛根数、日期与价格无法核实/);assert.match(box.children[0].textContent,/系数不是相似率/);assert.equal(box.children[0].textContent.includes('32'),false);assert.equal(box.children[0].textContent.includes('缺口计数'),false);const resultDetails=box.children.find(x=>x.className==='data-details image-x-details');assert.ok(resultDetails);assert.equal(resultDetails.open,false);assert.equal(resultDetails.children[0].textContent,'检索范围与数据说明');assert.match(resultDetails.children[1].textContent,/32 个固定图片空间分区/);assert.match(resultDetails.children[1].textContent,/分区不是 K 线或交易日/);assert.equal(resultDetails.children[2].textContent,makeSearch(n).warnings.join('；'));assert.equal(box.children[0].textContent.includes('auto 根'),false);assert.match(box.children[0].textContent,n==='auto'?/自动比较候选 B 的 48 \/ 64 \/ 90 \/ 128/:new RegExp(`候选 B 窗口为 ${n} 根`));
    const card=cards[0],controls=card.children[1],frame=card.children[2],axis=frame.children[0],plot=frame.children[1],canvas=plot.children[0];assert.equal(card.children[0].children[1].textContent,'轮廓相关系数 0.7312');assert.equal(card.children[0].children[1].textContent.includes('%'),false);assert.equal(controls.children[5].hidden,true);assert.equal(card.children[4].hidden,true);assert.equal(card.children[4].children[1].commands.filter(c=>['moveTo','lineTo'].includes(c.name)).length,0);assert.ok(axis.labels.length>=5);assert.match(card.children[3].textContent,/真实股价（元）/);assert.match(card.children[3].textContent,/后续20根涨跌/);assert.ok(canvas.labels.some(([label])=>/^25-/.test(label)));assert.ok(canvas.commands.some(c=>c.name==='fillRect'&&c.fillColor==='rgba(93,169,255,.22)'));assert.ok(canvas.commands.some(c=>c.name==='fillRect'&&c.fillColor==='rgba(255,211,112,.13)'));assert.ok(canvas.commands.every(c=>c.args.every(v=>typeof v!=='number'||Number.isFinite(v))));
    const before=parseFloat(canvas.style.width);controls.children[1].onclick();assert.ok(parseFloat(canvas.style.width)>before);const start=plot.scrollLeft;plot.onpointerdown({clientX:100,pointerId:1});plot.onpointermove({clientX:80});plot.onpointerup();assert.equal(plot.scrollLeft,start+20);controls.children[3].onclick();controls.children[6].onclick();
  }
  let directionRejected=0;
  assert.equal(checked(directionImageX),true,'consecutive-bin recognition retains unknown query fields');
  for(const method of ['image-forward-reference-v1','image-forward-cap-reference-v1','image-forward-reference-v2','image-forward-cap-reference-v2'])for(const n of ['auto',90]){
    run(forwardV2(method)?'applyRecognition(directionImageX)':'applyRecognition(imageX)');
    document.querySelector('#candidateWindowLength').value=String(n);const forwardPending=run('search()'),forwardCall=calls.shift(),forward=makeForwardSearch(method,n);
    respond(forwardCall,forward);await forwardPending;const box=document.querySelector('#results'),card=box.children.find(x=>x.className==='result');
    assert.ok(card,'a nonempty, consistent forward response must render');assert.equal(card.children[0].children[1].textContent,'画面比对指数 '+forward.results[0].reference_index.toFixed(4));assert.equal(card.children[0].children[1].textContent.includes('%'),false);assert.match(box.children[0].textContent,/不是识别准确率或上涨概率/);assert.match(box.children[0].textContent,/检索覆盖未核实/);assert.doesNotMatch(box.children[0].textContent,/已扫描全部有效历史窗口/);assert.equal(box.children[0].textContent.includes('可比较时核对相邻分区的转折'),forwardV2(method));assert.doesNotMatch(box.children[0].textContent,/已加入.*转折约束/);assert.equal(run('queryCandles.length'),0);assert.equal(calls.length,0);
  }
  for(const method of ['image-forward-reference-v1','image-forward-cap-reference-v1','image-forward-reference-v2','image-forward-cap-reference-v2'])for(const mutate of [d=>d.results[0].reference_index=1.1,d=>d.score_unit='correlation']){
    run(forwardV2(method)?'applyRecognition(directionImageX)':'applyRecognition(imageX)');document.querySelector('#candidateWindowLength').value='90';const forwardPending=run('search()'),forwardCall=calls.shift(),forward=makeForwardSearch(method,90);mutate(forward);respond(forwardCall,forward);await forwardPending;assert.match(document.querySelector('#results').textContent,/窗口不一致/)
  }
  const invalidDirection=[
    ['missing diagnostic',d=>delete d.results[0].forward_comparison.direction_comparison],
    ['missing components',d=>delete d.results[0].forward_comparison.components],
    ['negative query factor',d=>d.results[0].forward_comparison.direction_comparison.query_centroid_variance_fraction=-.1],
    ['factor above1',d=>d.results[0].forward_comparison.direction_comparison.candidate_centroid_variance_fraction=1.1],
    ['boolean factor',d=>d.results[0].forward_comparison.direction_comparison.query_centroid_variance_fraction=true],
    ['nonfinite factor',d=>d.results[0].forward_comparison.direction_comparison.candidate_centroid_variance_fraction=NaN],
    ['wrong base',d=>d.results[0].forward_comparison.direction_comparison.base_distance=.7],
    ['wrong raw cosine loss',d=>d.results[0].forward_comparison.direction_comparison.raw_distance=.6],
    ['wrong damped factor product',d=>d.results[0].forward_comparison.direction_comparison.distance=.3],
    ['wrong final max',d=>{d.results[0].distance=.7;d.results[0].reference_index=.3}],
    ['wrong1-ref',d=>d.results[0].reference_index=.7],
    ['wrong floor flag',d=>d.results[0].forward_comparison.direction_comparison.floor_applied=false],
    ['wrong defined reason',d=>d.results[0].forward_comparison.direction_comparison.reason='zero_derivative'],
    ['too few defined pairs',d=>d.results[0].forward_comparison.direction_comparison.adjacent_pair_count=1],
    ['fractional pairs',d=>d.results[0].forward_comparison.direction_comparison.adjacent_pair_count=2.5],
    ['too many pairs',d=>d.results[0].forward_comparison.direction_comparison.adjacent_pair_count=32],
    ['invalid component',d=>d.results[0].forward_comparison.components.mass_loss=-.1],
    ['invalid global style',d=>d.results[0].forward_comparison.style='per_bar'],
    ['undefined claims numeric loss',d=>{d.results[0].forward_comparison.direction_comparison.status='undefined';d.results[0].forward_comparison.direction_comparison.reason='insufficient_contiguous_pairs'}]
  ];
  for(const method of ['image-forward-reference-v2','image-forward-cap-reference-v2']){
    const mutations=[...invalidDirection,...(method==='image-forward-cap-reference-v2'?[
      ['missing cap evidence',d=>delete d.results[0].forward_comparison.cap_geometry_comparison],
      ['wrong cap base',d=>d.results[0].forward_comparison.cap_geometry_comparison.old_distance=.1],
      ['wrong cap floor',d=>d.results[0].forward_comparison.cap_geometry_comparison.floor_applied=false]
    ]:[])];
    for(const [label,edit]of mutations){
      const d=makeForwardSearch(method,90);edit(d);ctx.badDirection=d;assert.equal(run('validForwardDirectionResults(badDirection.results,badDirection)'),false,label);
      const box=document.querySelector('#results'),sentinel=new El();sentinel.textContent='previous verified result';box.replaceChildren(sentinel);
      assert.throws(()=>run('renderResults(badDirection.results,badDirection)'),/转折对照结果无法核实/,label);assert.equal(box.children.length,1,label+' must not clear existing DOM');assert.equal(box.children[0],sentinel);assert.doesNotMatch(recursiveText(box),/已加入.*转折约束/);
      run('applyRecognition(directionImageX)');box.replaceChildren();document.querySelector('#candidateWindowLength').value='90';const pending=run('search()'),call=calls.shift();respond(call,d);await pending;assert.match(box.textContent,/转折对照结果无法核实/);assert.doesNotMatch(recursiveText(box),/已加入.*转折约束/);assert.equal(calls.length,0);directionRejected++;
    }
    // The original sparse query has no consecutive observed pair: undefined
    // is valid, but must not manufacture a cosine, penalty, or applied floor.
    run('applyRecognition(imageX)');document.querySelector('#candidateWindowLength').value='90';let pending=run('search()'),call=calls.shift();const validUndefined=makeUndefinedForwardSearch(method,90);ctx.validUndefined=validUndefined;assert.equal(run('validForwardDirectionResults(validUndefined.results,validUndefined)'),true);respond(call,validUndefined);await pending;assert.ok(document.querySelector('#results').children.some(x=>x.className==='result'),'valid undefined direction retains comparable old base');assert.match(document.querySelector('#results').children[0].textContent,/可比较时核对相邻分区的转折/);assert.doesNotMatch(recursiveText(document.querySelector('#results')),/已加入.*转折约束/);
    for(const edit of [d=>delete d.results[0].forward_comparison.direction_comparison.raw_distance,d=>d.results[0].forward_comparison.direction_comparison.cosine=0,d=>d.results[0].forward_comparison.direction_comparison.raw_distance=0,d=>d.results[0].forward_comparison.direction_comparison.distance=0,d=>d.results[0].forward_comparison.direction_comparison.floor_applied=true,d=>d.results[0].forward_comparison.direction_comparison.adjacent_pair_count=2,d=>d.results[0].forward_comparison.direction_comparison.reason='unknown',d=>{d.results[0].distance=.9;d.results[0].reference_index=.1}]){
      const d=clone(validUndefined);edit(d);ctx.badDirection=d;assert.equal(run('validForwardDirectionResults(badDirection.results,badDirection)'),false,'inconsistent undefined diagnostic');const box=document.querySelector('#results'),sentinel=new El();sentinel.textContent='previous verified result';box.replaceChildren(sentinel);assert.throws(()=>run('renderResults(badDirection.results,badDirection)'),/转折对照结果无法核实/);assert.equal(box.children[0],sentinel);assert.doesNotMatch(recursiveText(box),/已加入.*转折约束/);directionRejected++;
    }
  }
  let directionUnitRejected=0;
  for(const method of ['image-forward-reference-v2','image-forward-cap-reference-v2']){
    const d=makeForwardSearch(method,90);d.score_unit='correlation';ctx.badUnit=d;assert.equal(run('validForwardDirectionResults(badUnit.results,badUnit)'),false,'direct render must enforce reference-index units');
    const box=document.querySelector('#results'),sentinel=new El();sentinel.textContent='previous verified result';box.replaceChildren(sentinel);assert.throws(()=>run('renderResults(badUnit.results,badUnit)'),/转折对照结果无法核实/);assert.equal(box.children[0],sentinel);assert.doesNotMatch(recursiveText(box),/已加入.*转折约束/);directionUnitRejected++;
  }
  let directionCoverageRejected=0;
  for(const method of ['image-forward-reference-v2','image-forward-cap-reference-v2']){
    const d=makeForwardSearch(method,90);d.forward_search={accounting_version:'invalid-version'};ctx.badCoverage=d;
    const box=document.querySelector('#results'),sentinel=new El();sentinel.textContent='previous verified result';box.replaceChildren(sentinel);
    assert.throws(()=>run('renderResults(badCoverage.results,badCoverage)'),/覆盖统计无法核实/);assert.equal(box.children[0],sentinel);assert.doesNotMatch(recursiveText(box),/已加入.*转折约束/);
    run('applyRecognition(directionImageX)');box.replaceChildren();document.querySelector('#candidateWindowLength').value='90';const pending=run('search()'),call=calls.shift();respond(call,d);await pending;assert.match(box.textContent,/覆盖统计无法核实/);assert.doesNotMatch(recursiveText(box),/已加入.*转折约束/);directionCoverageRejected++;
  }
  run('applyRecognition(imageX)');
  document.querySelector('#candidateWindowLength').value='48';let pending=run('search()'),call=calls.shift();const generationBefore=run('generation');document.querySelector('#candidateWindowLength').value='128';document.querySelector('#candidateWindowLength').onchange();assert.equal(run('analysisId'),sourceToken);assert.equal(run('generation'),generationBefore);respond(call,makeSearch(48));await pending;assert.match(document.querySelector('#results').textContent,/候选 B 窗口已改变/);assert.equal(run('results.length'),0);
  document.querySelector('#candidateWindowLength').value='9';await run('search()');assert.equal(calls.length,0);assert.match(document.querySelector('#results').textContent,/请选择自动比较/);
  for(const mutate of [d=>d.candidate_window_length=64,d=>d.query_length=90,d=>d.results[0].image_x_profile_correlation=1.1,d=>d.results[0].candidate_window_length=64,d=>d.score_method='ink-centroid-correlation-v1',d=>d.score_method='image-forward-cap-max-reference-v1',d=>d.score_method='image-forward-cap-max-reference-v2']){document.querySelector('#candidateWindowLength').value='90';pending=run('search()');call=calls.shift();const d=makeSearch(90);mutate(d);respond(call,d);await pending;assert.match(document.querySelector('#results').textContent,/窗口不一致/)}
  document.querySelector('#candidateWindowLength').value='auto';pending=run('search()');call=calls.shift();const malformed=makeSearch('auto');malformed.candidate_window_lengths=[48,90];respond(call,malformed);await pending;assert.match(document.querySelector('#results').textContent,/窗口不一致/);
  run('requestAdvice()');call=calls.shift();respond(call,{source:'verified_image_x_profile',advice:'保留实际主图'});await new Promise(r=>setImmediate(r));assert.match(document.querySelector('#advice').children[0].textContent,/图像证据/);
  run('applyRecognition(good)');assert.equal(run('isImageXProfile()'),false);assert.equal(run('imageProfile'),null);assert.equal(run('queryCandles.length'),8);assert.equal(document.querySelector('#candidateWindowControls').hidden,true);assert.equal(document.querySelector('#mainFrame').hidden,false);assert.equal(document.querySelector('#candleDetails').hidden,false);assert.equal(document.querySelector('#searchBasis').value,'verified_candles');assert.equal(document.querySelector('#matchMode').disabled,false);assert.equal(document.querySelector('#showPoints').disabled,false);
  pending=run('search()');call=calls.shift();const oldWarningHit={...makeResult(48),score:90};respond(call,{results:[oldWarningHit],warnings:['旧模式警告原样保留']});await pending;const oldBox=document.querySelector('#results');assert.equal(oldBox.children.some(x=>x.className==='data-details image-x-details'),false);assert.equal(oldBox.children.at(-1).className,'hint');assert.equal(oldBox.children.at(-1).textContent,'旧模式警告原样保留');
  run("applyRecognition(imageX);invalidateRecognition('reset')");assert.equal(run('imageProfile'),null);assert.equal(run('analysisId'),'');assert.equal(document.querySelector('#candidateWindowControls').hidden,true);assert.equal(document.querySelector('#candidateWindowLength').value,'auto');assert.equal(run('canMatch()'),false);

  // Explicit flat rich-ink evidence uses a distribution index, never Pearson.
  const flat=clone(imageX),fp=flat.image_profile,flatMethod='image-forward-flat-w2-reference-v1';
  fp.y_px=ids.map(()=>30);fp.observed_y_variance_px2=ids.map(()=>4/7);fp.observed_y_extents_px=ids.map(()=>[29,32]);fp.recall_y_range_px=[29,32];fp.forward_statistics='flat_gaussian_w2_v1';
  fp.render_config={kind:'fixed_query_mask_v1',family:'palette',palette_rgb:[[80,140,240],[240,156,80]],background_rgb:[25,25,25],foreground_rgb:null,vertical_dominant:false};
  assert.equal(checked(flat),true,'complete flat rich image descriptor');
  for(const edit of [d=>d.image_profile.forward_statistics='other',d=>delete d.image_profile.forward_statistics,d=>delete d.image_profile.recall_y_range_px,d=>delete d.image_profile.observed_y_extents_px,d=>delete d.image_profile.render_config,d=>d.image_profile.observed_y_variance_px2=ids.map(()=>0),d=>d.image_profile.pixel_counts=ids.map(()=>1),d=>d.image_profile.pixel_counts[0]=22,d=>{d.image_profile.y_px[0]=30.5;d.image_profile.observed_y_extents_px[0]=[29,33];d.image_profile.recall_y_range_px=[29,33]}]){
    const d=clone(flat);edit(d);assert.equal(checked(d),false,'flat marker requires complete flat nonempty moments and scope');
  }
  const flatSearch=n=>{
    const d=makeSearch(n);d.score_method=flatMethod;d.score_unit='reference_index';
    for(const hit of d.results){delete hit.image_x_profile_correlation;hit.distance=.2;hit.reference_index=.8;hit.forward_comparison={distance:.2,components:{gaussian_w2_distance:.2},mean_correlation:null,style:'FF',definition:'observed-bin normalized ink mean and standard deviation',aggregation:'mean_euclidean_normalized_mean_std',query_y_range_px:[29,32],candidate_y_range_px:[21,100]}}
    return d;
  };
  ctx.flat=flat;run('applyRecognition(flat)');assert.equal(run('isImageXProfile()'),true);assert.equal(run('queryCandles.length'),0);assert.equal(run('imageProfile.query_candle_count'),null);assert.equal(run('imageProfile.query_ohlc'),null);
  assert.match(document.querySelector('#priceSummary').textContent,/OHLC — · 价格 — · 涨幅 —/);
  for(const n of ['auto',48]){
    document.querySelector('#candidateWindowLength').value=String(n);pending=run('search()');call=calls.shift();const payload=JSON.parse(call.opt.body);
    assert.equal(payload.analysis_id,flat.analysis_id);assert.equal(payload.candidate_window_length,n);assert.equal(payload.search_basis,'image_reference');assert.equal(payload.top_k,20);assert.equal(payload.min_followup_bars,20);
    for(const forbidden of ['candles','query_candle_count','query_length','query_positions','image_profile'])assert.equal(Object.hasOwn(payload,forbidden),false);
    respond(call,flatSearch(n));await pending;assert.equal(calls.length,0,'flat image search must not trigger score advice');assert.equal(run('queryCandles.length'),0);assert.equal(run('results.length'),n==='auto'?2:1);
    const box=document.querySelector('#results'),card=box.children.find(x=>x.className==='result');assert.equal(card.children[0].children[1].textContent,'画面比对指数 0.8000');assert.doesNotMatch(card.children[0].children[1].textContent,/%|相关系数/);assert.match(box.children[0].textContent,/不是识别准确率或上涨概率/);assert.equal(card.children[4].hidden,true);
  }
  for(const edit of [d=>d.score_unit='correlation',d=>d.results[0].reference_index=.9,d=>d.results[0].distance=.3,d=>d.results[0].distance=NaN,d=>d.results[0].forward_comparison.mean_correlation=0,d=>delete d.results[0].forward_comparison.mean_correlation]){
    document.querySelector('#candidateWindowLength').value='48';pending=run('search()');call=calls.shift();const d=flatSearch(48);edit(d);respond(call,d);await pending;assert.match(document.querySelector('#results').textContent,/窗口不一致/);assert.equal(calls.length,0);
  }
  for(const method of ['image-x-profile-correlation-v1','image-forward-reference-v1','image-forward-cap-reference-v1','image-forward-reference-v2','image-forward-cap-reference-v2']){
    document.querySelector('#candidateWindowLength').value='48';pending=run('search()');call=calls.shift();const d=flatSearch(48);d.score_method=method;if(method==='image-x-profile-correlation-v1'){d.score_unit='correlation';d.results[0].image_x_profile_correlation=.8}respond(call,d);await pending;assert.match(document.querySelector('#results').textContent,/窗口不一致/,'legacy method cannot substitute the flat distribution contract');
  }
  run('applyRecognition(imageX)');document.querySelector('#candidateWindowLength').value='48';pending=run('search()');call=calls.shift();respond(call,flatSearch(48));await pending;assert.match(document.querySelector('#results').textContent,/窗口不一致/,'flat method cannot authorize a legacy nonflat analysis');
  const flatDir=process.env.KLINE_FLAT_IMAGE_X_CONTRACT_DIR,flatAnalysis=flatDir&&path.join(flatDir,'offline-analysis.json'),flatResult=flatDir&&path.join(flatDir,'offline-eight-stock-search.json');
  if(flatAnalysis&&flatResult&&fs.existsSync(flatAnalysis)&&fs.existsSync(flatResult)){
    const d=JSON.parse(fs.readFileSync(flatAnalysis)),response=JSON.parse(fs.readFileSync(flatResult));assert.equal(checked(d),true,'actual decoded-pixel offline flat analysis');ctx.actualFlat=d;run('applyRecognition(actualFlat)');document.querySelector('#candidateWindowLength').value='48';pending=run('search()');call=calls.shift();const payload=JSON.parse(call.opt.body);assert.equal(payload.analysis_id,d.analysis_id);assert.equal(payload.candidate_window_length,48);respond(call,response);await pending;assert.ok(run('results.length')>0,'actual read-only eight-stock flat response');assert.equal(run('queryCandles.length'),0);assert.equal(calls.length,0,'actual flat response must not trigger advice');
  }else if(process.env.REQUIRE_FLAT_IMAGE_X_CONTRACT==='1')throw Error('actual offline flat analysis/search fixtures required');
  run("invalidateRecognition('flat contract reset')");assert.equal(run('imageProfile'),null);assert.equal(run('queryCandles.length'),0);assert.equal(run('analysisId'),'');
  const scopeDir=process.env.KLINE_SCOPE_REVIEW_CONTRACT_DIR;
  if(scopeDir){
    const packets={};
    for(const [name,status,notice]of [['recovered','recovered',/复核边缘范围/],['partial','partial',/主图边界截断/],['touch','partial',/无法确认是否完整/]]){
      const d=JSON.parse(fs.readFileSync(path.join(scopeDir,`analysis-${name}.json`)));packets[name]=d;
      assert.equal(checked(d),true,`actual ${name} scope contract`);ctx.scopePacket=d;run('applyRecognition(scopePacket)');
      assert.equal(run('queryCandles.length'),0);assert.equal(run('imageProfile.query_candle_count'),null);assert.equal(run('imageProfile.query_ohlc'),null);
      assert.equal(d.scope_status,status);assert.match(document.querySelector('#analysis').children.at(-1).textContent,notice);
      assert.deepEqual(JSON.parse(run('JSON.stringify(analysisBounds)')),d.image_profile.primary_plot_bounds_px.map((v,i)=>v/d.image_profile.image_size_px[i%2]));
    }
    let badScope=0;
    for(const edit of [d=>d.scope_review.mapped_primary_plot_bounds_px[3]-=1,d=>d.scope_review.submitted_image_size_px[1]+=2,d=>d.scope_review.review_plot_bounds[3]=1.1,d=>d.scope_review.source_image_sha256='b'.repeat(64),d=>d.scope_review.original_primary_plot_bounds_px[0]+=1]){
      const d=clone(packets.recovered);edit(d);assert.equal(checked(d),false,'bad recovered exact-crop proof');badScope++;
    }
    const badTouch=clone(packets.touch);badTouch.image_profile.boundary_clip.touch_unresolved[0].outside_px=[0,0];assert.equal(checked(badTouch),false,'unavailable outside pixel cannot authorize scope');badScope++;
    const badPartial=clone(packets.partial);badPartial.scope_status='recovered';assert.equal(checked(badPartial),false,'partial cannot become recovered');badScope++;
    console.log(JSON.stringify({actual_scope_contracts:3,bad_scope_mapping_contracts:badScope}));
  }else if(process.env.REQUIRE_SCOPE_REVIEW_CONTRACT==='1')throw Error('actual scope recovered/partial/touch fixtures required');
  run("invalidateRecognition('scope contract reset')");
  const fixtureDir=process.env.KLINE_IMAGE_X_CONTRACT_DIR,actual=fixtureDir&&path.join(fixtureDir,'analysis-fixture.json');if(actual&&fs.existsSync(actual)){const d=JSON.parse(fs.readFileSync(actual));assert.equal(checked(d),true,'actual cached offline server analysis contract');run('applyRecognition(probe)');assert.equal(run('analysisId'),d.analysis_id);for(const [kind,name]of [['auto','search-auto-fixture.json'],[90,'search-90-fixture.json']]){const file=path.join(fixtureDir,name);if(!fs.existsSync(file))throw Error(`missing actual ${file}`);document.querySelector('#candidateWindowLength').value=String(kind);pending=run('search()');call=calls.shift();respond(call,JSON.parse(fs.readFileSync(file)));await pending;assert.ok(run('results.length')>0,'actual cached offline search contract');assert.equal(calls.length,0)}}
  else if(process.env.REQUIRE_SERVER_CONTRACT==='1')throw Error('actual offline server fixture required');
  for(const test of ['test_ui.cjs','test_image_evidence_ui.cjs','test_sparse_image_reference_ui.cjs'])cp.execFileSync(process.execPath,[path.join(root,test),candidate],{stdio:'inherit',cwd:root});
  console.log(JSON.stringify({ok:true,rejected_invalid_image_x_contracts:rejected,legacy_suites:3,actual_server_contract:Boolean(actual&&fs.existsSync(actual)),flat_typed_contract:true,flat_invalid_recognition_contracts:9,flat_invalid_result_contracts:6,flat_legacy_method_substitutions_rejected:5,flat_nonflat_method_substitution_rejected:true,flat_actual_server_contract:Boolean(flatAnalysis&&flatResult&&fs.existsSync(flatAnalysis)&&fs.existsSync(flatResult)),query_candle_count:null,default_candidate_window:'auto',v2_valid_math_and_cap_contracts:true,v2_rejected_invalid_direction_contracts:directionRejected,v2_bad_render_preserves_existing_DOM:true,v2_bad_coverage_contracts:directionCoverageRejected,v2_direct_bad_unit_contracts:directionUnitRejected,newmode_details_default_collapsed:true,original_warnings_preserved:true}));
})().catch(e=>{console.error(e);process.exitCode=1});
