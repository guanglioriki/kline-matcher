const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const html = fs.readFileSync('static/index.html', 'utf8');
const script = html.split('<script>')[1].split('</script>')[0]
  .split("(async()=>{try{const d=await api('/api/status')")[0];
const element = () => new Proxy({checked:false, value:'', style:{}, classList:{add(){},remove(){}},
  replaceChildren(){}, append(){}, setAttribute(){}, removeAttribute(){}, addEventListener(){}},
  {get:(target,key) => key in target ? target[key] : () => {}});
const document = {querySelector: () => element(), querySelectorAll: () => [], createElement: element};
const context = vm.createContext({document, window:{addEventListener(){}}, fetch:()=>{}, setTimeout(){},
  setInterval(){}, clearInterval(){}, console});
vm.runInContext(script, context);

const target={minimum_similarity:98,match_min_score:98,match_mean_score:98.4,match_max_score:99,match_mean_fit:42,mean_candle_score:75,mean_same_body:45,ranking_day:2,goal:{close6_day2:0,close6_day3_new:0,hit_count:0,waiting:19,unfilled:1,cumulative:Array(20).fill(0),majority_day:null,mean_days:null,median_days:null,mean_worst_pct:-2,worst_pct:-3},index_points:{similarity:2,rise:.6,gain:.4,hit:0,speed:0,early:0},composite_index_status:'shape_early_close6',ranking_eligible:true,ranking_reasons:[],composite_index:3,
  market_top_fraction:21.5/5483,market_rank:22,market_size:5483,analog_count:20,analog_up_count:12,gain_floor_count:8,analog_up_rate:.6,match_date_count:8,analog_blocked_count:1,analog_mean_gain_pct:5};
const frequency={n:20,k:12,frequency:.6};
const view=context.screeningComposite(target,frequency);
assert.ok(view);assert.equal(view.rank,22);assert.equal(view.index,3);
for(const change of [{match_min_score:97.999},{minimum_similarity:0},{index_points:null},{index_points:{similarity:1,rise:.9,gain:.9}},{composite_index:2.9},{composite_index:-1},{market_top_fraction:.2},{market_rank:0},{market_rank:5484},
    {gain_floor_count:7},{gain_floor_count:8.1},{gain_floor_count:13},{gain_floor_count:null},{market_size:0},{ranking_eligible:false},{composite_index_status:'market_percentile'},{analog_count:19},{analog_up_count:16},
    {analog_mean_gain_pct:null},{analog_blocked_count:9},{ranking_reasons:['st_or_delisting_name']}]){
  assert.equal(context.screeningComposite({...target,...change},frequency),null,JSON.stringify(change));
}
assert.equal(context.screeningComposite(target, null), null);
const later={...target,ranking_day:3,gain_floor_count:7,holding:{periods:[{},{
  days:3,positive_count:13,gain_floor_count:9,mean_gain_pct:4.25
}]}};
assert.equal(context.screeningComposite(later,frequency).up,13);
assert.equal(context.screeningComposite(later,frequency).gain,4.25);
for (const patch of [{ranking_day:3},{ranking_day:4},{ranking_day:null},{goal:{...target.goal,close6_day2:1}}])
  assert.equal(context.screeningComposite({...target,...patch},frequency),null);
assert.equal(context.screeningComposite({...later,holding:null},frequency),null);
assert.equal(context.screeningComposite({...later,holding:{periods:[{},{
  days:3,positive_count:13,gain_floor_count:8,mean_gain_pct:6
}]}},frequency),null);
const early={...target,goal:{...target.goal,close6_day2:2,close6_day3_new:5},
  index_points:{...target.index_points,early:3.375},composite_index:6.375};
assert.equal(context.screeningComposite(early,frequency).index,6.375);
assert.equal(context.screeningComposite({...early,goal:{...early.goal,close6_day2:1,close6_day3_new:6}},frequency),null);

const quick={...target,goal:{...target.goal,hit_count:12,waiting:7,majority_day:2,mean_days:2,median_days:2,cumulative:[0,...Array(19).fill(12)]},
  index_points:{...target.index_points,hit:3,speed:3},composite_index:9};
assert.equal(context.screeningComposite(quick,frequency).index,9);
for(const delta of [{majority_day:3},{mean_days:4},{median_days:3},{waiting:8},{cumulative:Array(20).fill(12)}])
  assert.equal(context.screeningComposite({...quick,goal:{...quick.goal,...delta}},frequency),null);
assert.equal(context.screeningComposite({...quick,index_points:{...quick.index_points,speed:4},composite_index:10},frequency),null);
assert.ok(context.enoughGains(11,8)&&!context.enoughGains(11,7)&&context.enoughGains(12,8)&&!context.enoughGains(13,8)&&context.enoughGains(13,9)&&!context.enoughGains(10,10));
 // A display-only comparison uses exactly the same eligible stocks and cases.
const ranking=[['000003',13,3],['000001',11,12],['000002',13,3],['000004',13,5]]
  .map(([symbol,positive_count,analog_mean_gain_pct])=>({symbol,positive_count,analog_mean_gain_pct}));
assert.deepEqual(ranking.slice().sort(context.screeningRiseOrder).map(t=>t.symbol),['000004','000002','000003','000001']);
assert.equal(ranking[0].symbol,'000003');
// Policy check accepts only the new exact-analog sample policy.
const policy = {selection_method:'exact_knn_per_stock_best_v12',minimum_score:98,goal:{sessions:20,net_return:.06,side_cost:.001,price_tick:.01,first_sell_day:2,path_weight:.6,candle_weight:.4,early_close_return:.06},gain_floor:{minimum_pct:3,fraction_of_rises:2/3},index_points:{similarity:60,hit:5,speed:5,rise:5,gain:10,early:15}, minimum_matches:20, maximum_matches:20, query_window:'latest_60_market_sessions_through_as_of',query_length:60, followup_bars:5,source_stock_excluded:true,history_cutoff:'entire_match_and_20_followup_before_query_start',
  outcome:'t1_buy_next_open_sell_second_close_rise',case_report:'t1_with_holding_days_2_to_5', matching:'ohlc60_contour_then_daily_candles', ranking:'day2_then_day3_early_close6',
  industry_classification:'eastmoney_industry_classification_v1'};
assert.ok(context.screeningGapPolicy({minimum_similarity:98,sample_policy:policy, composite_index_definition:'ohlc60_early_close6_v12'}));
for(const gain_floor of [{minimum_pct:2,fraction_of_rises:.5},{minimum_pct:3,fraction_of_rises:.6}])
  assert.ok(!context.screeningGapPolicy({minimum_similarity:98,sample_policy:{...policy,gain_floor},composite_index_definition:'ohlc60_early_close6_v12'}));
assert.ok(!context.screeningGapPolicy({minimum_similarity:98,sample_policy:{...policy, minimum_score:55, selection_method:'per_stock_best_adjacent_gap_v1'}, composite_index_definition:'day5_direction_logit_v3'}));
const f = context.screeningFrequency({status:'complete', sample_count:20, positive_count:12, frequency:.6, displayed_matches_count:20, detail_available:true});
assert.equal(f.n, 20);
assert.equal(context.screeningFrequency({status:'no_samples', sample_count:0, positive_count:0, frequency:null}).n, 0);
assert.equal(context.screeningFrequency({status:'complete', sample_count:21, positive_count:1, frequency:1/21}), null);

assert.doesNotMatch(html,/screenForward|前瞻记录|screeningReplay|回测|指数拆分|达标进度/);
assert.ok(!context.screeningGapPolicy({minimum_similarity:98,sample_policy:{...policy,case_report:undefined},composite_index_definition:'ohlc60_early_close6_v12'}));
console.log(JSON.stringify({ok:true, twenty_shapes:true, similarity_weighted_index:true, tampering_rejected:true}));
