<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>UAV Path Planning</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#08111f;color:#edf5ff;font-family:Arial,sans-serif}
.sidebar{position:fixed;left:0;top:0;bottom:0;width:240px;background:#101c30;padding:24px 15px;border-right:1px solid #243750;overflow:auto}
.logo{font-size:22px;font-weight:bold;color:#38d9f5}
.sub{font-size:10px;color:#8499b4;letter-spacing:2px;margin:10px 0 32px}
.nav{padding:13px;margin:5px 0;color:#a2b3c9;border-radius:8px;cursor:pointer;font-size:13px}
.nav:hover,.nav.active{background:#173953;color:#3cdef8}
main{margin-left:240px;padding:27px}
header{display:flex;justify-content:space-between;align-items:center;margin-bottom:25px}
h1{font-size:25px;margin:0}
.muted{font-size:12px;color:#8b9fb8;margin-top:8px}
.online{color:#38e1a3;font-size:12px}
.section{display:none}
.section.active{display:block}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
.card{background:#111f34;border:1px solid #263d58;padding:18px;border-radius:12px;margin-bottom:15px}
.metric{font-size:26px;font-weight:bold;margin-top:12px}
.metric-label{font-size:12px;color:#8fa4be}
.layout{display:grid;grid-template-columns:1.4fr 1fr;gap:15px;margin-top:15px}
button,select{background:#173b55;border:1px solid #315b75;color:white;padding:10px 13px;border-radius:7px;margin:4px;cursor:pointer}
button:hover{background:#087e9c}
.primary{background:#087e9c}
.danger{background:#632c3c}
input{width:90px;padding:8px;background:#091426;color:white;border:1px solid #38536e;border-radius:5px}
.controls{display:flex;flex-wrap:wrap;align-items:center;margin:12px 0}
.progress{height:7px;background:#263950;border-radius:10px;margin:12px 0;overflow:hidden}
.bar{height:100%;width:0%;background:#25c9e9;transition:width .3s}
#map,#planningMap{display:grid;grid-template-columns:repeat(14,minmax(0,1fr));gap:3px;max-width:510px;margin:18px auto}
.cell{aspect-ratio:1;background:#263b52;border-radius:3px;cursor:pointer}
.wall{background:#e34f6c}
.start{background:#28d9a0}
.goal{background:#f1bb49}
.path{background:#168eb8}
.uav{background:white;box-shadow:0 0 10px white}
table{width:100%;border-collapse:collapse;font-size:12px}
td,th{padding:12px;border-bottom:1px solid #293b50;text-align:left}
th{color:#8ea6bf}
canvas{width:100%;height:220px}
@media(max-width:850px){
.sidebar{position:relative;width:100%;height:auto;display:flex;flex-wrap:wrap;padding:10px}
.logo{width:100%}.sub{display:none}.nav{padding:9px}
main{margin:0;padding:13px}
.grid{grid-template-columns:repeat(2,1fr)}
.layout{grid-template-columns:1fr}
}
</style>
</head>
<body>

<aside class="sidebar">
<div class="logo">✈ UAV PATH PLANNING</div>
<div class="sub">DQN AUTONOMOUS NAVIGATION</div>
<div class="nav active" onclick="showPage('dashboard',this)">▦ Dashboard</div>
<div class="nav" onclick="showPage('planning',this)">⌖ Path Planning</div>
<div class="nav" onclick="showPage('simulation',this)">✈ UAV Simulation</div>
<div class="nav" onclick="showPage('dqn',this)">◈ DQN Algorithm</div>
<div class="nav" onclick="showPage('analytics',this)">▥ Training Analytics</div>
<div class="nav" onclick="showPage('monitoring',this)">◎ Mission Monitoring</div>
<div class="nav" onclick="showPage('history',this)">◷ Mission History</div>
<div class="nav" onclick="showPage('settings',this)">⚙ Settings</div>
<div class="nav" onclick="showPage('help',this)">ⓘ Documentation</div>
</aside>

<main>
<header>
<div>
<h1>UAV Path Planning</h1>
<div class="muted">Deep Reinforcement Learning | DQN-Based Autonomous Navigation</div>
</div>
<div class="online">● SYSTEM ONLINE</div>
</header>

<section id="dashboard" class="section active">
<h2>Command Dashboard</h2>
<div class="grid">
<div class="card"><div class="metric-label">UAV STATUS</div><div class="metric" id="uavStatus">READY</div></div>
<div class="card"><div class="metric-label">BATTERY</div><div class="metric" id="battery">100%</div></div>
<div class="card"><div class="metric-label">DISTANCE TRAVELLED</div><div class="metric" id="distance">0 m</div></div>
<div class="card"><div class="metric-label">OBSTACLES</div><div class="metric" id="obstacles">0</div></div>
</div>
<div class="layout">
<div class="card">
<h3>Live UAV Navigation</h3>
<div id="map"></div>
<div class="controls">
<button class="primary" onclick="startMission()">▶ Start</button>
<button onclick="pauseMission()">Ⅱ Pause</button>
<button class="danger" onclick="resetMission()">↻ Reset</button>
</div>
<div class="muted">Green: Start | Yellow: Destination | Red: Obstacle | Blue: Path</div>
</div>
<div class="card">
<h3>Mission Information</h3>
<table>
<tr><td>Mission ID</td><td>UAV-001</td></tr>
<tr><td>Algorithm</td><td id="activeAlgorithm">DQN</td></tr>
<tr><td>Start</td><td>(0,0)</td></tr>
<tr><td>Destination</td><td>(13,13)</td></tr>
<tr><td>Current Position</td><td id="coords">(0,0)</td></tr>
<tr><td>Mission Status</td><td id="missionStatus">Pending</td></tr>
</table>
<h4>Battery Health</h4>
<div class="progress"><div class="bar" id="batteryBar" style="width:100%"></div></div>
</div>
</div>
</section>

<section id="planning" class="section">
<div class="card">
<h2>UAV Path Planning Environment</h2>
<p class="muted">Configure the environment and calculate an obstacle-free navigation route.</p>
<div class="controls">
<button onclick="setMode('wall')">Add Obstacles</button>
<button onclick="setMode('erase')">Erase Obstacles</button>
<button onclick="randomWalls()">Random Obstacles</button>
<button onclick="clearWalls()">Clear Obstacles</button>
<button class="primary" onclick="findPath()">Calculate Path</button>
</div>
<label>Algorithm:</label>
<select id="algorithm">
<option>DQN</option>
<option>BFS</option>
<option>A* Search</option>
</select>
<div id="planningMap"></div>
<p id="pathResult" class="muted">Ready to plan a route.</p>
</div>
</section>

<section id="simulation" class="section">
<div class="card">
<h2>UAV Simulation</h2>
<div class="metric" id="simStatus">STANDBY</div>
<p class="muted">Interactive browser-based UAV simulation.</p>
<button class="primary" onclick="startMission()">▶ Launch UAV</button>
<button onclick="pauseMission()">Ⅱ Pause</button>
<button class="danger" onclick="resetMission()">↻ Reset</button>
<h3>Flight Progress</h3>
<div class="progress"><div class="bar" id="simBar"></div></div>
</div>
</section>

<section id="dqn" class="section">
<div class="card">
<h2>Deep Q-Network Configuration</h2>
<p class="muted">Configure the reinforcement learning training parameters.</p>
<div class="grid">
<div><label>Learning Rate</label><br><input id="lr" type="number" value="0.001" step="0.001"></div>
<div><label>Discount Factor</label><br><input id="gamma" type="number" value="0.95" step="0.01"></div>
<div><label>Exploration Rate</label><br><input id="epsilon" type="number" value="1" step="0.1"></div>
<div><label>Episodes</label><br><input id="episodes" type="number" value="100" min="1"></div>
</div>
<div class="controls">
<button class="primary" onclick="train()">▶ Start Training</button>
<button onclick="stopTraining()">Ⅱ Stop</button>
<button onclick="resetTraining()">↻ Reset</button>
</div>
<h3 id="trainingStatus">Training not started</h3>
<div class="progress"><div class="bar" id="trainingBar"></div></div>
<div class="grid">
<div class="card"><div class="metric-label">EPISODE</div><div class="metric" id="episodeCount">0</div></div>
<div class="card"><div class="metric-label">REWARD</div><div class="metric" id="reward">0</div></div>
<div class="card"><div class="metric-label">SUCCESS RATE</div><div class="metric" id="success">0%</div></div>
<div class="card"><div class="metric-label">EPSILON</div><div class="metric" id="epsilonValue">1.00</div></div>
</div>
<p class="muted">Training metrics are currently simulated. Actual DQN neural-network training requires a model backend.</p>
</div>
</section>

<section id="analytics" class="section">
<div class="card">
<h2>Training Analytics</h2>
<canvas id="chart" width="800" height="250"></canvas>
<div class="grid">
<div class="card"><div class="metric-label">EPISODES</div><div class="metric" id="totalEpisodes">0</div></div>
<div class="card"><div class="metric-label">AVERAGE REWARD</div><div class="metric" id="avgReward">0</div></div>
<div class="card"><div class="metric-label">SUCCESS RATE</div><div class="metric" id="analyticsSuccess">0%</div></div>
<div class="card"><div class="metric-label">BEST REWARD</div><div class="metric" id="bestReward">0</div></div>
</div>
</div>
</section>

<section id="monitoring" class="section">
<div class="card">
<h2>Mission Monitoring</h2>
<div class="grid">
<div class="card"><div class="metric-label">FLIGHT STATUS</div><div class="metric" id="monitorStatus">READY</div></div>
<div class="card"><div class="metric-label">BATTERY</div><div class="metric" id="monitorBattery">100%</div></div>
<div class="card"><div class="metric-label">POSITION</div><div class="metric" id="monitorPosition">(0,0)</div></div>
<div class="card"><div class="metric-label">DISTANCE</div><div class="metric" id="monitorDistance">0 m</div></div>
</div>
<button class="primary" onclick="startMission()">Start Mission</button>
<button onclick="pauseMission()">Pause Mission</button>
<button class="danger" onclick="resetMission()">Reset Mission</button>
</div>
</section>

<section id="history" class="section">
<div class="card">
<h2>Mission History</h2>
<table>
<thead><tr><th>Mission</th><th>Algorithm</th><th>Distance</th><th>Status</th></tr></thead>
<tbody id="historyRows"><tr><td colspan="4">No completed missions.</td></tr></tbody>
</table>
</div>
</section>

<section id="settings" class="section">
<div class="card">
<h2>Environment Settings</h2>
<label>Simulation Speed</label>
<select id="speed">
<option value="1000">Slow</option>
<option value="500" selected>Normal</option>
<option value="200">Fast</option>
</select>
<p>Environment Grid: 14 × 14</p>
<button onclick="clearWalls()">Clear Environment</button>
<button onclick="randomWalls()">Generate Environment</button>
</div>
</section>

<section id="help" class="section">
<div class="card">
<h2>Documentation</h2>
<h3>UAV Path Planning</h3>
<p>Autonomous UAV navigation through obstacle avoidance using path planning and reinforcement learning.</p>
<h3>Deep Q-Network</h3>
<p>DQN combines Q-learning with deep neural networks to estimate the value of navigation actions.</p>
<h3>Navigation</h3>
<p>BFS and A* are grid-based pathfinding algorithms. A trained DQN model can learn navigation policies through environmental interaction.</p>
</div>
</section>
</main>

<script>
const N=14,start=0,goal=195;
let walls=new Set(),path=[],position=0,mode='wall';
let timer=null,trainingTimer=null;
let episode=0,rewards=[],battery=100,missionCount=0;

function showPage(id,el){
document.querySelectorAll('.section').forEach(s=>s.classList.remove('active'));
document.getElementById(id).classList.add('active');
document.querySelectorAll('.nav').forEach(n=>n.classList.remove('active'));
el.classList.add('active');
if(id==='analytics')drawChart();
}

function buildMap(id){
let map=document.getElementById(id);
map.innerHTML='';
for(let i=0;i<N*N;i++){
let c=document.createElement('div');
c.className='cell';
c.onclick=()=>editCell(i);
map.appendChild(c);
}
renderMaps();
}

function editCell(i){
if(i===start||i===goal)return;
if(mode==='wall')walls.add(i);
else walls.delete(i);
renderMaps();
}
function setMode(m){mode=m}
function randomWalls(){
walls.clear();
for(let i=0;i<N*N;i++)
if(i!==start&&i!==goal&&Math.random()<.18)walls.add(i);
renderMaps();
}
function clearWalls(){walls.clear();path=[];renderMaps()}

function neighbours(i){
let r=Math.floor(i/N),c=i%N;
return [[r-1,c],[r+1,c],[r,c-1],[r,c+1]]
.filter(([y,x])=>y>=0&&y<N&&x>=0&&x<N)
.map(([y,x])=>y*N+x).filter(x=>!walls.has(x));
}

function findPath(){
let algorithm=document.getElementById('algorithm').value;
let open=[start],came=new Map(),cost=new Map([[start,0]]);
while(open.length){
open.sort((a,b)=>{
let h=x=>Math.abs(Math.floor(x/N)-13)+Math.abs(x%N-13);
return algorithm==='A* Search'?
cost.get(a)+h(a)-cost.get(b)-h(b):
cost.get(a)-cost.get(b);
});
let cur=open.shift();
if(cur===goal)break;
for(let next of neighbours(cur)){
let nc=cost.get(cur)+1;
if(!cost.has(next)||nc<cost.get(next)){
cost.set(next,nc);came.set(next,cur);open.push(next);
}
}
}
path=[];
if(came.has(goal)){
let cur=goal;
while(cur!==start){path.unshift(cur);cur=came.get(cur)}
}
document.getElementById('activeAlgorithm').textContent=algorithm;
document.getElementById('pathResult').textContent=path.length?
'Path found: '+path.length+' navigation steps.':
'No safe path found.';
renderMaps();
}

function renderMaps(){
['map','planningMap'].forEach(id=>{
let map=document.getElementById(id);
if(!map)return;
Array.from(map.children).forEach((c,i)=>{
c.className='cell';
if(walls.has(i))c.classList.add('wall');
else if(i===start)c.classList.add('start');
else if(i===goal)c.classList.add('goal');
else if(path.includes(i))c.classList.add('path');
if(id==='map'&&i===position&&timer)c.classList.add('uav');
});
});
document.getElementById('obstacles').textContent=walls.size;
}

function startMission(){
if(timer)return;
if(!path.length)findPath();
if(!path.length){alert('No valid path available.');return}
if(position===goal)position=start;
document.getElementById('uavStatus').textContent='ACTIVE';
document.getElementById('missionStatus').textContent='Running';
document.getElementById('simStatus').textContent='IN FLIGHT';
document.getElementById('monitorStatus').textContent='ACTIVE';
timer=setInterval(()=>{
if(!path.length){finishMission();return}
position=path.shift();
battery=Math.max(0,battery-.5);
let d=(path.length+1)*5;
let p='('+Math.floor(position/N)+','+position%N+')';
document.getElementById('battery').textContent=Math.round(battery)+'%';
document.getElementById('batteryBar').style.width=battery+'%';
document.getElementById('distance').textContent=d+' m';
document.getElementById('coords').textContent=p;
document.getElementById('simBar').style.width=(d/140*100)+'%';
document.getElementById('monitorBattery').textContent=Math.round(battery)+'%';
document.getElementById('monitorPosition').textContent=p;
document.getElementById('monitorDistance').textContent=d+' m';
renderMaps();
},Number(document.getElementById('speed').value));
}

function finishMission(){
clearInterval(timer);timer=null;
document.getElementById('uavStatus').textContent='COMPLETED';
document.getElementById('missionStatus').textContent='Completed';
document.getElementById('simStatus').textContent='MISSION COMPLETE';
document.getElementById('monitorStatus').textContent='COMPLETED';
missionCount++;
let rows=document.getElementById('historyRows');
if(missionCount===1)rows.innerHTML='';
let tr=rows.insertRow();
tr.innerHTML='<td>UAV-'+missionCount+'</td><td>'+document.getElementById('algorithm').value+'</td><td>Mission distance</td><td>Completed</td>';
renderMaps();
}

function pauseMission(){
clearInterval(timer);timer=null;
document.getElementById('uavStatus').textContent='PAUSED';
document.getElementById('missionStatus').textContent='Paused';
document.getElementById('simStatus').textContent='PAUSED';
document.getElementById('monitorStatus').textContent='PAUSED';
renderMaps();
}

function resetMission(){
clearInterval(timer);timer=null;
position=start;battery=100;path=[];
document.getElementById('uavStatus').textContent='READY';
document.getElementById('missionStatus').textContent='Pending';
document.getElementById('simStatus').textContent='STANDBY';
document.getElementById('monitorStatus').textContent='READY';
document.getElementById('battery').textContent='100%';
document.getElementById('batteryBar').style.width='100%';
document.getElementById('distance').textContent='0 m';
document.getElementById('coords').textContent='(0,0)';
document.getElementById('simBar').style.width='0%';
renderMaps();
}

function train(){
if(trainingTimer)return;
let max=Math.max(1,Math.min(10000,Number(document.getElementById('episodes').value)||100));
episode=0;rewards=[];
trainingTimer=setInterval(()=>{
episode++;
let r=Math.round(10+Math.random()*90);
rewards.push(r);
document.getElementById('episodeCount').textContent=episode;
document.getElementById('reward').textContent=r;
document.getElementById('success').textContent=Math.min(95,episode/max*90).toFixed(0)+'%';
document.getElementById('epsilonValue').textContent=(Math.max(.01,Number(document.getElementById('epsilon').value)*Math.pow(.98,episode))).toFixed(2);
document.getElementById('trainingBar').style.width=episode/max*100+'%';
document.getElementById('totalEpisodes').textContent=episode;
document.getElementById('avgReward').textContent=Math.round(rewards.reduce((a,b)=>a+b,0)/rewards.length);
document.getElementById('bestReward').textContent=Math.max(...rewards);
document.getElementById('analyticsSuccess').textContent=document.getElementById('success').textContent;
drawChart();
if(episode>=max)stopTraining(true);
},100);
document.getElementById('trainingStatus').textContent='Training demonstration running...';
}

function stopTraining(done=false){
clearInterval(trainingTimer);trainingTimer=null;
document.getElementById('trainingStatus').textContent=done?'Training demonstration completed':'Training stopped';
}
function resetTraining(){
stopTraining();episode=0;rewards=[];
['episodeCount','reward','success','totalEpisodes','avgReward','bestReward','analyticsSuccess'].forEach(id=>document.getElementById(id).textContent='0');
document.getElementById('trainingBar').style.width='0%';
document.getElementById('epsilonValue').textContent='1.00';
document.getElementById('trainingStatus').textContent='Training not started';
drawChart();
}
function drawChart(){
let canvas=document.getElementById('chart');
if(!canvas)return;
let ctx=canvas.getContext('2d');
ctx.clearRect(0,0,800,250);
ctx.strokeStyle='#29425c';
for(let i=0;i<5;i++){
ctx.beginPath();ctx.moveTo(40,20+i*50);ctx.lineTo(780,20+i*50);ctx.stroke();
}
if(!rewards.length)return;
ctx.strokeStyle='#35d8f2';ctx.lineWidth=3;ctx.beginPath();
let step=740/Math.max(1,rewards.length-1);
rewards.forEach((v,i)=>{
let x=40+i*step,y=220-v*1.7;
if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);
});
ctx.stroke();
}

buildMap('map');
buildMap('planningMap');
</script>
</body>
</html>
