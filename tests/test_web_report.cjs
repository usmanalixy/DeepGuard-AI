const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const html = readFileSync(join(__dirname, '../web/index.html'), 'utf8');
const source = html.match(/<script>([\s\S]*?)<\/script>/)[1];

function setup() {
  const nodes = Object.fromEntries([...html.matchAll(/id="([^"]+)"/g)].map(([,id]) => [
    id, {hidden:true, listeners:{}, addEventListener(event, cb){this.listeners[event]=cb;},
         removeAttribute(key){delete this[key];}}
  ]));
  const downloads = [];
  let response;
  let requests = 0;
  const document = {
    getElementById:id=>nodes[id],
    createElement:()=>({click(){downloads.push({name:this.download, ...this.href});}})
  };
  vm.runInNewContext(source, {
    document,
    fetch:async url=>{
      if(url==='/health') return {json:async()=>({models:['image','video','audio']})};
      requests++;
      return response;
    },
    FormData:class {append(){}},
    Blob:class {constructor(parts, options){this.body=parts.join(''); this.type=options.type;}},
    URL:{createObjectURL:blob=>blob, revokeObjectURL(){}},
    setTimeout:fn=>fn()
  });
  nodes.file.files = [{size:100,name:'private-name.png'}];
  return {
    nodes, downloads, requests:()=>requests,
    respond(payload,ok=true){response={ok,json:async()=>payload};},
    submit:()=>nodes.form.listeners.submit({preventDefault(){}}),
    changeFile:()=>nodes.file.listeners.change(),
    save:()=>nodes.save.onclick(),
    summary:()=>nodes['save-summary'].onclick(),
  };
}

test('video summary preserves score attribution without copying the media or heatmap',async()=>{
  const web=setup();
  const result={kind:'video',score:.55,verdict:'uncertain',score_label:'Temporal GRU model score',
    scope:'12 sampled visual frames; embedded audio is not analysed.',
    limitation:'This model score is not proof that the video is authentic or manipulated.',
    primary_component:'video',heatmap_note:'Spatial model only, not the temporal GRU.',
    heatmap_png_base64:'private-image-payload'};
  web.respond(result);
  await web.submit();
  assert.equal(web.nodes.result.hidden,false);
  assert.equal(web.nodes['cam-title'].textContent,'Spatial model attention (one frame)');
  web.summary();
  web.save();
  const [txt,json]=web.downloads;
  assert.equal(txt.name,'deepguard-summary.txt');
  assert.match(txt.type,/^text\/plain/);
  for(const phrase of ['uncertain','55.0% Temporal GRU model score',result.scope,result.limitation,result.heatmap_note]){
    assert.ok(txt.body.includes(phrase));
  }
  assert.doesNotMatch(txt.body,/private-name|private-image-payload/);
  assert.equal(json.name,'deepguard-report.json');
  assert.deepEqual(JSON.parse(json.body),result);
  assert.equal(web.requests(),1);
});

test('photo summary carries the whole-image limitation and cannot export a stale result',async()=>{
  const web=setup();
  web.summary();
  assert.equal(web.downloads.length,0);
  const limitation='This check cannot tell whether the entire photo was AI-generated.';
  web.respond({kind:'image',score:.2,verdict:'No strong face-swap signal detected',
    score_label:'Face-swap model score',limitation});
  await web.submit();
  web.summary();
  assert.ok(web.downloads[0].body.includes(limitation));
  web.changeFile();
  assert.equal(web.nodes.result.hidden,true);
  web.summary();
  web.save();
  assert.equal(web.downloads.length,1);
  web.respond({detail:'Image not assessed: no sufficiently clear frontal face was detected.'},false);
  await web.submit();
  assert.match(web.nodes.status.textContent,/Image not assessed/);
  web.summary();
  assert.equal(web.downloads.length,1);
  assert.equal(web.nodes.file.disabled,false);
});

test('audio summary describes the four-second scope without assuming a heatmap',async()=>{
  const web=setup();
  web.respond({kind:'audio',score:.7,verdict:'likely manipulated',
    scope:'First four seconds only; not a whole-recording guarantee.'});
  await web.submit();
  web.summary();
  assert.match(web.downloads[0].body,/First four seconds only/);
  assert.doesNotMatch(web.downloads[0].body,/Heatmap interpretation|undefined/);
});
