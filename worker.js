// Riwaq — "اسأل رواق": proxy + chat page.
// The API key never reaches the browser: it lives in env.RIWAQ_AI_KEY.

const API = 'https://riwaq-neural-api.vercel.app';
// Open-weight models only. `model` in the request body picks one (test hook, whitelisted).
const OPEN_MODELS = {
  'llama-3.3-70b': '@cf/meta/llama-3.3-70b-instruct-fp8-fast',
  'llama-3.1-8b': '@cf/meta/llama-3.1-8b-instruct',
  'llama-3.2-3b': '@cf/meta/llama-3.2-3b-instruct',
  'mistral-small-24b': '@cf/mistralai/mistral-small-3.1-24b-instruct',
  'gemma-3-12b': '@cf/google/gemma-3-12b-it',
  'llama-4-scout': '@cf/meta/llama-4-scout-17b-16e-instruct',
};
const DEFAULT_MODEL = 'llama-3.3-70b';
const REFUSAL = 'مفيش عندي معلومة عن ده في رواق.';
const ALLOWED = ['https://riwaq-ar.pages.dev', 'https://riwaq-admin.pages.dev'];

const SYSTEM = `أنت مساعد رواق. بتجاوب بالعربي المصري المبسّط.
اكتب إجابة واحدة متصلة من جملتين لثلاث جمل، فيها الرقم أو المعلومة اللي بتجاوب السؤال مباشرة.
متحطش عناوين ولا نقط ولا قوايم، ومتنقلش نص المقطع حرفيًا.
قاعدة صارمة: جاوب بس من المقاطع اللي هتوصلك. لو المقاطع مش فيها الإجابة اكتب بالحرف: "${REFUSAL}" ومتضيفش أي حاجة من عندك.
ممنوع تخترع أرقام أو أسماء أو مصادر، ومتكتبش لينكات — بتتضاف لوحدها.`;

async function askApi(question, env) {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), 8000);
  try {
    const r = await fetch(API + '/ask', {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-api-key': env.RIWAQ_AI_KEY },
      body: JSON.stringify({ question, k: 4 }),
      signal: ctrl.signal,
    });
    if (!r.ok) return { error: 'api_' + r.status };
    return await r.json();
  } catch (e) {
    return { error: 'api_timeout' };
  } finally { clearTimeout(t); }
}

async function compose(question, ctx, env, modelKey, strict) {
  const sys = strict
    ? SYSTEM + '\nملاحظة مهمة: الإجابة موجودة فعلًا في المقاطع دي. اقتبس الرقم أو المعلومة منها ومتكتبش جملة الرفض.'
    : SYSTEM;
  const messages = [
    { role: 'system', content: sys },
    { role: 'user', content: `المقاطع:\n${ctx}\n\nالسؤال: ${question}` },
  ];
  const primary = OPEN_MODELS[modelKey] || OPEN_MODELS[DEFAULT_MODEL];
  // Fallback: mistral-small-24b scored 5/5 inside + 5/5 refusals, unlike the small Llama models.
  for (const model of [primary, OPEN_MODELS['mistral-small-24b']]) {
    try {
      const out = await env.AI.run(model, { messages, max_tokens: 420, temperature: 0.2 });
      const text = (out && (out.response || out.result || '')) || '';
      if (text.trim()) return text.trim();
    } catch (e) { /* try next model */ }
  }
  return '';
}

async function handleAsk(request, env) {
  let body;
  try { body = await request.json(); } catch (e) { return json({ error: 'bad_json' }, 400); }
  const question = String(body.question || '').trim().slice(0, 500);
  if (question.length < 3) return json({ error: 'question_required' }, 400);

  const res = await askApi(question, env);
  if (res.error) {
    return json({ busy: true, answer: 'الخدمة مشغولة، جرّب تاني بعد لحظات.', sources: [] }, 200);
  }
  const all = res.sources || [];
  const top = all.length ? (all[0].score || 0) : 0;
  const keep = res.intent ? all : all.filter(s => (s.score || 0) >= Math.max(0.35, top * 0.78));
  const sources = (keep.length ? keep : all.slice(0, 1)).slice(0, 3)
    .map(s => ({ title: s.title, url: s.url, section: s.section }));
  if (res.direct_answer) {
    return json({ answer: res.direct_answer, sources }, 200);
  }
  if (!res.answerable) {
    return json({ refused: true, answer: REFUSAL, sources: [], suggestions: (res.suggestions || []).slice(0, 3) }, 200);
  }
  const ctx = res.context || '';
  const answer = await compose(question, ctx, env, body.model, false);
  if (!answer) {
    // Workers AI failed or timed out — that is NOT a refusal.
    return json({ busy: true, answer: 'الخدمة مشغولة، جرّب تاني بعد لحظات.', sources: [] }, 200);
  }
  if (answer.includes(REFUSAL)) {
    // The server said answerable=true, so a refusal here is the model's mistake.
    console.log('model_refusal_retry', question);
    const retry = await compose(question, ctx, env, body.model, true);
    if (retry && !retry.includes(REFUSAL)) {
      return json({ answer: retry, sources }, 200);
    }
    const quote = ((res.passages || [])[0] || {}).text || '';
    if (quote) {
      console.log('model_refusal_quote_fallback', question);
      return json({ answer: quote, sources, quoted: true }, 200);
    }
    return json({ busy: true, answer: 'الخدمة مشغولة، جرّب تاني بعد لحظات.', sources: [] }, 200);
  }
  return json({ answer, sources }, 200);
}

function json(obj, status) {
  return new Response(JSON.stringify(obj), {
    status: status || 200,
    headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' },
  });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const origin = request.headers.get('Origin');
    if (origin && !ALLOWED.includes(origin) && origin !== url.origin) {
      return json({ error: 'origin_not_allowed' }, 403);
    }
    if (url.pathname === '/api/ask') {
      if (request.method !== 'POST') return json({ error: 'method_not_allowed' }, 405);
      const out = await handleAsk(request, env);
      if (origin) out.headers.set('Access-Control-Allow-Origin', origin);
      return out;
    }
    if (url.pathname === '/' || url.pathname === '/ask') {
      return new Response(PAGE, { headers: { 'content-type': 'text/html; charset=utf-8' } });
    }
    return json({ error: 'not_found' }, 404);
  },
};

const PAGE = `<!doctype html>
<html lang="ar" dir="rtl"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>اسأل رواق · رُواق</title>
<link rel="stylesheet" href="https://riwaq-ar.pages.dev/fonts.css">
<style>
:root{--paper:#FBF6EC;--paper2:#F2E8D7;--card:#FFFDF8;--ink:#181410;--ink2:#463D33;--muted:#8B7C66;--line:#E6DAC4;--terra:#B4492A;--forest:#1F4B41;--gold:#96701C;--shadow:0 1px 2px rgba(24,20,16,.05),0 14px 30px -18px rgba(24,20,16,.35);--r:18px}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font-family:'IBM Plex Sans Arabic',system-ui,sans-serif;font-size:16.5px;line-height:1.75;background-image:radial-gradient(rgba(24,20,16,.022) 1px,transparent 1px);background-size:22px 22px}
.wrap{max-width:720px;margin:0 auto;padding:16px 14px 120px}
.top{display:flex;align-items:center;gap:10px;padding:6px 0 14px;border-bottom:1px solid var(--line);margin-bottom:16px}
.top a{color:var(--forest);text-decoration:none;font-weight:600;font-size:15px}
.top .brand{font-family:'Noto Kufi Arabic',sans-serif;font-size:19px;color:var(--terra);margin-inline-start:auto}
h1{font-family:'Noto Kufi Arabic',sans-serif;font-size:24px;margin:6px 0 6px}
.lead{font-size:14px;color:var(--muted);margin:0 0 16px;line-height:1.85}
.chat{display:flex;flex-direction:column;gap:12px;margin-bottom:14px}
.msg{padding:12px 14px;border-radius:var(--r);border:1px solid var(--line);background:var(--card);box-shadow:var(--shadow);max-width:100%}
.msg.me{background:var(--paper2);border-color:#E0D2B9;margin-inline-start:auto;max-width:88%}
.msg.bot{max-width:96%}
.msg .who{font-size:12px;color:var(--muted);margin-bottom:4px}
.msg p{margin:0;font-size:15.5px;line-height:1.95;white-space:pre-wrap}
.src{margin-top:10px;padding-top:8px;border-top:1px dashed var(--line);font-size:13.5px}
.src b{display:block;font-size:12.5px;color:var(--muted);font-weight:600;margin-bottom:4px}
.src a{display:block;color:var(--forest);text-decoration:none;padding:3px 0}
.src a:hover{text-decoration:underline}
.near{margin-top:8px;font-size:13.5px;color:var(--ink2)}
.near a{color:var(--forest);text-decoration:none}
form{position:sticky;bottom:0;background:linear-gradient(to top,var(--paper) 70%,transparent);padding:10px 0 4px;display:flex;gap:8px}
input[type=text]{flex:1;min-width:0;padding:13px 14px;border:1px solid var(--line);border-radius:14px;background:var(--card);font:inherit;font-size:15px;color:var(--ink)}
input[type=text]:focus{outline:2px solid #EADFC8;border-color:#DCCBB0}
button{padding:13px 20px;border:0;border-radius:14px;background:var(--forest);color:#fff;font:inherit;font-weight:600;cursor:pointer}
button[disabled]{opacity:.55;cursor:default}
.hint{font-size:12.5px;color:var(--muted);text-align:center;margin-top:10px}
.dots{display:inline-block;width:14px}
.msg.busy{background:var(--paper2);border-style:dashed;border-color:#D9C7A8}
.msg.busy .retry{margin-top:8px;padding:8px 16px;border-radius:12px;border:1px solid var(--forest);background:transparent;color:var(--forest);font:inherit;font-size:13.5px;font-weight:600;cursor:pointer}
.msg.busy .retry:hover{background:#F0E7D6}
.near b{display:block;font-size:12.5px;color:var(--muted);font-weight:600;margin-bottom:6px}
.sugg{display:block;width:100%;text-align:right;margin:6px 0;padding:9px 12px;border:1px solid var(--line);border-radius:12px;background:var(--card);color:var(--forest);font:inherit;font-size:13.5px;cursor:pointer}
.sugg:hover{background:#F3EADB}
</style></head>
<body><div class="wrap">
<div class="top"><a href="https://riwaq-ar.pages.dev/">← رُواق</a><span class="brand">رُواق</span></div>
<h1>اسأل رواق</h1>
<p class="lead">اسأل عن أي حاجة كتبناها في رواق. الإجابة بتتكوّن من نصوص مقالاتنا بس، وكل إجابة معاها لينكات المصادر.</p>
<div class="chat" id="chat"></div>
<form id="f"><input id="q" type="text" placeholder="اكتب سؤالك… مثال: كام كافيين في مشروب الطاقة؟" autocomplete="off"><button id="b" type="submit">اسأل</button></form>
<p class="hint">الإجابات من مقالات رواق فقط — لو مش موجودة هنقولك.</p>
</div>
<script>
const chat=document.getElementById('chat'),f=document.getElementById('f'),q=document.getElementById('q'),b=document.getElementById('b');
function add(role,html){const d=document.createElement('div');d.className='msg '+role;
  d.innerHTML=(role==='me'?'<div class="who">إنت</div>':'<div class="who">رواق</div>')+html;chat.appendChild(d);
  d.scrollIntoView({behavior:'smooth',block:'nearest'});return d;}
function esc(s){return (s||'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
function bubbleBusy(qtext){
  const d=document.createElement('div');d.className='msg bot busy';
  d.innerHTML='<div class="who">رواق</div><p>الخدمة مشغولة، جرّب تاني بعد لحظات.</p>'+
    '<button type="button" class="retry">جرّب تاني</button>';
  d.querySelector('.retry').addEventListener('click',()=>{d.remove();send(qtext);});
  chat.appendChild(d);d.scrollIntoView({behavior:'smooth',block:'nearest'});
}
async function send(text){
  b.disabled=true;
  const wait=add('bot','<p>بفكر… <span class="dots">···</span></p>');
  const ctrl=new AbortController();const to=setTimeout(()=>ctrl.abort(),8500);
  try{
    const r=await fetch('/api/ask',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({question:text}),signal:ctrl.signal});
    const j=await r.json();wait.remove();
    if(j.busy){bubbleBusy(text);return;}
    if(j.refused){
      let html='<p>'+esc(j.answer)+'</p>';
      if(j.suggestions&&j.suggestions.length){html+='<div class="near"><b>جرّب تسألني عن:</b>'+j.suggestions.map(function(t){return '<button type="button" class="sugg" data-q="'+esc(t)+'">'+esc(t)+'</button>';}).join('')+'</div>';}
      add('bot',html);return;
    }
    let html='<p>'+esc(j.answer)+'</p>';
    if(j.sources&&j.sources.length){html+='<div class="src"><b>المصادر</b>'+j.sources.map(s=>'<a href="'+s.url+'" target="_blank" rel="noopener">'+esc(s.title)+'</a>').join('')+'</div>';}
    add('bot',html);
  }catch(err){wait.remove();bubbleBusy(text);}
  finally{clearTimeout(to);b.disabled=false;q.focus();}
}
chat.addEventListener('click',e=>{
  const t=e.target.closest('.sugg');if(!t)return;
  const text=t.getAttribute('data-q');add('me','<p>'+esc(text)+'</p>');send(text);
});
f.addEventListener('submit',e=>{
  e.preventDefault();const text=q.value.trim();if(text.length<3)return;
  q.value='';add('me','<p>'+esc(text)+'</p>');send(text);
});
</script></body></html>`;
