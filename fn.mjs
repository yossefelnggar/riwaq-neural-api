// Cloudflare Pages Function — POST /api/ask
// المفتاح من env.RIWAQ_AI_KEY (Secret في Pages) — عمره ما بيوصل للمتصفح.
// ثلاث حالات: إجابة / رفض (answerable=false من السيرفر) / busy (فشل أو تأخير) — الفشل مش رفض.
// + إجابات مباشرة لأسئلة رواق نفسه · أسئلة مقترحة عند الرفض · إعادة محاولة لو الموديل رفض غلط.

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

export async function onRequestPost({ request, env }) {
  const origin = request.headers.get('Origin');
  if (origin && !ALLOWED.includes(origin)) return json({ error: 'origin_not_allowed' }, 403);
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
