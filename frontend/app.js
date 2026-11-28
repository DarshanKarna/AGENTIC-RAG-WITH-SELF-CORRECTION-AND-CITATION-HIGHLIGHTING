/* ═══════════════════════════════════════════════════════
   app.js  —  Dafa.AI (Nepali Legal RAG Demo)
   API: http://localhost:8000
   ═══════════════════════════════════════════════════════ */

// Local runs talk to the FastAPI backend; the hosted web demo (e.g.
// darshankarna.com.np/dafa/) talks to its own serverless API at ./api.
const IS_LOCAL = ['localhost', '127.0.0.1'].includes(location.hostname);
const API = IS_LOCAL ? 'http://localhost:8001' : location.pathname.replace(/\/[^/]*$/, '');
marked.setOptions({ breaks: true, gfm: true });
lucide.createIcons();

/* ══════════════════════════════════
   LOADING SCREEN
══════════════════════════════════ */
window.addEventListener('load', () => {
  setTimeout(() => {
    const ls = document.getElementById('loading-screen');
    if (ls) ls.classList.add('hidden');
  }, 2000); // Wait for the 2s animation sequence
});

/* ══════════════════════════════════
   TAB NAVIGATION
══════════════════════════════════ */
document.querySelectorAll('.nav-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add('active');
    if (btn.dataset.tab === 'eval') initEval();
  });
});

/* ─── Command Palette Model Selection ─── */
let activeModel = 'qwen-legal';
let activeMode  = 'agentic';

document.querySelectorAll('.mp-item').forEach(item => {
  item.addEventListener('click', () => {
    document.querySelectorAll('.mp-item').forEach(i => i.classList.remove('active'));
    item.classList.add('active');
    activeModel = item.dataset.val;
    activeMode = item.dataset.mode;
  });
});

/* ══════════════════════════════════
   BACKEND STATUS — health ping
══════════════════════════════════ */
const statusInd = document.getElementById('status-indicator');
const statusText = document.getElementById('status-text');

async function pingBackend() {
  try {
    const res = await fetch(`${API}/api/health`, { signal: AbortSignal.timeout(5000) });
    if (res.ok) {
      statusInd.classList.remove('offline');
      statusText.textContent = 'Backend Online';
      return;
    }
  } catch { /* fall through */ }
  statusInd.classList.add('offline');
  statusText.textContent = 'Backend Offline';
}
pingBackend();
setInterval(pingBackend, 15000);

/* ══════════════════════════════════
   WEB DEMO — say what is running, offer questions the corpus can answer
══════════════════════════════════ */
const DEMO_QUESTIONS = [
  'प्रहरी कार्यालयले जाहेरी दरखास्त दर्ता गर्न इन्कार गरेमा के गर्ने?',
  'What is the composition of the National Security Council under the Constitution of Nepal?',
  'अनुचित सम्वृद्धि प्राप्त गरेको व्यक्तिलाई के कस्ता दायित्वहरू हुन्छन्?',
  'What is the Local Consolidated Fund according to the Constitution of Nepal?',
];
function initDemo() {
  if (IS_LOCAL) return;
  document.body.classList.add('is-web-demo');
  const stack = document.querySelector('.tech-stack');
  if (stack) stack.textContent = 'Web demo · Gemini 2.5 Flash · BM25';
  const welcomeEl = document.getElementById('welcome');
  if (!welcomeEl) return;
  const note = document.createElement('div');
  note.className = 'demo-note';
  note.innerHTML = `<strong>Web demo.</strong> Same agentic pipeline (translate, retrieve, grade, generate, NLI critic, self-correct) over the project's 9,295 legal passages, running on Gemini 2.5 Flash with BM25 retrieval. The full system runs Qwen-Legal (8B), bge-m3 and mDeBERTa locally on a GPU. The model picker only switches agentic / baseline mode here.`;
  const list = document.createElement('div');
  list.className = 'demo-qs';
  DEMO_QUESTIONS.forEach(q => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'demo-q';
    b.textContent = q;
    b.addEventListener('click', () => sendQuestion(q));
    list.appendChild(b);
  });
  welcomeEl.append(note, list);
}

/* ══════════════════════════════════
   CHAT — DOM refs
══════════════════════════════════ */
const thread   = document.getElementById('thread');
const welcome  = document.getElementById('welcome');
const qInput   = document.getElementById('q-input');
const sendBtn  = document.getElementById('send-btn');

/* ── helpers ── */
function esc(s) {
  return String(s)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;')
    .replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function hideWelcome() {
  if (welcome) welcome.style.display = 'none';
}
function scrollBottom() {
  thread.scrollTop = thread.scrollHeight;
}

/* ── user bubble ── */
function appendUser(text) {
  hideWelcome();
  const d = document.createElement('div');
  d.className = 'msg-user';
  d.innerHTML = `<div class="msg-user-bubble">${esc(text)}</div>`;
  thread.appendChild(d);
  scrollBottom();
}

/* ── thinking indicator ── */
function showThinking() {
  hideWelcome();
  const d = document.createElement('div');
  d.className = 'msg-think';
  d.id = 'thinking';
  d.innerHTML = `
    <div class="think-dots">
      <span></span><span></span><span></span>
    </div>
    <div class="think-status" id="think-status-text">Thinking...</div>
  `;
  thread.appendChild(d);
  scrollBottom();
  
  const states = ['Thinking...', 'Getting chunks...', 'Formulating...', 'Answering...'];
  let stateIdx = 0;
  const interval = setInterval(() => {
    stateIdx = Math.min(stateIdx + 1, states.length - 1);
    const statusEl = document.getElementById('think-status-text');
    if (statusEl) statusEl.textContent = states[stateIdx];
  }, 7500);

  return () => {
    clearInterval(interval);
    d.remove();
  };
}

/* ─────────────────────────────────────────────
   BUILD RESULT BLOCK
───────────────────────────────────────────── */
function buildResultBlock(data) {
  const { baseline = {}, corrected = {}, inference_time_ms = 0, model_used = '' } = data;

  const hallucinated = baseline.hallucinated_sentences || [];
  const citations    = corrected.citations || [];
  const retries      = hallucinated.length > 0 ? (data.hallucination_retries || hallucinated.length) : 0;

  const nliScores = citations.map(c => c.nli_score).filter(n => typeof n === 'number');
  const avgNli    = nliScores.length ? nliScores.reduce((a,b)=>a+b,0)/nliScores.length : 0;
  const timeS = (inference_time_ms/1000).toFixed(2);
  const nliStr = avgNli > 0 ? `NLI ${avgNli.toFixed(2)}` : 'No citations';

  const mName = (model_used || 'unknown').split(':')[0];
  const hasAgentic = activeMode === 'agentic' || (corrected.answer && corrected.answer.length > 0);
  
  let bodyHtml = hasAgentic 
    ? buildCorrectedBody(corrected.answer || '', citations)
    : buildBaselineBody(baseline.answer || '', hallucinated);

  let techHtml = '';
  let accordionHtml = '';
  
  if (hasAgentic) {
    const techItems = [];
    techItems.push(`<span title="Inference Time"><i data-lucide="clock"></i> ${timeS}s</span>`);
    techItems.push(`<span title="Average NLI Score"><i data-lucide="stamp"></i> ${nliStr}</span>`);
    if (retries > 0) {
      techItems.push(`<span class="rmeta-fix" title="Self-Correction"><i data-lucide="alert-triangle"></i> ${retries} fix${retries!==1?'es':''} applied</span>`);
    }
    
    techHtml = `
      <div class="tech-metrics">
        ${techItems.join('<span class="rmeta-dot">·</span>')}
      </div>
    `;

    const citRows = citations.map((c, i) => {
      const score = typeof c.nli_score === 'number' ? c.nli_score : null;
      const scoreTag = score !== null ? `<span class="nli-v">NLI ${score.toFixed(3)}</span>` : '';
      const src = (c.source_text || '').trim();
      const srcBtn = src
        ? `<button class="cit-src-btn" data-src="${esc(src)}" data-meta="${esc(c.document_id||c.chunk_id||'')}">view source <i data-lucide="external-link"></i></button>`
        : '';
      return `
        <div class="cit-item">
          <div class="cit-sent">${esc(c.sentence || '')}</div>
          <div class="cit-meta">
            ${scoreTag}
            <span class="rmeta-dot">·</span>
            <span class="nli-id">${esc(c.chunk_id || '')}</span>
            ${srcBtn ? `<span class="rmeta-dot">·</span>${srcBtn}` : ''}
          </div>
        </div>`;
    }).join('');

    if (citations.length > 0) {
      accordionHtml = `
        <div class="cit-accordion">
          <div class="cit-acc-head" onclick="toggleCit(this)">
            <i data-lucide="chevron-down" class="cit-chevron"></i>
            <span>${citations.length} Verified Citation${citations.length!==1?'s':''}</span>
          </div>
          <div class="cit-body">${citRows}</div>
        </div>`;
    }
  }

  const block = document.createElement('div');
  block.className = 'result-block';
  block.innerHTML = `
    <div class="answer-card">
      <div class="card-header">
        <div class="model-tag">
          <i data-lucide="cpu"></i> ${esc(mName)}
        </div>
        ${techHtml}
      </div>
      <div class="ans-view">
        ${bodyHtml}
      </div>
      ${accordionHtml}
    </div>`;

  thread.appendChild(block);
  lucide.createIcons({ root: block });
  attachSourcePopups(block);
  scrollBottom();
}

window.toggleCit = function(hd) {
  hd.classList.toggle('open');
  hd.nextElementSibling.classList.toggle('open');
};

/* ─── Baseline body ─── */
function buildBaselineBody(answer, hallucinated) {
  let bodyHtml = answer;
  if (hallucinated.length && answer) {
    hallucinated.forEach(h => {
      const safe = h.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
      bodyHtml = bodyHtml.replace(
        new RegExp(safe, 'g'),
        `<span class="halluc-sent" title="Flagged by NLI critic">${esc(h)}</span>`
      );
    });
    bodyHtml = marked.parse(bodyHtml);
  } else {
    bodyHtml = marked.parse(answer || '*No answer generated.*');
  }
  return bodyHtml;
}

/* ─── Corrected body ─── */
function buildCorrectedBody(answer, citations) {
  let bodyHtml = answer;
  if (citations.length && answer) {
    citations.forEach(c => {
      if (!c.sentence) return;
      const safe   = c.sentence.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
      const score  = typeof c.nli_score === 'number' ? c.nli_score : null;
      const cls    = score !== null && score < 0.85 ? 'warn' : '';
      const chipTt = score !== null ? `NLI ${score.toFixed(3)}` : '';
      const chip   = score !== null
        ? `<span class="nli-chip ${cls}" data-src="${esc(c.source_text||'')}" data-meta="${esc(c.document_id||c.chunk_id||'')}" title="${chipTt}">
             ${score.toFixed(2)}
           </span>`
        : '';
      bodyHtml = bodyHtml.replace(
        new RegExp(safe, 'g'),
        `${esc(c.sentence)}${chip}`
      );
    });
    bodyHtml = `<p>${bodyHtml}</p>`;
  } else {
    bodyHtml = marked.parse(answer || '*No verified answer.*');
  }

  return bodyHtml;
}

/* ══════════════════════════════════
   SOURCE POPUP
══════════════════════════════════ */
let popup = null;
function createPopup(srcText, metaText, x, y) {
  removePopup();
  popup = document.createElement('div');
  popup.className = 'src-popup';
  popup.innerHTML = `
    <div class="src-popup-hd">
      <i data-lucide="file-text"></i> Source Passage
    </div>
    <div class="src-popup-text">${esc(srcText).replace(/\n/g,'<br>')}</div>
    <div class="src-popup-meta">${esc(metaText)}</div>`;
  popup.style.left = `${Math.min(x + 12, window.innerWidth - 420)}px`;
  popup.style.top  = `${Math.min(y + 6, window.innerHeight - 250)}px`;
  document.body.appendChild(popup);
  lucide.createIcons({ root: popup });
}

function removePopup() {
  if (popup) { popup.remove(); popup = null; }
}

function attachSourcePopups(root) {
  root.querySelectorAll('.nli-chip[data-src]').forEach(chip => {
    chip.addEventListener('mouseenter', e => {
      const src  = chip.dataset.src;
      const meta = chip.dataset.meta || '';
      if (src) createPopup(src, meta, e.clientX, e.clientY);
    });
    chip.addEventListener('mouseleave', removePopup);
    chip.addEventListener('mousemove', e => {
      if (popup) {
        popup.style.left = `${Math.min(e.clientX + 12, window.innerWidth - 420)}px`;
        popup.style.top  = `${Math.min(e.clientY + 6,  window.innerHeight - 250)}px`;
      }
    });
  });

  root.querySelectorAll('.cit-src-btn[data-src]').forEach(btn => {
    btn.addEventListener('click', e => {
      e.stopPropagation();
      const src  = btn.dataset.src;
      const meta = btn.dataset.meta || '';
      if (src) createPopup(src, meta, e.clientX, e.clientY);
    });
  });
}

document.addEventListener('click', e => {
  if (popup && !popup.contains(e.target)) removePopup();
});

/* ══════════════════════════════════
   SEND QUESTION
══════════════════════════════════ */
async function sendQuestion(question) {
  question = question.trim();
  if (!question) return;

  qInput.value = '';
  qInput.style.height = 'auto';
  sendBtn.disabled = true;

  appendUser(question);
  const removeThinking = showThinking();

  try {
    const res = await fetch(`${API}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, model: activeModel, mode: activeMode })
    });

    removeThinking();

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      appendErrorMsg(`Error ${res.status}: ${err.detail || 'Request failed'}`);
      return;
    }

    const data = await res.json();
    buildResultBlock(data);

  } catch (e) {
    removeThinking();
    appendErrorMsg(`Network error: ${e.message}. Is the backend running?`);
  } finally {
    sendBtn.disabled = false;
    qInput.focus();
  }
}

function appendErrorMsg(msg) {
  hideWelcome();
  const d = document.createElement('div');
  d.className = 'msg-think';
  d.style.color = 'var(--accent-clay)';
  d.style.borderColor = 'rgba(181, 80, 74, 0.3)';
  d.innerHTML = `<i data-lucide="alert-triangle" style="margin-right: 8px;"></i> ${esc(msg)}`;
  thread.appendChild(d);
  lucide.createIcons({ root: d });
  scrollBottom();
}

sendBtn.addEventListener('click', () => sendQuestion(qInput.value));
initDemo();
qInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendQuestion(qInput.value); }
});
qInput.addEventListener('input', () => {
  qInput.style.height = 'auto';
  qInput.style.height = Math.min(qInput.scrollHeight, 160) + 'px';
});

/* ══════════════════════════════════
   UPLOAD TAB
══════════════════════════════════ */
const dropZone    = document.getElementById('drop-zone');
const fileInp     = document.getElementById('file-inp');
const uploadCard  = document.getElementById('upload-card');
const uploadName  = document.getElementById('upload-name');
const usProg      = document.getElementById('us-prog');
const usError     = document.getElementById('upload-error');
const docList     = document.getElementById('doc-list');
const docCount    = document.getElementById('doc-count');
let   docTotal    = 0;

dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault(); dropZone.classList.remove('drag-over');
  const f = e.dataTransfer.files[0];
  if (f) uploadFile(f);
});
dropZone.addEventListener('click', e => { if (e.target.tagName !== 'LABEL') fileInp.click(); });
fileInp.addEventListener('change', () => { if (fileInp.files[0]) uploadFile(fileInp.files[0]); fileInp.value=''; });

function setStep(step) {
  // width: step 1=25%, 2=50%, 3=75%, 4=100%
  usProg.style.width = (step * 25) + '%';
  document.querySelectorAll('.us-step').forEach(el => {
    const s = parseInt(el.dataset.step);
    if (s < step) {
      el.classList.add('done');
      el.classList.remove('active');
    } else if (s === step) {
      el.classList.add('active');
      el.classList.remove('done');
    } else {
      el.classList.remove('active', 'done');
    }
  });
}

async function uploadFile(file) {
  if (!file.name.toLowerCase().endsWith('.pdf')) { alert('Only PDF files are supported.'); return; }

  uploadCard.style.display = 'block';
  uploadName.textContent   = file.name;
  usError.textContent = '';
  setStep(1); // Parsing

  try {
    const form = new FormData();
    form.append('file', file);
    
    // Simulate chunking
    setTimeout(() => setStep(2), 600);
    
    const res  = await fetch(`${API}/api/upload`, { method:'POST', body: form });
    
    // Simulate embedding
    setStep(3);

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      usError.textContent = `Error: ${err.detail}`;
      return;
    }

    const data = await res.json();
    
    // Complete
    setTimeout(() => {
      setStep(4);
      addDocCard(data.filename, data.chunks_count);
      setTimeout(() => { uploadCard.style.display = 'none'; }, 2500);
    }, 400);

  } catch (err) {
    usError.textContent = `Network error: ${err.message}`;
  }
}

function addDocCard(name, chunks) {
  const empty = docList.querySelector('.empty-state');
  if (empty) empty.remove();

  docTotal++;
  docCount.textContent = docTotal;

  const d = document.createElement('div');
  d.className = 'doc-card';
  d.innerHTML = `
    <div class="doc-card-icon"><i data-lucide="file-text"></i></div>
    <div>
      <div class="doc-card-name">${esc(name)}</div>
      <div class="doc-card-meta">${chunks} chunks · BGE-m3 embeddings</div>
    </div>
    <div class="doc-indexed"><i data-lucide="stamp"></i></div>`;
  docList.appendChild(d);
  lucide.createIcons({ root: d });
}

/* ══════════════════════════════════
   EVAL TAB — KPI + Charts
══════════════════════════════════ */
let evalReady = false;

function initEval() {
  if (evalReady) return;
  evalReady = true;

  /* KPI count-up + bars */
  document.querySelectorAll('.kpi-val').forEach(el => {
    const target = parseFloat(el.dataset.t);
    const t0 = performance.now(), dur = 600;
    const step = ts => {
      const p = Math.min((ts-t0)/dur, 1);
      const e = 1-Math.pow(1-p,3);
      el.textContent = (target*e).toFixed(2);
      if (p<1) requestAnimationFrame(step);
      else el.textContent = target.toFixed(2);
    };
    requestAnimationFrame(step);
  });
  requestAnimationFrame(() => {
    document.querySelectorAll('.kpi-bar').forEach(b => {
      setTimeout(() => { b.style.width = b.dataset.p + '%'; }, 60);
    });
  });

  buildBarChart();
  drawRadar();
}

/* ── Bar chart ── */
const chartData = [
  { label: 'Faithfulness',    base: 0.72, ft: 0.94 },
  { label: 'Answer Rel.',     base: 0.76, ft: 0.91 },
  { label: 'NLI Entailment',  base: 0.79, ft: 0.97 },
  { label: 'Ctx Precision',   base: 0.78, ft: 0.85 },
  { label: 'Ctx Recall',      base: 0.73, ft: 0.78 },
];

function buildBarChart() {
  const wrap = document.getElementById('bar-chart');
  wrap.innerHTML = '';
  chartData.forEach(row => {
    ['base','ft'].forEach(type => {
      const pct = row[type]*100;
      const row_ = document.createElement('div');
      row_.className = 'bcrow';
      row_.innerHTML = `
        <span class="bclabel">${type==='base'?row.label:''}</span>
        <div class="bctrack">
          <div class="bcbar ${type}" style="width:0%" data-w="${pct}"></div>
        </div>
        <span class="bcval ${type}">${row[type]}</span>`;
      wrap.appendChild(row_);
    });
  });
  requestAnimationFrame(() => {
    wrap.querySelectorAll('.bcbar').forEach(b => {
      setTimeout(() => { b.style.width = b.dataset.w + '%'; }, 80);
    });
  });
}

/* ── Radar chart (pure canvas) ── */
function drawRadar() {
  const canvas = document.getElementById('radar');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const cx = W/2, cy = H/2+10, R = Math.min(W,H)/2 - 46;
  const labels  = ['Faithfulness','Answer\nRel.','Ctx\nPrecision','Ctx\nRecall','NLI\nEntailment'];
  const base    = [0.72, 0.76, 0.78, 0.73, 0.79];
  const ft      = [0.94, 0.91, 0.85, 0.78, 0.97];
  const n       = labels.length;

  const pt = (i, v) => {
    const a = (i/n)*2*Math.PI - Math.PI/2;
    return [cx + v*R*Math.cos(a), cy + v*R*Math.sin(a)];
  };

  ctx.clearRect(0,0,W,H);

  /* rings */
  [.25,.5,.75,1].forEach(r => {
    ctx.beginPath();
    for(let i=0;i<n;i++){const[x,y]=pt(i,r);i?ctx.lineTo(x,y):ctx.moveTo(x,y);}
    ctx.closePath();
    ctx.strokeStyle='rgba(255,255,255,.04)'; ctx.lineWidth=1; ctx.stroke();
  });

  /* spokes */
  for(let i=0;i<n;i++){
    const[x,y]=pt(i,1);
    ctx.beginPath(); ctx.moveTo(cx,cy); ctx.lineTo(x,y);
    ctx.strokeStyle='rgba(255,255,255,.04)'; ctx.lineWidth=1; ctx.stroke();
  }

  /* baseline (tertiary) */
  ctx.beginPath();
  base.forEach((v,i)=>{const[x,y]=pt(i,v);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});
  ctx.closePath();
  ctx.fillStyle='rgba(92,98,112,.18)'; ctx.fill();
  ctx.strokeStyle='rgba(92,98,112,.5)'; ctx.lineWidth=1.5; ctx.stroke();

  /* fine-tuned (brass) */
  ctx.beginPath();
  ft.forEach((v,i)=>{const[x,y]=pt(i,v);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});
  ctx.closePath();
  ctx.fillStyle='rgba(201,162,75,.15)'; ctx.fill();
  ctx.strokeStyle='#C9A24B'; ctx.lineWidth=2; ctx.stroke();

  /* labels */
  ctx.fillStyle='rgba(146,153,166,.85)'; ctx.font='11px "IBM Plex Sans",sans-serif'; ctx.textAlign='center';
  labels.forEach((label,i)=>{
    const[x,y]=pt(i,1.24);
    label.split('\n').forEach((l,li)=>ctx.fillText(l,x,y+li*14-(label.split('\n').length-1)*6));
  });

  /* ring values */
  ctx.fillStyle='rgba(92,98,112,.6)'; ctx.font='10px "IBM Plex Mono",monospace'; ctx.textAlign='left';
  [.25,.5,.75,1].forEach(r=>{
    const[x,y]=pt(0,r); ctx.fillText(r.toFixed(2),x+4,y-3);
  });
}
