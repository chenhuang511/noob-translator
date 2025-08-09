// index.js — Polling + Double-Copy, robust clipboard (fallback PowerShell)
import clipboard from 'clipboardy';
import crypto from 'node:crypto';
import fs from 'node:fs';
import {execSync} from 'node:child_process';
import 'dotenv/config';
import OpenAI from 'openai';
import express from 'express';
import { GoogleGenerativeAI } from '@google/generative-ai';

const PORT = Number(process.env.PORT || 3009);
let PAUSED = false;

// OpenAI
const openaiKey   = process.env.OPENAI_API_KEY || '';
const OPENAI_MODEL = process.env.OPENAI_MODEL || 'gpt-4o-mini';
const openai = openaiKey ? new OpenAI({ apiKey: openaiKey }) : null;

// Gemini
const geminiKey   = process.env.GEMINI_API_KEY || '';
const GEMINI_MODEL = process.env.GEMINI_MODEL || 'gemini-1.5-flash-8b';
const genAI = geminiKey ? new GoogleGenerativeAI(geminiKey) : null;

const POLL_MS = Number(process.env.POLL_MS || 600);
const MIN_CHARS = Number(process.env.MIN_CHARS || 3);
const MAX_CHARS = Number(process.env.MAX_CHARS || 4000);
const COOLDOWN_MS = Number(process.env.COOLDOWN_MS || 1200);
const DOUBLE_COPY_WINDOW = Number(process.env.DOUBLE_COPY_WINDOW || 750);
const DEBUG = String(process.env.DEBUG || '0') === '1';

// ---------- tiny logger ----------
const ts = () => new Date().toISOString().replace('T', ' ').slice(0, 19);
const info = (...a) => DEBUG && console.log(ts(), ...a);
const out = (s) => process.stdout.write(s);

// ---- Provider & model selection ----
let PROVIDER = (process.env.PROVIDER || '').toLowerCase() || (process.env.GEMINI_API_KEY ? 'gemini' : 'openai');
console.log(`${ts()} [INIT] Provider=${PROVIDER}`);

// ---------- robust clipboard wrappers ----------
function readClipboardPS() {
    try {
        return execSync(
            'powershell -NoProfile -Command "[Console]::OutputEncoding=[Text.UTF8]; Get-Clipboard -Raw"',
            {encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore']}
        ).replace(/\u0000/g, '');
    } catch {
        return '';
    }
}

function writeClipboardPS(text) {
    try {
        const ps = `powershell -NoProfile -Command "[Console]::InputEncoding=[Text.UTF8]; [Console]::OutputEncoding=[Text.UTF8]; $t=@'\n${text}\n'@; Set-Clipboard -Value $t"`;
        execSync(ps, {stdio: 'ignore'});
    } catch {}
}

function readClipboard() {
    try { return (clipboard.readSync() || ''); }
    catch (e) { info('[CLIPBOARD] clipboardy read failed, fallback PS:', e?.message || e); return readClipboardPS(); }
}

function writeClipboard(text) {
    try { clipboard.writeSync(text); }
    catch (e) { info('[CLIPBOARD] clipboardy write failed, fallback PS:', e?.message || e); writeClipboardPS(text); }
}

// ---------- filters ----------
function looksLikeUrlEmailNumeric(s) {
    const t = s.trim();
    if (/^https?:\/\//i.test(t)) return true;
    if (/^[\w.+-]+@[\w.-]+\.[a-z]{2,}$/i.test(t)) return true;
    if (/^[\d\s.,:;\/-]+$/.test(t)) return true;
    return false;
}
const DENYLIST = [/^copy$/i, /^copied$/i, /^paste$/i, /^untitled( document)?$/i, /^powered by /i, /^select all$/i, /^search with /i];
function isBoilerplate(s) { const t = s.trim(); return DENYLIST.some(rx => rx.test(t)); }
function isVietnameseLikely(s) {
    const viChars = s.match(/[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]/gi);
    const asciiLetters = s.match(/[A-Za-z]/g);
    return (viChars && viChars.length >= 2) && (!asciiLetters || viChars.length >= asciiLetters.length / 3);
}
function looksLikeProse(s) {
    const t = s.trim();
    const words = t.split(/\s+/).filter(w => /[A-Za-zÀ-ỹ]/.test(w)).length;
    const heavy = (t.match(/[{}[\]();=<>\/*\\`]|=>|::/g) || []).length;
    const sentenceMarks = (t.match(/[.?!]\s+[A-Za-zÀ-ỹ]/g) || []).length;
    return (words >= 6 && heavy <= 1) || sentenceMarks >= 1;
}
function looksLikeCodeOrJSON(s) {
    const t = s.trim();
    if (!t) return false;
    if (looksLikeProse(t)) return false;
    if ((t.startsWith('{') && t.endsWith('}')) || (t.startsWith('[') && t.endsWith(']'))) {
        try { JSON.parse(t); return true; } catch {}
    }
    if (/^```[\s\S]*```$/.test(t)) return true;
    if (/^"{0,1}[A-Za-z0-9_\-$]{1,40}"?\s*:\s*(".{0,160}"|\d+|true|false|null)\s*,?\s*$/.test(t)) return true;
    const hasKw = /\b(import|export|from|function|class|const|let|var|return|if|else|for|while|try|catch|await|async|public|private|static|#include|using|namespace|package)\b/i.test(t);
    const hasSyntax = /[{}()[\];=<>]/.test(t) || /=>|::/.test(t);
    if (hasKw && hasSyntax) return true;
    const sym = (t.match(/[{}[\]();=<>\/*\\]|=>|::/g) || []).length;
    const letters = (t.match(/[A-Za-zÀ-ỹ]/g) || []).length;
    if (sym >= 4 && sym >= Math.max(3, Math.floor(letters / 6))) return true;
    if ((t.match(/`/g) || []).length >= 3) return true;
    return false;
}

// ---------- System instructions ----------
const SYSTEM_INSTRUCTIONS = `
You are a precise English-to-Vietnamese translation engine.

Requirements:
- Output ONLY the translated text in Vietnamese.
- No preface, no explanations, no quotes, no markdown, no asterisks.
- Preserve original line breaks and sentence boundaries.
- Maintain the original logic, tone, and nuance of the text.
- Pay special attention to causal relationships, negations, and contrasts.
- Do NOT invert meanings.
- Keep important metaphors and idioms, translating them naturally into Vietnamese while preserving imagery.
- If input is code/config/JSON, return it unchanged.
`;

// ---------- Provider calls ----------
async function translateOpenAI(text) {
    if (!openai) throw new Error('OpenAI client not configured');
    const input = text.length > MAX_CHARS ? text.slice(0, MAX_CHARS) : text;
    const req = { model: OPENAI_MODEL, instructions: SYSTEM_INSTRUCTIONS, input };
    if (!OPENAI_MODEL.includes('nano')) req.temperature = 0;
    const res = await openai.responses.create(req);
    return res.output_text ?? '';
}

async function translateGemini(text) {
    if (!genAI) throw new Error('Gemini client not configured');
    const model = genAI.getGenerativeModel({
        model: GEMINI_MODEL,
        systemInstruction: SYSTEM_INSTRUCTIONS,
        generationConfig: { temperature: 0 }
    });
    const input = text.length > MAX_CHARS ? text.slice(0, MAX_CHARS) : text;
    const result = await model.generateContent(input);
    return result?.response?.text?.() || '';
}

async function translateStrict(text) {
    if (looksLikeCodeOrJSON(text)) return text; // safety
    if (PROVIDER === 'gemini') return translateGemini(text);
    if (PROVIDER === 'openai') return translateOpenAI(text);

    // Fallback: auto-detect by model name if user tự set MODEL ở đâu đó
    const name = (OPENAI_MODEL || '').toLowerCase() + ' ' + (GEMINI_MODEL || '').toLowerCase();
    if (name.includes('gemini')) return translateGemini(text);
    return translateOpenAI(text);
}

// ---------- duplicate guard ----------
const recentHashes = [];
function seenRecently(s) {
    const h = crypto.createHash('md5').update(s).digest('hex');
    if (recentHashes.includes(h)) return true;
    recentHashes.push(h);
    if (recentHashes.length > 10) recentHashes.shift();
    return false;
}

// ---------- state ----------
let lastClipboard = '';
let lastCopyAt = 0;
let lastApiAt = 0;

// Skip lần đầu
(function primeInitialClipboard() {
    try {
        const initial = (readClipboard() || '').trim();
        lastClipboard = initial;
        lastCopyAt = Date.now();
        info('[INIT] Skip-first baseline length =', initial?.length || 0);
    } catch {
        lastClipboard = '';
        lastCopyAt = Date.now();
        info('[INIT] Skip-first baseline set empty (read failed)');
    }
})();

function printResult(src, vi) {
    const block = `\n--- ORIGINAL ---\n${src}\n--- TRANSLATED ---\n${vi}\n`;
    out(block);
    fs.mkdirSync('logs', {recursive: true});
    fs.appendFileSync('logs/poll-log.txt', block);
}

const TRIGGER = (process.env.TRIGGER || 'double').toLowerCase(); // 'double' | 'single'

async function maybeTranslateFromClipboard() {
    if (PAUSED) return;
    let cur = '';
    try { cur = (readClipboard() || '').trim(); } catch { return; }
    if (!cur) return;

    if (cur.length < MIN_CHARS) return;
    if (isBoilerplate(cur)) { info('[SKIP] boilerplate'); return; }
    if (looksLikeUrlEmailNumeric(cur)) { info('[SKIP] url/email/numeric'); return; }

    const now = Date.now();

    if (TRIGGER === 'single') {
        if (cur === lastClipboard) return;
        lastClipboard = cur; lastCopyAt = now;
    } else {
        const same = (cur === lastClipboard);
        const within = (now - lastCopyAt) <= DOUBLE_COPY_WINDOW;
        if (!same) { lastClipboard = cur; lastCopyAt = now; info('[WAIT] first copy; waiting for second copy...'); return; }
        if (!within) { lastCopyAt = now; info('[WAIT] same content but outside window; reset timer'); return; }
    }

    if (looksLikeCodeOrJSON(cur)) { info('[BYPASS] code/JSON'); return; }
    if (isVietnameseLikely(cur)) { info('[BYPASS] looks Vietnamese'); return; }
    if (seenRecently(cur)) { info('[SKIP] duplicate recent'); return; }
    if (now - lastApiAt < COOLDOWN_MS) { info('[SKIP] cooldown'); return; }

    lastApiAt = now;
    try {
        info(`[CALL] translate (${cur.length} chars) via ${PROVIDER}`);
        const vi = await translateStrict(cur);
        printResult(cur, vi);
        // writeClipboard(vi); // nếu muốn ghi đè clipboard
    } catch (e) {
        console.error(ts(), '[ERROR]', String(e?.message || e));
    }
}

console.log(`${ts()} [START] Polling every ${POLL_MS}ms | Provider=${PROVIDER} | OpenAI_Model=${OPENAI_MODEL} | Gemini_Model=${GEMINI_MODEL}`);

// --- ép dịch ngay clipboard hiện tại, bỏ qua trigger (nhưng vẫn qua bộ lọc cơ bản) ---
async function forceTranslateOnce() {
    let cur = '';
    try { cur = (readClipboard() || '').trim(); } catch { return { ok:false, reason:'read_clipboard_failed' }; }
    if (!cur) return { ok:false, reason:'empty' };

    console.log(`${ts()} [CALL] hotkey translate (${cur.length} chars) via ${PROVIDER}`);

    const now = Date.now();
    if (cur.length < MIN_CHARS) return { ok:false, reason:'too_short' };
    if (isBoilerplate(cur))     return { ok:false, reason:'boilerplate' };
    if (looksLikeUrlEmailNumeric(cur)) return { ok:false, reason:'url_or_email_numeric' };
    if (looksLikeCodeOrJSON(cur))      return { ok:false, reason:'looks_like_code_json' };
    if (isVietnameseLikely(cur))       return { ok:false, reason:'looks_vietnamese' };
    if (seenRecently(cur))             return { ok:false, reason:'duplicate_recent' };
    if (now - lastApiAt < COOLDOWN_MS) return { ok:false, reason:'cooldown' };

    lastApiAt = now;
    const vi = await translateStrict(cur);
    printResult(cur, vi);
    // writeClipboard(vi);
    return { ok:true, len:cur.length };
}

function toggleProvider() {
    PROVIDER = (PROVIDER === 'openai') ? 'gemini' : 'openai';
    console.log(`${ts()} [STATE] PROVIDER switched to: ${PROVIDER}`);
}

// --- server mini ---
const app = express();

app.get('/health', (req,res)=> res.json({ ok:true, paused:PAUSED, provider:PROVIDER }));

app.get('/toggle', (req,res)=>{
    PAUSED = !PAUSED;
    console.log(`${ts()} [STATE] PAUSED=${PAUSED}`);
    res.json({ ok:true, paused:PAUSED });
});

app.get('/translate', async (req,res)=>{
    console.log(`${ts()} [HTTP] /translate triggered`);
    try {
        const r = await forceTranslateOnce();
        res.json({ ok: !!r.ok, ...r });
    } catch (e) {
        res.status(500).json({ ok:false, err:String(e?.message||e) });
    }
});

app.get('/switch-provider', (req,res)=>{
    toggleProvider();
    res.json({ ok:true, provider:PROVIDER });
});

app.listen(PORT, ()=> {
    console.log(`${ts()} [HTTP] Listening on http://localhost:${PORT}`);
});

setInterval(maybeTranslateFromClipboard, POLL_MS);
