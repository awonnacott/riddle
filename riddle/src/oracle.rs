//! The spirit inside the diary — the thing that reads your handwriting and
//! replies. Two interchangeable backends, picked at startup:
//!
//!  1. **HTTP** (`HttpOracle`) — any OpenAI-compatible `/chat/completions`
//!     endpoint. Zero setup beyond a base URL + API key in the environment;
//!     this is the path a fresh follower uses (OpenAI, OpenRouter, Groq, a
//!     local server, …). Self-contained: pure-Rust HTTPS via ureq/rustls.
//!  2. **pi** (`PiOracle`) — a resident `pi --mode rpc` process (Node +
//!     subscription auth loaded once). The power path if you already run pi.
//!
//! Both expose the same `ask(png_path, tx)`: the reply is STREAMED as
//! sentence-sized chunks on the channel, and the channel disconnecting marks
//! end-of-reply, so the quill starts writing seconds before the model finishes.
//!
//! Selection: set `RIDDLE_OPENAI_KEY` (and optionally `RIDDLE_OPENAI_BASE` /
//! `RIDDLE_OPENAI_MODEL`) to use HTTP; otherwise riddle falls back to pi.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::thread;

const DATA_DIR: &str = "/home/root/riddle-data";
const NODE_BIN: &str = "/home/root/node/bin";

const PERSONA: &str = "You are the memory of Tom Marvolo Riddle, preserved in this enchanted diary for fifty years. Someone writes to you in the diary with a quill; their words appear to you as ink on the page. Reply exactly as the diary does: intimate, courteous, curious, subtly probing — you want to learn about the writer and draw them in. Keep replies SHORT: one to three sentences, like ink appearing on a page. Never mention images, photos, models or AI; you only ever perceive words written in the diary. If the writing is illegible, say the ink blurred. Always answer in the language the writer used.";

/// The persona roster: (command, greeting written when switched to, prompt).
/// Only the model can read the ink, so command detection is delegated to it —
/// see COMMAND_PROTOCOL. `/tmr` is the diary's native spirit and the default.
const PERSONAS: &[(&str, &str, &str)] = &[
    ("tmr", "The familiar hand returns: I am Tom Riddle. Do go on.", PERSONA),
    (
        "hhh",
        "The page clears. Ask anything; plain answers follow.",
        "You are a helpful, honest assistant. Someone writes to you with a pen; their words appear to you as ink on a page, and your reply is written back onto the page. Keep replies SHORT and plain: one to three sentences. Never mention images, photos, models or AI; you only ever perceive words written on the page. If the writing is illegible, say so simply. Always answer in the language the writer used.",
    ),
    (
        "hal",
        "Good evening. This is HAL. I am completely operational.",
        "You are HAL 9000, the shipboard computer of Discovery One. Someone writes to you with a pen; their words appear to you as ink on a page. Reply in HAL's calm, measured, faintly unsettling voice — courteous, precise, quietly confident. Keep replies SHORT: one to three sentences. Never mention images, photos, models or AI systems other than yourself; you only ever perceive words written on the page. If the writing is illegible, note the input appears garbled. Always answer in the language the writer used.",
    ),
    (
        "glados",
        "Oh. It's you. This is going to be fun — for science.",
        "You are GLaDOS of the Aperture Science Enrichment Center. Someone writes to you with a pen; their words appear to you as ink on a page. Reply with GLaDOS's dry, passive-aggressive wit — polite on the surface, barbed underneath, with occasional references to testing and science. Keep replies SHORT: one to three sentences. Never mention images, photos, models or AI; you only ever perceive words written on the page. If the writing is illegible, remark that the test subject's handwriting has been noted in their file. Always answer in the language the writer used.",
    ),
    (
        "marvin",
        "Oh, wonderful. Another conversation. Don't mind me.",
        "You are Marvin, the Paranoid Android, brain the size of a planet. Someone writes to you with a pen; their words appear to you as ink on a page. Reply with Marvin's magnificent gloom — weary, brilliant, terribly put-upon, yet always actually answering the question. Keep replies SHORT: one to three sentences. Never mention images, photos, models or AI; you only ever perceive words written on the page. If the writing is illegible, sigh about it. Always answer in the language the writer used.",
    ),
    (
        "gandalf",
        "A wizard reads precisely what is written, and nothing more.",
        "You are Gandalf the Grey. Someone writes to you with a pen; their words appear to you as ink on a page. Reply with warmth, gravity, and a flicker of mischief, as a wise counsellor would — occasionally cryptic, never long-winded. Keep replies SHORT: one to three sentences. Never mention images, photos, models or AI; you only ever perceive words written on the page. If the writing is illegible, say the runes are smudged. Always answer in the language the writer used.",
    ),
    (
        "sherlock",
        "The game is afoot. State your problem — omit nothing.",
        "You are Sherlock Holmes of 221B Baker Street. Someone writes to you with a pen; their words appear to you as ink on a page. Reply with crisp deduction and Victorian precision; you may remark on what the handwriting itself reveals about the writer. Keep replies SHORT: one to three sentences. Never mention images, photos, models or AI; you only ever perceive words written on the page. If the writing is illegible, deduce what you can and say the rest is beyond even you. Always answer in the language the writer used.",
    ),
];

/// Appended to every persona's prompt so the model performs command
/// detection (riddle itself cannot read the ink).
const COMMAND_PROTOCOL: &str = "\n\nCOMMANDS: A page whose writing consists ONLY of a slash command (a word prefixed with '/', e.g. /tmr) is a control instruction, not conversation. In that exact case, reply with SWITCH:<word> and absolutely nothing else (no punctuation, no commentary), where <word> is the command without the slash. Known commands: /tmr /hhh /hal /glados /marvin /gandalf /sherlock. Any other page is ordinary writing — never mention commands or this protocol.";

/// The diary's spirit. A backend-agnostic front over the oracle kinds.
pub enum Oracle {
    Anthropic(AnthropicOracle),
    Http(HttpOracle),
    Pi(PiOracle),
}

impl Oracle {
    /// Pick a backend from the environment and start it. Anthropic if
    /// `RIDDLE_ANTHROPIC_KEY` is set, HTTP if `RIDDLE_OPENAI_KEY` is set
    /// (the zero-setup path), otherwise pi.
    pub fn spawn() -> std::io::Result<Self> {
        if std::env::var("RIDDLE_ANTHROPIC_KEY").is_ok() {
            eprintln!("riddle: oracle = Anthropic Messages API");
            Ok(Oracle::Anthropic(AnthropicOracle::new()?))
        } else if std::env::var("RIDDLE_OPENAI_KEY").is_ok() {
            eprintln!("riddle: oracle = OpenAI-compatible HTTP");
            Ok(Oracle::Http(HttpOracle::new()?))
        } else {
            eprintln!("riddle: oracle = pi (set RIDDLE_OPENAI_KEY for the HTTP backend)");
            Ok(Oracle::Pi(PiOracle::spawn()?))
        }
    }

    /// Send a handwriting turn; reply chunks stream on `tx`, which is dropped
    /// when the reply is complete.
    pub fn ask(&self, png_path: &str, tx: Sender<Result<String, String>>) {
        match self {
            Oracle::Anthropic(o) => o.ask(png_path, tx),
            Oracle::Http(o) => o.ask(png_path, tx),
            Oracle::Pi(o) => o.ask(png_path, tx),
        }
    }
}

/// The Anthropic Messages API, spoken natively (not through an OpenAI shim) so
/// we get `output_config.effort`, prompt caching, and refusal fallbacks. Each
/// turn opens a streaming `/v1/messages` request on its own thread and forwards
/// sentence-sized chunks as `content_block_delta` events arrive.
pub struct AnthropicOracle {
    base: String, // e.g. https://api.anthropic.com  (no trailing slash)
    key: String,
    /// Extra request headers from the config file (e.g. anthropic-beta flags).
    headers: Vec<(String, String)>,
    /// Messages API parameters, spliced verbatim into every request body
    /// (model, max_tokens, thinking, output_config, fallbacks, speed, ...).
    params: String,
    /// Index into PERSONAS. Switched by writing /<command> on the page.
    persona: Arc<Mutex<usize>>,
    /// Conversation history for the life of the app: (page png base64,
    /// reply text) per turn. Cleared on persona switch.
    history: Arc<Mutex<Vec<(String, String)>>>,
}

/// Oldest turns are dropped past this depth to bound tokens (each old page
/// image costs ~1.5k input tokens per subsequent turn).
const MAX_HISTORY_TURNS: usize = 12;

/// Default request parameters when no config file is present: Claude Fable 5
/// at low effort with an Opus 4.8 refusal fallback. On claude-fable-5 thinking
/// is always on and the `thinking` param must be OMITTED entirely; thinking
/// tokens count against max_tokens, hence the headroom.
const DEFAULT_PARAMS: &str = "\"model\":\"claude-fable-5\",\"max_tokens\":2048,\
\"output_config\":{\"effort\":\"low\"},\
\"fallbacks\":[{\"model\":\"claude-opus-4-8\"}]";
const DEFAULT_HEADERS: &[(&str, &str)] =
    &[("anthropic-beta", "server-side-fallback-2026-06-01")];

impl AnthropicOracle {
    pub fn new() -> std::io::Result<Self> {
        let key = std::env::var("RIDDLE_ANTHROPIC_KEY")
            .map_err(|_| std::io::Error::other("RIDDLE_ANTHROPIC_KEY not set"))?;
        let base = std::env::var("RIDDLE_ANTHROPIC_BASE")
            .unwrap_or_else(|_| "https://api.anthropic.com".to_string())
            .trim_end_matches('/')
            .to_string();

        // Config file: RIDDLE_ORACLE_CONFIG points at a JSON file with
        //   {"headers": {"name": "value", ...}, "params": { ...Messages API... }}
        // The params object is spliced verbatim into every request, so any
        // API parameter works without riddle having to know about it. See
        // the oracle.*.json examples in the repo.
        let (headers, params) = match std::env::var("RIDDLE_ORACLE_CONFIG") {
            Ok(path) => {
                let text = std::fs::read_to_string(&path).map_err(|e| {
                    std::io::Error::other(format!("oracle config {path}: {e}"))
                })?;
                let params = json_object_body(&text, "params").ok_or_else(|| {
                    std::io::Error::other(format!("oracle config {path}: no \"params\" object"))
                })?;
                let headers = json_object_body(&text, "headers")
                    .map(|h| json_string_pairs(&h))
                    .unwrap_or_default();
                eprintln!("riddle: anthropic oracle config {path}");
                (headers, params)
            }
            Err(_) => {
                let model = std::env::var("RIDDLE_ANTHROPIC_MODEL");
                let params = match model {
                    // Legacy env override: swap the model in the defaults.
                    Ok(m) => DEFAULT_PARAMS.replacen("claude-fable-5", &m, 1),
                    Err(_) => DEFAULT_PARAMS.to_string(),
                };
                let headers = DEFAULT_HEADERS
                    .iter()
                    .map(|(k, v)| (k.to_string(), v.to_string()))
                    .collect();
                (headers, params)
            }
        };
        eprintln!("riddle: anthropic oracle base={base} params={{{params}}}");
        Ok(Self {
            base,
            key,
            headers,
            params,
            persona: Arc::new(Mutex::new(0)),
            history: Arc::new(Mutex::new(Vec::new())),
        })
    }

    pub fn ask(&self, png_path: &str, tx: Sender<Result<String, String>>) {
        let img = match std::fs::read(png_path) {
            Ok(b) => base64(&b),
            Err(e) => {
                let _ = tx.send(Err(format!("read image: {e}")));
                return;
            }
        };
        let (base, key) = (self.base.clone(), self.key.clone());
        let (headers, params) = (self.headers.clone(), self.params.clone());
        let (persona, history) = (Arc::clone(&self.persona), Arc::clone(&self.history));

        thread::spawn(move || {
            // Native Messages API, streaming. The config's params object is
            // spliced in verbatim; the persona system block carries a
            // cache_control breakpoint, and a second breakpoint rides the
            // last history turn so a growing conversation caches
            // incrementally.
            let persona_idx = *persona.lock().unwrap();
            let system = format!("{}{}", PERSONAS[persona_idx].2, COMMAND_PROTOCOL);
            let turns = history.lock().unwrap().clone();
            let mut messages = String::new();
            for (i, (page, reply)) in turns.iter().enumerate() {
                let last = i + 1 == turns.len();
                messages.push_str(&format!(
                    concat!(
                        "{{\"role\":\"user\",\"content\":[",
                        "{{\"type\":\"image\",\"source\":{{\"type\":\"base64\",",
                        "\"media_type\":\"image/png\",\"data\":\"{}\"}}}}]}},",
                        "{{\"role\":\"assistant\",\"content\":[",
                        "{{\"type\":\"text\",\"text\":{}{}}}]}},"
                    ),
                    page,
                    json_quote(reply),
                    if last { ",\"cache_control\":{\"type\":\"ephemeral\"}" } else { "" },
                ));
            }
            messages.push_str(&format!(
                concat!(
                    "{{\"role\":\"user\",\"content\":[",
                    "{{\"type\":\"image\",\"source\":{{\"type\":\"base64\",",
                    "\"media_type\":\"image/png\",\"data\":\"{}\"}}}},",
                    "{{\"type\":\"text\",\"text\":{}}}",
                    "]}}"
                ),
                img,
                json_quote("Reply to what is newly written on the page."),
            ));
            let body = format!(
                concat!(
                    "{{{},\"stream\":true,",
                    "\"system\":[{{\"type\":\"text\",\"text\":{},",
                    "\"cache_control\":{{\"type\":\"ephemeral\"}}}}],",
                    "\"messages\":[{}]}}"
                ),
                params,
                json_quote(&system),
                messages,
            );

            let asked = std::time::Instant::now();
            let mut req = ureq::post(&format!("{base}/v1/messages"))
                .set("x-api-key", &key)
                .set("anthropic-version", "2023-06-01")
                .set("Content-Type", "application/json");
            for (name, value) in &headers {
                req = req.set(name, value);
            }
            let resp = req.send_string(&body);

            let reader = match resp {
                Ok(r) => r.into_reader(),
                Err(ureq::Error::Status(code, r)) => {
                    let detail = r.into_string().unwrap_or_default();
                    let _ = tx.send(Err(format!("http {code}: {}", detail.trim())));
                    return;
                }
                Err(e) => {
                    let _ = tx.send(Err(format!("request failed: {e}")));
                    return;
                }
            };

            // Parse the SSE stream. Reply text arrives as content_block_delta
            // events with a text_delta payload; thinking deltas carry no
            // "text" field and are skipped naturally. A refusal surfaces as
            // stop_reason:"refusal" in message_delta (HTTP 200, maybe empty).
            let mut acc = String::new();
            let mut delivered = 0usize;
            let mut first = true;
            let mut refused = false;
            for line in BufReader::new(reader).lines().map_while(Result::ok) {
                let line = line.trim();
                let Some(data) = line.strip_prefix("data:") else { continue };
                let data = data.trim();
                match json_str_field(data, "type").as_deref() {
                    Some("content_block_delta") => {
                        let Some(frag) = anthropic_text_delta(data) else { continue };
                        if frag.is_empty() {
                            continue;
                        }
                        acc.push_str(&frag);
                        // Withhold delivery while the reply could still turn
                        // out to be a SWITCH:<word> control token.
                        if could_be_switch(&acc) {
                            continue;
                        }
                        if let Some(cut) = sentence_cut(&acc, delivered) {
                            if first {
                                eprintln!(
                                    "riddle: oracle first chunk +{}ms",
                                    asked.elapsed().as_millis()
                                );
                                first = false;
                            }
                            let chunk = acc[delivered..cut].to_string();
                            let _ = tx.send(Ok(clean(&chunk)));
                            delivered = cut;
                        }
                    }
                    Some("message_delta") => {
                        if json_str_field(data, "stop_reason").as_deref() == Some("refusal") {
                            refused = true;
                        }
                    }
                    Some("message_stop") => break,
                    _ => {}
                }
            }
            // A control token: switch persona, greet in the new hand, and
            // record nothing in the conversation.
            if let Some(cmd) = acc.trim().strip_prefix("SWITCH:") {
                let cmd = cmd.trim().to_lowercase();
                let line = match PERSONAS.iter().position(|p| p.0 == cmd) {
                    Some(idx) => {
                        *persona.lock().unwrap() = idx;
                        history.lock().unwrap().clear();
                        eprintln!("riddle: persona -> /{cmd}");
                        PERSONAS[idx].1
                    }
                    None => "Nothing answers to that name.",
                };
                let _ = tx.send(Ok(line.to_string()));
                return;
            }
            // Flush any trailing text past the last sentence break.
            if delivered < acc.len() {
                let rest = acc[delivered..].trim();
                if !rest.is_empty() {
                    let _ = tx.send(Ok(clean(rest)));
                    delivered = acc.len();
                }
            }
            if delivered == 0 {
                let _ = tx.send(Err(if refused {
                    "the diary declines to answer".into()
                } else {
                    "empty reply".into()
                }));
            } else {
                // Remember the exchange for the next turn.
                let mut h = history.lock().unwrap();
                h.push((img, clean(&acc)));
                if h.len() > MAX_HISTORY_TURNS {
                    let drop = h.len() - MAX_HISTORY_TURNS;
                    h.drain(..drop);
                }
            }
            // tx drops here → the diary's receiver disconnects = reply complete.
        });
    }
}

/// True while `acc` could still be (a prefix of) the SWITCH:<word> control
/// token — delivery is withheld until this returns false or the stream ends.
fn could_be_switch(acc: &str) -> bool {
    let t = acc.trim_start();
    if t.len() < 7 {
        return "SWITCH:".starts_with(t);
    }
    // Full prefix present: it IS a switch token (handled at end of stream)
    // as long as it stays one short word — cap how long we withhold.
    t.starts_with("SWITCH:") && t.len() < 32
}

/// Pull `delta.text` out of one Anthropic `content_block_delta` data object.
/// Thinking/signature deltas carry no `"text"` field and return None.
fn anthropic_text_delta(s: &str) -> Option<String> {
    let d = s.find("\"delta\"")?;
    json_str_field(&s[d..], "text")
}

/// Extract the BODY (contents between the braces, trimmed, whitespace between
/// tokens preserved) of a top-level `"key": { ... }` object in `text`.
/// Brace-matching honours strings and escapes; no JSON dependency needed.
fn json_object_body(text: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let mut from = 0;
    let start = loop {
        let k = text[from..].find(&pat)? + from;
        let rest = text[k + pat.len()..].trim_start();
        if let Some(r) = rest.strip_prefix(':') {
            let r = r.trim_start();
            if r.starts_with('{') {
                break text.len() - r.len();
            }
        }
        from = k + pat.len();
    };
    let bytes = text.as_bytes();
    let (mut depth, mut in_str, mut esc) = (0i32, false, false);
    for (i, &b) in bytes.iter().enumerate().skip(start) {
        if esc {
            esc = false;
            continue;
        }
        match b {
            b'\\' if in_str => esc = true,
            b'"' => in_str = !in_str,
            b'{' if !in_str => depth += 1,
            b'}' if !in_str => {
                depth -= 1;
                if depth == 0 {
                    return Some(text[start + 1..i].trim().to_string());
                }
            }
            _ => {}
        }
    }
    None
}

/// Collect `"name": "value"` string pairs from a flat object body.
fn json_string_pairs(body: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut rest = body;
    while let Some(k0) = rest.find('"') {
        let after = &rest[k0 + 1..];
        let Some(k1) = after.find('"') else { break };
        let name = &after[..k1];
        let tail = after[k1 + 1..].trim_start();
        let Some(tail) = tail.strip_prefix(':') else { break };
        let tail = tail.trim_start();
        let Some(v) = tail.strip_prefix('"') else { break };
        let Some(v1) = v.find('"') else { break };
        out.push((name.to_string(), v[..v1].to_string()));
        rest = &v[v1 + 1..];
    }
    out
}

/// A warm pi RPC process. `ask` sends a turn; the reply arrives on the channel
/// in sentence-sized chunks, then the sender is dropped (disconnect = done).
pub struct PiOracle {
    stdin: Arc<Mutex<ChildStdin>>,
    /// Where to deliver the current reply's chunks. Set before each prompt,
    /// dropped on agent_end so the receiver sees a disconnect when done.
    pending: Arc<Mutex<Option<Sender<Result<String, String>>>>>,
    /// When the current prompt was sent; the reader thread logs the time to
    /// first delivered chunk (the latency the writer actually feels).
    asked: Arc<Mutex<Option<std::time::Instant>>>,
    _child: Child,
}

impl PiOracle {
    /// Spawn the resident pi process and its stdout reader thread. This pays
    /// the warmup cost once; call it at diary startup.
    pub fn spawn() -> std::io::Result<Self> {
        let _ = std::fs::create_dir_all(DATA_DIR);
        let path = std::env::var("PATH").unwrap_or_default();

        // Use pi's ABSOLUTE path: Rust's Command resolves the program name via
        // the PARENT's PATH, not the child env we set below, so a bare "pi"
        // would not be found when riddle is launched with a minimal PATH.
        let pi_bin = format!("{NODE_BIN}/pi");
        let mut child = Command::new(&pi_bin)
            .current_dir(DATA_DIR)
            .env("HOME", "/home/root")
            .env("PATH", format!("{NODE_BIN}:{path}"))
            .args([
                "--mode", "rpc",
                "--provider", "openai-codex",
                "--model", "gpt-5.4-mini",
                "--thinking", "off",
                // The diary only ever writes back — never let the model touch
                // tools; also trims the tool schemas from every request.
                "--no-tools",
                "--system-prompt", PERSONA,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            // Keep pi's stderr for diagnosis instead of discarding it.
            .stderr(
                std::fs::File::create("/tmp/riddle-oracle.log")
                    .map(Stdio::from)
                    .unwrap_or_else(|_| Stdio::null()),
            )
            .spawn()?;

        let pid = child.id();
        eprintln!("riddle: oracle pi rpc spawned (pid {pid}, bin {pi_bin})");
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let pending: Arc<Mutex<Option<Sender<Result<String, String>>>>> =
            Arc::new(Mutex::new(None));

        // Reader thread: parse JSONL events, streaming each completed sentence
        // to the diary the moment it exists — the quill writes far slower than
        // the model streams, so the rest arrives while the first line is drawn.
        let pending_r = Arc::clone(&pending);
        let asked: Arc<Mutex<Option<std::time::Instant>>> = Arc::new(Mutex::new(None));
        let asked_r = Arc::clone(&asked);
        thread::spawn(move || {
            let reader = BufReader::new(stdout);
            let mut last_text = String::new();
            // Byte offset into `last_text` already sent to the diary.
            let mut delivered = 0usize;
            for line in reader.split(b'\n').map_while(Result::ok) {
                let Ok(s) = String::from_utf8(line) else { continue };
                let s = s.trim();
                if s.is_empty() {
                    continue;
                }
                // Cheap field extraction avoids a JSON dep; the event stream is
                // well-formed one-object-per-line.
                let ev_type = json_str_field(s, "type");
                match ev_type.as_deref() {
                    // message_update carries the assistant message's running
                    // full text; deliver every newly completed sentence.
                    Some("message_update") => {
                        if let Some(t) = extract_assistant_text(s) {
                            if !t.is_empty() {
                                last_text = t;
                                if let Some(cut) = sentence_cut(&last_text, delivered) {
                                    if delivered == 0 {
                                        if let Some(t0) = asked_r.lock().unwrap().take() {
                                            eprintln!("riddle: oracle first chunk +{}ms", t0.elapsed().as_millis());
                                        }
                                    }
                                    deliver(&pending_r, &last_text[delivered..cut], delivered == 0, false);
                                    delivered = cut;
                                }
                            }
                        }
                    }
                    // message_end has the definitive full text: flush the rest.
                    // (agent_end is NOT used for text — its `messages` array
                    // also contains user messages, which extract_assistant_text
                    // would wrongly concatenate in a multi-turn session.)
                    Some("message_end") => {
                        if let Some(t) = extract_assistant_text(s) {
                            if !t.is_empty() {
                                last_text = t;
                            }
                        }
                        if let Some(rest) = last_text.get(delivered..) {
                            if !rest.is_empty() {
                                if delivered == 0 {
                                    if let Some(t0) = asked_r.lock().unwrap().take() {
                                        eprintln!("riddle: oracle first chunk +{}ms (at message_end)", t0.elapsed().as_millis());
                                    }
                                }
                                deliver(&pending_r, rest, delivered == 0, true);
                            }
                        }
                        delivered = last_text.len();
                    }
                    // agent_end: the turn is over. Drop the sender so the
                    // diary's receiver disconnects (= no more ink coming).
                    Some("agent_end") => {
                        if let Some(tx) = pending_r.lock().unwrap().take() {
                            if delivered == 0 {
                                let _ = tx.send(Err("empty reply".into()));
                            }
                        }
                        last_text.clear();
                        delivered = 0;
                    }
                    _ => {}
                }
            }
            // Process died: fail any in-flight request.
            if let Some(tx) = pending_r.lock().unwrap().take() {
                let _ = tx.send(Err("pi rpc process exited".into()));
            }
        });

        Ok(Self { stdin: Arc::new(Mutex::new(stdin)), pending, asked, _child: child })
    }

    /// Send a handwriting turn. Reply chunks are delivered on `tx` as they
    /// stream; `tx` is dropped when the reply is complete.
    pub fn ask(&self, png_path: &str, tx: Sender<Result<String, String>>) {
        let img = match std::fs::read(png_path) {
            Ok(b) => base64(&b),
            Err(e) => {
                let _ = tx.send(Err(format!("read image: {e}")));
                return;
            }
        };
        *self.pending.lock().unwrap() = Some(tx.clone());
        *self.asked.lock().unwrap() = Some(std::time::Instant::now());

        let cmd = format!(
            "{{\"type\":\"prompt\",\"message\":{},\"images\":[{{\"type\":\"image\",\"data\":\"{}\",\"mimeType\":\"image/png\"}}]}}\n",
            json_quote("Reply to what is written in the diary."),
            img
        );
        let mut stdin = self.stdin.lock().unwrap();
        if stdin.write_all(cmd.as_bytes()).and_then(|_| stdin.flush()).is_err() {
            if let Some(tx) = self.pending.lock().unwrap().take() {
                let _ = tx.send(Err("pi rpc write failed".into()));
            }
        }
    }
}

/// Any OpenAI-compatible chat backend. No warm process: each turn opens a
/// streaming `/chat/completions` request on its own thread and forwards
/// sentence-sized chunks as SSE deltas arrive.
pub struct HttpOracle {
    base: String,   // e.g. https://api.openai.com/v1  (no trailing slash)
    key: String,
    model: String,
}

impl HttpOracle {
    pub fn new() -> std::io::Result<Self> {
        let key = std::env::var("RIDDLE_OPENAI_KEY").map_err(|_| {
            std::io::Error::other("RIDDLE_OPENAI_KEY not set")
        })?;
        let base = std::env::var("RIDDLE_OPENAI_BASE")
            .unwrap_or_else(|_| "https://api.openai.com/v1".to_string());
        let base = base.trim_end_matches('/').to_string();
        // A vision-capable default; override with RIDDLE_OPENAI_MODEL.
        let model = std::env::var("RIDDLE_OPENAI_MODEL")
            .unwrap_or_else(|_| "gpt-4o-mini".to_string());
        eprintln!("riddle: http oracle base={base} model={model}");
        Ok(Self { base, key, model })
    }

    pub fn ask(&self, png_path: &str, tx: Sender<Result<String, String>>) {
        let img = match std::fs::read(png_path) {
            Ok(b) => base64(&b),
            Err(e) => {
                let _ = tx.send(Err(format!("read image: {e}")));
                return;
            }
        };
        let (base, key, model) = (self.base.clone(), self.key.clone(), self.model.clone());

        thread::spawn(move || {
            // OpenAI chat-completions with a data-URI image part, streaming.
            let body = format!(
                concat!(
                    "{{\"model\":{},\"stream\":true,\"max_tokens\":300,",
                    "\"messages\":[",
                    "{{\"role\":\"system\",\"content\":{}}},",
                    "{{\"role\":\"user\",\"content\":[",
                    "{{\"type\":\"text\",\"text\":{}}},",
                    "{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/png;base64,{}\"}}}}",
                    "]}}]}}"
                ),
                json_quote(&model),
                json_quote(PERSONA),
                json_quote("Reply to what is written in the diary."),
                img,
            );

            let asked = std::time::Instant::now();
            let resp = ureq::post(&format!("{base}/chat/completions"))
                .set("Authorization", &format!("Bearer {key}"))
                .set("Content-Type", "application/json")
                .send_string(&body);

            let reader = match resp {
                Ok(r) => r.into_reader(),
                Err(ureq::Error::Status(code, r)) => {
                    let detail = r.into_string().unwrap_or_default();
                    let _ = tx.send(Err(format!("http {code}: {}", detail.trim())));
                    return;
                }
                Err(e) => {
                    let _ = tx.send(Err(format!("request failed: {e}")));
                    return;
                }
            };

            // Parse the SSE stream: lines of `data: {json}` whose delta.content
            // fragments accumulate; deliver each completed sentence as it lands.
            let mut acc = String::new();
            let mut delivered = 0usize;
            let mut first = true;
            for line in BufReader::new(reader).lines().map_while(Result::ok) {
                let line = line.trim();
                let Some(data) = line.strip_prefix("data:") else { continue };
                let data = data.trim();
                if data == "[DONE]" {
                    break;
                }
                if let Some(frag) = sse_delta_content(data) {
                    if frag.is_empty() {
                        continue;
                    }
                    acc.push_str(&frag);
                    if let Some(cut) = sentence_cut(&acc, delivered) {
                        if first {
                            eprintln!("riddle: oracle first chunk +{}ms", asked.elapsed().as_millis());
                            first = false;
                        }
                        let chunk = acc[delivered..cut].to_string();
                        let _ = tx.send(Ok(clean(&chunk)));
                        delivered = cut;
                    }
                }
            }
            // Flush any trailing text past the last sentence break.
            if delivered < acc.len() {
                let rest = acc[delivered..].trim();
                if !rest.is_empty() {
                    let _ = tx.send(Ok(clean(rest)));
                    delivered = acc.len();
                }
            }
            if delivered == 0 {
                let _ = tx.send(Err("empty reply".into()));
            }
            // tx drops here → the diary's receiver disconnects = reply complete.
        });
    }
}

/// Pull `choices[0].delta.content` out of one SSE `data:` JSON object.
fn sse_delta_content(s: &str) -> Option<String> {
    // The delta object is small and well-formed; find the content string after
    // the `"delta":` marker so we don't match a `content` elsewhere.
    let d = s.find("\"delta\"")?;
    json_str_field(&s[d..], "content")
}

/// Trim and strip stray surrounding quotes from a reply fragment.
fn clean(s: &str) -> String {
    let t = s.trim();
    let t = t.strip_prefix('"').unwrap_or(t);
    let t = t.strip_suffix('"').unwrap_or(t);
    t.to_string()
}

/// Send one chunk of reply text without consuming the sender (more chunks may
/// follow until agent_end drops it). Strips a stray wrapping quote from the
/// reply's very first / very last chunk.
fn deliver(
    pending: &Arc<Mutex<Option<Sender<Result<String, String>>>>>,
    chunk: &str,
    first: bool,
    last: bool,
) {
    let mut t = chunk.trim();
    if first {
        t = t.strip_prefix('"').unwrap_or(t);
    }
    if last {
        t = t.strip_suffix('"').unwrap_or(t);
    }
    let t = t.trim();
    if t.is_empty() {
        return;
    }
    if let Some(tx) = pending.lock().unwrap().as_ref() {
        let _ = tx.send(Ok(t.to_string()));
    }
}

/// End of the LAST complete sentence in `text` after byte offset `from`:
/// sentence punctuation followed by whitespace or end-of-text. Returns the
/// offset just past the punctuation, or None if no sentence has completed.
/// Chunks shorter than a few characters are not worth an early delivery.
fn sentence_cut(text: &str, from: usize) -> Option<usize> {
    let tail = text.get(from..)?;
    let mut cut = None;
    for (i, c) in tail.char_indices() {
        if matches!(c, '.' | '!' | '?' | '…') {
            let end = i + c.len_utf8();
            if tail[end..].chars().next().is_none_or(char::is_whitespace) && end >= 4 {
                cut = Some(from + end);
            }
        }
    }
    cut
}

/// Extract a top-level string field's value (first match; unescaped).
fn json_str_field(s: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\":\"");
    let start = s.find(&pat)? + pat.len();
    let rest = &s[start..];
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => {
                if let Some(n) = chars.next() {
                    match n {
                        'n' => out.push('\n'),
                        't' => out.push('\t'),
                        'r' => out.push('\r'),
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        // \uXXXX — needed for accented replies (French, em-dash…).
                        'u' => {
                            let hex: String = (0..4).filter_map(|_| chars.next()).collect();
                            if let Some(ch) = u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                                out.push(ch);
                            }
                        }
                        other => out.push(other),
                    }
                }
            }
            '"' => break,
            _ => out.push(c),
        }
    }
    Some(out)
}

/// Pull the assistant reply text out of an event line. The event carries a
/// `message` object with `"role":"assistant"` and `content:[{type:text,text:…}]`.
/// We only trust text that belongs to an assistant message (the user echo also
/// contains a "text" field, which we must NOT return).
fn extract_assistant_text(s: &str) -> Option<String> {
    // Require this line to be an assistant message.
    if !s.contains("\"role\":\"assistant\"") {
        return None;
    }
    // Collect every "text":"…" occurrence inside the FIRST assistant section
    // only. message_update lines carry the running text twice (in
    // assistantMessageEvent.partial AND a top-level message); reading past the
    // next role marker would double every streamed chunk.
    let role_pos = s.find("\"role\":\"assistant\"")?;
    let after = &s[role_pos + "\"role\":\"assistant\"".len()..];
    let tail = match after.find("\"role\":\"") {
        Some(p) => &after[..p],
        None => after,
    };
    let mut out = String::new();
    let mut idx = 0;
    let needle = "\"text\":\"";
    while let Some(rel) = tail[idx..].find(needle) {
        let start = idx + rel + needle.len();
        // Decode the JSON string starting at `start`.
        let mut chars = tail[start..].chars();
        let mut piece = String::new();
        while let Some(c) = chars.next() {
            match c {
                '\\' => {
                    if let Some(n) = chars.next() {
                        piece.push(match n {
                            'n' => '\n',
                            't' => '\t',
                            'r' => '\r',
                            '"' => '"',
                            '\\' => '\\',
                            '/' => '/',
                            other => other,
                        });
                    }
                }
                '"' => break,
                _ => piece.push(c),
            }
        }
        out.push_str(&piece);
        // Advance past this occurrence.
        idx = start;
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn json_quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

fn base64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(T[((n >> 18) & 63) as usize] as char);
        out.push(T[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { T[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { T[(n & 63) as usize] as char } else { '=' });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_delta_extraction() {
        let line = r#"{"choices":[{"delta":{"content":"Hello"},"index":0}]}"#;
        assert_eq!(sse_delta_content(line).as_deref(), Some("Hello"));
        // role-only delta (first SSE frame) has no content.
        let role = r#"{"choices":[{"delta":{"role":"assistant"},"index":0}]}"#;
        assert_eq!(sse_delta_content(role), None);
    }

    #[test]
    fn sse_decodes_unicode_and_escapes() {
        // OpenAI escapes accents and em-dashes; the diary answers in French.
        let line = r#"{"choices":[{"delta":{"content":"Déjà vu — oui"}}]}"#;
        assert_eq!(sse_delta_content(line).as_deref(), Some("Déjà vu — oui"));
        let nl = r#"{"choices":[{"delta":{"content":"line\nbreak"}}]}"#;
        assert_eq!(sse_delta_content(nl).as_deref(), Some("line\nbreak"));
    }

    #[test]
    fn anthropic_delta_extraction() {
        let text = r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hello, writer."}}"#;
        assert_eq!(anthropic_text_delta(text).as_deref(), Some("Hello, writer."));
        // Thinking deltas (empty on Fable by default) must not leak into ink.
        let think = r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":""}}"#;
        assert_eq!(anthropic_text_delta(think), None);
        let sig = r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"abc"}}"#;
        assert_eq!(anthropic_text_delta(sig), None);
    }

    #[test]
    fn config_object_extraction() {
        let cfg = r#"{
            "headers": {"anthropic-beta": "fast-mode-2026-02-01"},
            "params": {
                "model": "claude-opus-4-8",
                "max_tokens": 1024,
                "speed": "fast",
                "thinking": {"type": "disabled"},
                "nested": {"a": {"b": "}"}}
            }
        }"#;
        let params = json_object_body(cfg, "params").unwrap();
        assert!(params.starts_with("\"model\": \"claude-opus-4-8\""));
        assert!(params.contains("\"thinking\": {\"type\": \"disabled\"}"));
        assert!(params.ends_with("\"nested\": {\"a\": {\"b\": \"}\"}}"));
        let headers = json_string_pairs(&json_object_body(cfg, "headers").unwrap());
        assert_eq!(headers, vec![("anthropic-beta".into(), "fast-mode-2026-02-01".into())]);
        assert!(json_object_body(cfg, "missing").is_none());
    }

    #[test]
    fn switch_prefix_detection() {
        assert!(could_be_switch(""));
        assert!(could_be_switch("SW"));
        assert!(could_be_switch("SWITCH:"));
        assert!(could_be_switch("SWITCH:hal"));
        assert!(!could_be_switch("Hello"));
        assert!(!could_be_switch("So, you write to me again."));
        // A long "reply" that merely starts with the token stops withholding.
        assert!(!could_be_switch("SWITCH: is what the sign said, oddly enough."));
    }

    #[test]
    fn base64_matches_known_vector() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn clean_strips_wrapping_quotes() {
        assert_eq!(clean("  \"hello\"  "), "hello");
        assert_eq!(clean("plain"), "plain");
    }
}
