use crate::chat_template::{ChatMessage, ToolDefinition, render_qwen3_chat_template};
use crate::sampler::{SamplingParams, StopSequenceFilter};
use crate::scheduler::{FinishReason, InferenceRequest, SchedulerHandle, TokenEvent};
use crate::tokenizer::Qwen3Tokenizer;
use crate::tool_parser::{
    ParsedToolCall, StreamParseEvent, StreamingToolCallParser, parse_assistant_output,
};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

pub const SERVED_MODEL_ID: &str = "qwen3-coder-30b-a3b-4bit";

static NEXT_REQ_ID: AtomicU64 = AtomicU64::new(1);

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn next_completion_id(prefix: &str) -> String {
    let n = NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{n:012x}")
}

#[derive(Clone)]
pub struct AppState {
    pub scheduler: SchedulerHandle,
    pub tokenizer: Arc<Qwen3Tokenizer>,
    pub model_snapshot: String,
    pub max_seq_len: u32,
    pub hardware_model: String,
    pub gpu_name: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum StopInput {
    Single(String),
    Multiple(Vec<String>),
}

impl StopInput {
    fn into_vec(self) -> Vec<String> {
        match self {
            StopInput::Single(s) => vec![s],
            StopInput::Multiple(v) => v,
        }
    }
}

#[derive(Debug, Deserialize, Default)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub tools: Option<Vec<ToolDefinition>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopInput>,
}

#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: String,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopInput>,
}

#[derive(Debug, Serialize)]
struct PromptTokensDetails {
    cached_tokens: usize,
}

#[derive(Debug, Serialize)]
struct UsageStats {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    prompt_tokens_details: PromptTokensDetails,
}

#[derive(Debug, Serialize)]
struct ChatResponseMessage {
    role: &'static str,
    content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<ParsedToolCall>,
}

#[derive(Debug, Serialize)]
struct ChatChoice {
    index: usize,
    message: ChatResponseMessage,
    finish_reason: FinishReason,
}

#[derive(Debug, Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: UsageStats,
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(handle_health))
        .route("/v1/models", get(handle_models))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/completions", post(handle_completions))
        .with_state(state)
}

pub async fn serve_http(addr: SocketAddr, state: AppState) -> anyhow::Result<()> {
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    state.scheduler.shutdown();
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

async fn handle_health(State(state): State<AppState>) -> Response {
    match state.scheduler.health().await {
        Ok(h) => Json(json!({
            "status": "ok",
            "hardware": state.hardware_model,
            "gpu": state.gpu_name,
            "model": SERVED_MODEL_ID,
            "model_snapshot": state.model_snapshot,
            "scheduler": h,
        }))
        .into_response(),
        Err(e) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "status": "error", "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn handle_models(State(state): State<AppState>) -> Response {
    Json(json!({
        "object": "list",
        "data": [{
            "id": SERVED_MODEL_ID,
            "object": "model",
            "created": unix_timestamp(),
            "owned_by": "studio-metal4",
            "max_model_len": state.max_seq_len,
            "kv_precision": "bfloat16"
        }]
    }))
    .into_response()
}

fn error_response(status: StatusCode, msg: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": msg.into(),
                "type": "invalid_request_error",
            }
        })),
    )
        .into_response()
}

fn resolve_sampling(
    tokenizer: &Qwen3Tokenizer,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    repetition_penalty: Option<f32>,
    seed: Option<u64>,
) -> SamplingParams {
    let d = tokenizer.defaults();
    let temp = temperature.unwrap_or(d.temperature).max(0.0);
    // When caller explicitly sets temperature == 0.0, use pure greedy (rep_penalty = 1.0 unless explicitly set).
    let rep = match repetition_penalty {
        Some(r) => r,
        None if temp <= 1e-6 => 1.0,
        None => d.repetition_penalty,
    };
    SamplingParams {
        temperature: temp,
        top_p: top_p.unwrap_or(d.top_p),
        top_k: top_k.unwrap_or(d.top_k),
        repetition_penalty: rep,
        seed,
    }
}

async fn handle_chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    if req.messages.is_empty() {
        return error_response(StatusCode::BAD_REQUEST, "messages must be non-empty");
    }

    let tool_choice_none = req
        .tool_choice
        .as_ref()
        .and_then(Value::as_str)
        .is_some_and(|s| s == "none");
    let active_tools: Vec<ToolDefinition> = if tool_choice_none {
        Vec::new()
    } else {
        req.tools.unwrap_or_default()
    };

    let rendered = render_qwen3_chat_template(&req.messages, &active_tools, true);
    let prompt_tokens = match state.tokenizer.encode_cached(&rendered) {
        Ok(ids) => ids,
        Err(e) => return error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(2048)
        .max(1);
    let sampling = resolve_sampling(
        &state.tokenizer,
        req.temperature,
        req.top_p,
        req.top_k,
        req.repetition_penalty,
        req.seed,
    );
    let stops = req.stop.map(StopInput::into_vec).unwrap_or_default();
    let model_name = req.model.unwrap_or_else(|| SERVED_MODEL_ID.to_string());
    let include_usage = req
        .stream_options
        .as_ref()
        .is_some_and(|o| o.include_usage);

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    if let Err(e) = state.scheduler.submit(InferenceRequest {
        prompt_tokens,
        max_tokens,
        sampling,
        tx: ev_tx,
    }) {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, e.to_string());
    }

    let comp_id = next_completion_id("chatcmpl");
    let created = unix_timestamp();

    if !req.stream {
        let mut dec = state.tokenizer.stream_decoder();
        let mut stop_filter = StopSequenceFilter::new(stops);
        let mut full_text = String::new();
        let mut prompt_tok_cnt = 0usize;
        let mut cached_tok_cnt = 0usize;
        let mut comp_tok_cnt = 0usize;
        let mut finish_reason = FinishReason::Stop;

        while let Some(ev) = ev_rx.recv().await {
            match ev {
                TokenEvent::PrefillComplete {
                    prompt_tokens,
                    cached_tokens,
                    ..
                } => {
                    prompt_tok_cnt = prompt_tokens;
                    cached_tok_cnt = cached_tokens;
                }
                TokenEvent::Token { token_id } => {
                    comp_tok_cnt += 1;
                    if let Ok(piece) = dec.push(token_id)
                        && !piece.is_empty()
                    {
                        let (emit, stopped) = stop_filter.push(&piece);
                        full_text.push_str(&emit);
                        if stopped {
                            finish_reason = FinishReason::Stop;
                            break;
                        }
                    }
                }
                TokenEvent::Finished {
                    reason,
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                } => {
                    prompt_tok_cnt = prompt_tokens;
                    cached_tok_cnt = cached_tokens;
                    comp_tok_cnt = completion_tokens;
                    finish_reason = reason;
                    break;
                }
                TokenEvent::Error(e) => {
                    return error_response(StatusCode::INTERNAL_SERVER_ERROR, e);
                }
            }
        }
        if !stop_filter.is_stopped() {
            if let Ok(rem) = dec.flush() {
                let (emit, _) = stop_filter.push(&rem);
                full_text.push_str(&emit);
            }
            full_text.push_str(&stop_filter.flush());
        }

        let parsed = if !active_tools.is_empty() {
            parse_assistant_output(&full_text, &active_tools)
        } else {
            crate::tool_parser::ParsedAssistantOutput {
                content: Some(full_text),
                tool_calls: Vec::new(),
            }
        };
        if !parsed.tool_calls.is_empty() {
            finish_reason = FinishReason::ToolCalls;
        }

        let resp = ChatCompletionResponse {
            id: comp_id,
            object: "chat.completion",
            created,
            model: model_name,
            choices: vec![ChatChoice {
                index: 0,
                message: ChatResponseMessage {
                    role: "assistant",
                    content: parsed.content,
                    tool_calls: parsed.tool_calls,
                },
                finish_reason,
            }],
            usage: UsageStats {
                prompt_tokens: prompt_tok_cnt,
                completion_tokens: comp_tok_cnt,
                total_tokens: prompt_tok_cnt + comp_tok_cnt,
                prompt_tokens_details: PromptTokensDetails {
                    cached_tokens: cached_tok_cnt,
                },
            },
        };
        return Json(resp).into_response();
    }

    // Streaming SSE path!
    let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
    let tokenizer = state.tokenizer.clone();

    tokio::spawn(async move {
        let mut dec = tokenizer.stream_decoder();
        let mut stop_filter = StopSequenceFilter::new(stops);
        let mut tool_parser = StreamingToolCallParser::new(active_tools);

        // Emit initial role chunk
        let init_chunk = json!({
            "id": comp_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": { "role": "assistant", "content": "" },
                "finish_reason": null
            }]
        });
        if sse_tx
            .send(Ok(Event::default().data(init_chunk.to_string())))
            .await
            .is_err()
        {
            return;
        }

        let mut prompt_tok_cnt = 0usize;
        let mut cached_tok_cnt = 0usize;
        let mut comp_tok_cnt = 0usize;
        let mut finish_reason = FinishReason::Stop;

        while let Some(ev) = ev_rx.recv().await {
            match ev {
                TokenEvent::PrefillComplete {
                    prompt_tokens,
                    cached_tokens,
                    ..
                } => {
                    prompt_tok_cnt = prompt_tokens;
                    cached_tok_cnt = cached_tokens;
                }
                TokenEvent::Token { token_id } => {
                    comp_tok_cnt += 1;
                    if let Ok(piece) = dec.push(token_id)
                        && !piece.is_empty()
                    {
                        let (safe_text, stopped) = stop_filter.push(&piece);
                        if !safe_text.is_empty() {
                            for pev in tool_parser.push(&safe_text) {
                                if !send_chat_delta(&sse_tx, &comp_id, created, &model_name, pev)
                                    .await
                                {
                                    return;
                                }
                            }
                        }
                        if stopped {
                            finish_reason = FinishReason::Stop;
                            break;
                        }
                    }
                }
                TokenEvent::Finished {
                    reason,
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                } => {
                    prompt_tok_cnt = prompt_tokens;
                    cached_tok_cnt = cached_tokens;
                    comp_tok_cnt = completion_tokens;
                    finish_reason = reason;
                    break;
                }
                TokenEvent::Error(e) => {
                    let err_chunk = json!({ "error": { "message": e } });
                    let _ = sse_tx
                        .send(Ok(Event::default().data(err_chunk.to_string())))
                        .await;
                    return;
                }
            }
        }

        // Flush remaining buffered bytes & tool calls
        if !stop_filter.is_stopped() {
            if let Ok(rem) = dec.flush()
                && !rem.is_empty()
            {
                let (safe_text, _) = stop_filter.push(&rem);
                if !safe_text.is_empty() {
                    for pev in tool_parser.push(&safe_text) {
                        if !send_chat_delta(&sse_tx, &comp_id, created, &model_name, pev).await {
                            return;
                        }
                    }
                }
            }
            let tail = stop_filter.flush();
            if !tail.is_empty() {
                for pev in tool_parser.push(&tail) {
                    if !send_chat_delta(&sse_tx, &comp_id, created, &model_name, pev).await {
                        return;
                    }
                }
            }
        }
        for pev in tool_parser.finish() {
            if !send_chat_delta(&sse_tx, &comp_id, created, &model_name, pev).await {
                return;
            }
        }

        if tool_parser.has_tool_calls() {
            finish_reason = FinishReason::ToolCalls;
        }

        let final_chunk = json!({
            "id": comp_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason
            }]
        });
        let _ = sse_tx
            .send(Ok(Event::default().data(final_chunk.to_string())))
            .await;

        if include_usage {
            let usage_chunk = json!({
                "id": comp_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tok_cnt,
                    "completion_tokens": comp_tok_cnt,
                    "total_tokens": prompt_tok_cnt + comp_tok_cnt,
                    "prompt_tokens_details": {
                        "cached_tokens": cached_tok_cnt
                    }
                }
            });
            let _ = sse_tx
                .send(Ok(Event::default().data(usage_chunk.to_string())))
                .await;
        }

        let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
    });

    Sse::new(ReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn send_chat_delta(
    sse_tx: &mpsc::Sender<Result<Event, Infallible>>,
    comp_id: &str,
    created: u64,
    model_name: &str,
    ev: StreamParseEvent,
) -> bool {
    let delta = match ev {
        StreamParseEvent::ContentDelta(text) => json!({ "content": text }),
        StreamParseEvent::ToolCall { index, call } => json!({
            "tool_calls": [{
                "index": index,
                "id": call.id,
                "type": call.call_type,
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments
                }
            }]
        }),
    };
    let chunk = json!({
        "id": comp_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": null
        }]
    });
    sse_tx
        .send(Ok(Event::default().data(chunk.to_string())))
        .await
        .is_ok()
}

async fn handle_completions(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    if req.prompt.is_empty() {
        return error_response(StatusCode::BAD_REQUEST, "prompt must be non-empty");
    }
    let prompt_tokens = match state.tokenizer.encode_cached(&req.prompt) {
        Ok(ids) => ids,
        Err(e) => return error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let max_tokens = req.max_tokens.unwrap_or(256).max(1);
    let sampling = resolve_sampling(
        &state.tokenizer,
        req.temperature,
        req.top_p,
        req.top_k,
        req.repetition_penalty,
        req.seed,
    );
    let stops = req.stop.map(StopInput::into_vec).unwrap_or_default();
    let model_name = req.model.unwrap_or_else(|| SERVED_MODEL_ID.to_string());
    let include_usage = req
        .stream_options
        .as_ref()
        .is_some_and(|o| o.include_usage);

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    if let Err(e) = state.scheduler.submit(InferenceRequest {
        prompt_tokens,
        max_tokens,
        sampling,
        tx: ev_tx,
    }) {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, e.to_string());
    }

    let comp_id = next_completion_id("cmpl");
    let created = unix_timestamp();

    if !req.stream {
        let mut dec = state.tokenizer.stream_decoder();
        let mut stop_filter = StopSequenceFilter::new(stops);
        let mut text = String::new();
        let mut prompt_tok_cnt = 0usize;
        let mut cached_tok_cnt = 0usize;
        let mut comp_tok_cnt = 0usize;
        let mut finish_reason = FinishReason::Stop;

        while let Some(ev) = ev_rx.recv().await {
            match ev {
                TokenEvent::PrefillComplete {
                    prompt_tokens,
                    cached_tokens,
                    ..
                } => {
                    prompt_tok_cnt = prompt_tokens;
                    cached_tok_cnt = cached_tokens;
                }
                TokenEvent::Token { token_id } => {
                    comp_tok_cnt += 1;
                    if let Ok(piece) = dec.push(token_id)
                        && !piece.is_empty()
                    {
                        let (emit, stopped) = stop_filter.push(&piece);
                        text.push_str(&emit);
                        if stopped {
                            finish_reason = FinishReason::Stop;
                            break;
                        }
                    }
                }
                TokenEvent::Finished {
                    reason,
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                } => {
                    prompt_tok_cnt = prompt_tokens;
                    cached_tok_cnt = cached_tokens;
                    comp_tok_cnt = completion_tokens;
                    finish_reason = reason;
                    break;
                }
                TokenEvent::Error(e) => {
                    return error_response(StatusCode::INTERNAL_SERVER_ERROR, e);
                }
            }
        }
        if !stop_filter.is_stopped() {
            if let Ok(rem) = dec.flush() {
                let (emit, _) = stop_filter.push(&rem);
                text.push_str(&emit);
            }
            text.push_str(&stop_filter.flush());
        }

        return Json(json!({
            "id": comp_id,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "text": text,
                "finish_reason": finish_reason
            }],
            "usage": {
                "prompt_tokens": prompt_tok_cnt,
                "completion_tokens": comp_tok_cnt,
                "total_tokens": prompt_tok_cnt + comp_tok_cnt,
                "prompt_tokens_details": {
                    "cached_tokens": cached_tok_cnt
                }
            }
        }))
        .into_response();
    }

    let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
    let tokenizer = state.tokenizer.clone();
    tokio::spawn(async move {
        let mut dec = tokenizer.stream_decoder();
        let mut stop_filter = StopSequenceFilter::new(stops);
        let mut prompt_tok_cnt = 0usize;
        let mut cached_tok_cnt = 0usize;
        let mut comp_tok_cnt = 0usize;
        let mut finish_reason = FinishReason::Stop;

        while let Some(ev) = ev_rx.recv().await {
            match ev {
                TokenEvent::PrefillComplete {
                    prompt_tokens,
                    cached_tokens,
                    ..
                } => {
                    prompt_tok_cnt = prompt_tokens;
                    cached_tok_cnt = cached_tokens;
                }
                TokenEvent::Token { token_id } => {
                    comp_tok_cnt += 1;
                    if let Ok(piece) = dec.push(token_id)
                        && !piece.is_empty()
                    {
                        let (emit, stopped) = stop_filter.push(&piece);
                        if !emit.is_empty() {
                            let chunk = json!({
                                "id": comp_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [{ "index": 0, "text": emit, "finish_reason": null }]
                            });
                            if sse_tx
                                .send(Ok(Event::default().data(chunk.to_string())))
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                        if stopped {
                            finish_reason = FinishReason::Stop;
                            break;
                        }
                    }
                }
                TokenEvent::Finished {
                    reason,
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                } => {
                    prompt_tok_cnt = prompt_tokens;
                    cached_tok_cnt = cached_tokens;
                    comp_tok_cnt = completion_tokens;
                    finish_reason = reason;
                    break;
                }
                TokenEvent::Error(e) => {
                    let _ = sse_tx
                        .send(Ok(Event::default().data(json!({"error": e}).to_string())))
                        .await;
                    return;
                }
            }
        }

        if !stop_filter.is_stopped() {
            let mut rem_all = String::new();
            if let Ok(rem) = dec.flush() {
                let (e, _) = stop_filter.push(&rem);
                rem_all.push_str(&e);
            }
            rem_all.push_str(&stop_filter.flush());
            if !rem_all.is_empty() {
                let chunk = json!({
                    "id": comp_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{ "index": 0, "text": rem_all, "finish_reason": null }]
                });
                let _ = sse_tx
                    .send(Ok(Event::default().data(chunk.to_string())))
                    .await;
            }
        }

        let end_chunk = json!({
            "id": comp_id,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": [{ "index": 0, "text": "", "finish_reason": finish_reason }]
        });
        let _ = sse_tx
            .send(Ok(Event::default().data(end_chunk.to_string())))
            .await;

        if include_usage {
            let usage_chunk = json!({
                "id": comp_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tok_cnt,
                    "completion_tokens": comp_tok_cnt,
                    "total_tokens": prompt_tok_cnt + comp_tok_cnt,
                    "prompt_tokens_details": { "cached_tokens": cached_tok_cnt }
                }
            });
            let _ = sse_tx
                .send(Ok(Event::default().data(usage_chunk.to_string())))
                .await;
        }
        let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
    });

    Sse::new(ReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}
