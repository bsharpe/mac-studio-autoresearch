use crate::chat_template::ToolDefinition;
use crate::profile::ModelProfile;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_CALL_ID: AtomicU64 = AtomicU64::new(1);

fn next_tool_call_id() -> String {
    let n = NEXT_CALL_ID.fetch_add(1, Ordering::Relaxed);
    format!("call_studio_{n:08x}")
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ParsedToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: ParsedToolCallFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ParsedToolCallFunction {
    pub name: String,
    /// OpenAI requires `arguments` to be a serialized JSON object string.
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedAssistantOutput {
    pub content: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ParsedToolCall>,
}

/// Coerce raw XML parameter text according to the tool's JSON Schema parameter type when available.
fn coerce_param_value(raw: &str, param_type: Option<&str>) -> Value {
    let trimmed = raw.trim();
    match param_type {
        Some("integer") => {
            if let Ok(v) = trimmed.parse::<i64>() {
                return Value::Number(v.into());
            }
            if let Ok(v) = trimmed.parse::<u64>() {
                return Value::Number(v.into());
            }
        }
        Some("number") => {
            if let Ok(v) = trimmed.parse::<i64>() {
                return Value::Number(v.into());
            }
            if let Ok(v) = trimmed.parse::<f64>()
                && let Some(n) = serde_json::Number::from_f64(v)
            {
                return Value::Number(n);
            }
        }
        Some("boolean") => match trimmed.to_ascii_lowercase().as_str() {
            "true" => return Value::Bool(true),
            "false" => return Value::Bool(false),
            _ => {}
        },
        Some("array") | Some("object") => {
            if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                return v;
            }
        }
        Some("null") => {
            if trimmed.eq_ignore_ascii_case("null") || trimmed.eq_ignore_ascii_case("none") {
                return Value::Null;
            }
        }
        _ => {}
    }
    Value::String(raw.to_string())
}

fn find_param_type<'a>(
    tools: &'a [ToolDefinition],
    fn_name: &str,
    param_name: &str,
) -> Option<&'a str> {
    let tool = tools.iter().find(|t| t.function.name == fn_name)?;
    let params = tool.function.parameters.as_ref()?.as_object()?;
    let props = params.get("properties")?.as_object()?;
    let field = props.get(param_name)?.as_object()?;
    field.get("type")?.as_str()
}

/// Strip exactly one leading newline and one trailing newline from XML parameter content,
/// matching Qwen3-Coder & Qwen4's `<parameter=name>\nVALUE\n</parameter>` format while preserving
/// intentional multi-line indentation and blank lines inside code!
fn strip_boundary_newlines(s: &str) -> &str {
    let s = s.strip_prefix('\n').unwrap_or(s);
    s.strip_suffix('\n').unwrap_or(s)
}

fn parse_single_tool_call_body(body: &str, tools: &[ToolDefinition]) -> Option<ParsedToolCall> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Format 1: Native Qwen3-Coder / Qwen4 XML format:
    // <function=name>
    // <parameter=k>
    // value
    // </parameter>
    // </function>
    if let Some(fn_start) = trimmed.find("<function=") {
        let after_eq = &trimmed[fn_start + "<function=".len()..];
        let gt_pos = after_eq.find('>')?;
        let fn_name = after_eq[..gt_pos].trim().to_string();
        if fn_name.is_empty() {
            return None;
        }
        let rest = &after_eq[gt_pos + 1..];
        let fn_body = match rest.find("</function>") {
            Some(end) => &rest[..end],
            None => rest,
        };

        let mut args = Map::new();
        let mut cursor = fn_body;
        while let Some(p_start) = cursor.find("<parameter=") {
            let after_p = &cursor[p_start + "<parameter=".len()..];
            let Some(p_gt) = after_p.find('>') else {
                break;
            };
            let p_name = after_p[..p_gt].trim().to_string();
            let val_rest = &after_p[p_gt + 1..];
            let (raw_val, next_cursor) = match val_rest.find("</parameter>") {
                Some(p_end) => (&val_rest[..p_end], &val_rest[p_end + "</parameter>".len()..]),
                None => (val_rest, ""),
            };
            let cleaned = strip_boundary_newlines(raw_val);
            let p_type = find_param_type(tools, &fn_name, &p_name);
            args.insert(p_name, coerce_param_value(cleaned, p_type));
            cursor = next_cursor;
        }

        let arguments = serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".into());
        return Some(ParsedToolCall {
            id: next_tool_call_id(),
            call_type: "function".to_string(),
            function: ParsedToolCallFunction {
                name: fn_name,
                arguments,
            },
        });
    }

    // Format 2: Fallback JSON format: {"name": "...", "arguments": {...}}
    if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed)
        && let Some(Value::String(name)) = obj.get("name")
    {
        let args_str = match obj.get("arguments") {
            Some(Value::String(s)) => s.clone(),
            Some(v) => serde_json::to_string(v).unwrap_or_else(|_| "{}".into()),
            None => "{}".to_string(),
        };
        return Some(ParsedToolCall {
            id: next_tool_call_id(),
            call_type: "function".to_string(),
            function: ParsedToolCallFunction {
                name: name.clone(),
                arguments: args_str,
            },
        });
    }

    None
}

/// Parses a complete assistant response into optional natural-language `content` and
/// structured OpenAI `tool_calls` (Qwen3-Coder default).
///
/// Supports both `<tool_call><function=...>...</function></tool_call>`, bare
/// `<function=...>...</function>` (with optional trailing `</tool_call>`, a known
/// Qwen3-Coder-30B-A3B output pattern), and fallback JSON `<tool_call>{...}</tool_call>`.
pub fn parse_assistant_output(raw: &str, tools: &[ToolDefinition]) -> ParsedAssistantOutput {
    parse_assistant_output_for_profile(ModelProfile::Qwen3Coder, raw, tools, false)
}

/// Profile-aware assistant output parser supporting Qwen4's `<think>...</think>` reasoning
/// blocks (including prompt-prefilled `<think>` when `start_in_thinking` is true) and XML tool calls.
pub fn parse_assistant_output_for_profile(
    profile: ModelProfile,
    raw: &str,
    tools: &[ToolDefinition],
    start_in_thinking: bool,
) -> ParsedAssistantOutput {
    let (reasoning_content, body) = match profile {
        ModelProfile::Qwen3Coder => (None, raw),
        ModelProfile::Qwen4 => split_qwen4_thinking(raw, start_in_thinking),
    };

    if tools.is_empty() {
        let content = if body.is_empty() && reasoning_content.is_some() {
            None
        } else {
            Some(body.to_string())
        };
        return ParsedAssistantOutput {
            content,
            reasoning_content,
            tool_calls: Vec::new(),
        };
    }

    let mut parsed = parse_xml_tool_calls(body, tools);
    parsed.reasoning_content = reasoning_content;
    if parsed.tool_calls.is_empty()
        && parsed.content.as_deref() == Some("")
        && parsed.reasoning_content.is_some()
    {
        parsed.content = None;
    }
    parsed
}

fn split_qwen4_thinking(raw: &str, start_in_thinking: bool) -> (Option<String>, &str) {
    if start_in_thinking {
        let stripped = raw.strip_prefix("<think>").unwrap_or(raw);
        if let Some(close_idx) = stripped.find("</think>") {
            let reasoning = stripped[..close_idx].trim();
            let rest = &stripped[close_idx + "</think>".len()..];
            let rc = if reasoning.is_empty() {
                None
            } else {
                Some(reasoning.to_string())
            };
            (rc, rest)
        } else {
            let reasoning = stripped.trim();
            let rc = if reasoning.is_empty() {
                None
            } else {
                Some(reasoning.to_string())
            };
            (rc, "")
        }
    } else {
        let trimmed_start = raw.trim_start();
        if let Some(after_open) = trimmed_start.strip_prefix("<think>") {
            if let Some(close_idx) = after_open.find("</think>") {
                let reasoning = after_open[..close_idx].trim();
                let rest = &after_open[close_idx + "</think>".len()..];
                let rc = if reasoning.is_empty() {
                    None
                } else {
                    Some(reasoning.to_string())
                };
                (rc, rest)
            } else {
                let reasoning = after_open.trim();
                let rc = if reasoning.is_empty() {
                    None
                } else {
                    Some(reasoning.to_string())
                };
                (rc, "")
            }
        } else {
            (None, raw)
        }
    }
}

fn parse_xml_tool_calls(raw: &str, tools: &[ToolDefinition]) -> ParsedAssistantOutput {
    if !raw.contains("<tool_call>") && !raw.contains("<function=") {
        return ParsedAssistantOutput {
            content: Some(raw.to_string()),
            reasoning_content: None,
            tool_calls: Vec::new(),
        };
    }

    let mut content_parts = String::new();
    let mut tool_calls = Vec::new();
    let mut rest = raw;

    while let Some((open_idx, is_bare_fn)) = find_next_tool_open(rest) {
        content_parts.push_str(&rest[..open_idx]);
        if !is_bare_fn {
            let after_open = &rest[open_idx + "<tool_call>".len()..];
            if let Some(close_idx) = after_open.find("</tool_call>") {
                let body = &after_open[..close_idx];
                if let Some(tc) = parse_single_tool_call_body(body, tools) {
                    tool_calls.push(tc);
                }
                rest = &after_open[close_idx + "</tool_call>".len()..];
            } else {
                if let Some(tc) = parse_single_tool_call_body(after_open, tools) {
                    tool_calls.push(tc);
                }
                rest = "";
                break;
            }
        } else {
            // Bare `<function=...>...</function>` optionally followed by `</tool_call>`
            let from_fn = &rest[open_idx..];
            if let Some(close_fn) = from_fn.find("</function>") {
                let body = &from_fn[..close_fn + "</function>".len()];
                if let Some(tc) = parse_single_tool_call_body(body, tools) {
                    tool_calls.push(tc);
                }
                let mut after = &from_fn[close_fn + "</function>".len()..];
                let trimmed_after = after.trim_start();
                if let Some(stripped) = trimmed_after.strip_prefix("</tool_call>") {
                    after = stripped;
                }
                rest = after;
            } else {
                if let Some(tc) = parse_single_tool_call_body(from_fn, tools) {
                    tool_calls.push(tc);
                }
                rest = "";
                break;
            }
        }
    }
    if !rest.is_empty() {
        let cleaned = rest.replace("</tool_call>", "");
        content_parts.push_str(&cleaned);
    }

    if tool_calls.is_empty() {
        return ParsedAssistantOutput {
            content: Some(raw.to_string()),
            reasoning_content: None,
            tool_calls: Vec::new(),
        };
    }

    let trimmed = content_parts.trim();
    ParsedAssistantOutput {
        content: if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        },
        reasoning_content: None,
        tool_calls,
    }
}

fn find_next_tool_open(s: &str) -> Option<(usize, bool)> {
    match (s.find("<tool_call>"), s.find("<function=")) {
        (Some(a), Some(b)) => {
            if a <= b {
                Some((a, false))
            } else {
                Some((b, true))
            }
        }
        (Some(a), None) => Some((a, false)),
        (None, Some(b)) => Some((b, true)),
        (None, None) => None,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum StreamParseEvent {
    ReasoningDelta(String),
    ContentDelta(String),
    ToolCall {
        index: usize,
        call: ParsedToolCall,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThinkState {
    Disabled,
    MaybeOpening,
    InThinking,
    Done,
}

/// Incremental streaming parser for OpenAI SSE responses supporting:
/// - Qwen4 `<think>...</think>` reasoning deltas (`ReasoningDelta`), and
/// - Qwen3-Coder / Qwen4 XML tool calls (`<tool_call><function=...>...</function></tool_call>`).
///
/// Emits `ReasoningDelta` / `ContentDelta` immediately while holding back partial tag prefixes
/// so raw `</think>`, `<tool_call>`, or `<function=` tags never leak into deltas.
pub struct StreamingToolCallParser {
    tools: Vec<ToolDefinition>,
    tools_enabled: bool,
    think_state: ThinkState,
    think_buf: String,
    buf: String,
    in_tool_call: bool,
    in_bare_fn: bool,
    tool_index: usize,
    emitted_any_tool_call: bool,
}

impl StreamingToolCallParser {
    /// Creates a Qwen3-Coder streaming tool-call parser (thinking disabled).
    pub fn new(tools: Vec<ToolDefinition>) -> Self {
        Self::for_profile(ModelProfile::Qwen3Coder, tools, false)
    }

    /// Creates a profile-aware streaming parser (with Qwen4 `<think>...</think>` handling).
    pub fn for_profile(
        profile: ModelProfile,
        tools: Vec<ToolDefinition>,
        start_in_thinking: bool,
    ) -> Self {
        let tools_enabled = !tools.is_empty();
        let think_state = match profile {
            ModelProfile::Qwen3Coder => ThinkState::Disabled,
            ModelProfile::Qwen4 => {
                if start_in_thinking {
                    ThinkState::InThinking
                } else {
                    ThinkState::MaybeOpening
                }
            }
        };
        Self {
            tools,
            tools_enabled,
            think_state,
            think_buf: String::new(),
            buf: String::new(),
            in_tool_call: false,
            in_bare_fn: false,
            tool_index: 0,
            emitted_any_tool_call: false,
        }
    }

    pub fn has_tool_calls(&self) -> bool {
        self.emitted_any_tool_call
    }

    pub fn push(&mut self, text: &str) -> Vec<StreamParseEvent> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut events = Vec::new();

        match self.think_state {
            ThinkState::Disabled | ThinkState::Done => {
                self.push_body(text, &mut events);
            }
            ThinkState::MaybeOpening => {
                self.think_buf.push_str(text);
                let trimmed = self.think_buf.trim_start();
                if trimmed.is_empty() {
                    return events;
                }
                if let Some(after_open) = trimmed.strip_prefix("<think>") {
                    let remainder = after_open.to_string();
                    self.think_buf.clear();
                    self.think_state = ThinkState::InThinking;
                    if !remainder.is_empty() {
                        self.push_thinking(&remainder, &mut events);
                    }
                } else if "<think>".starts_with(trimmed) {
                    // Wait for more bytes to see if `<think>` completes.
                } else {
                    let body = std::mem::take(&mut self.think_buf);
                    self.think_state = ThinkState::Done;
                    self.push_body(&body, &mut events);
                }
            }
            ThinkState::InThinking => {
                self.push_thinking(text, &mut events);
            }
        }

        events
    }

    fn push_thinking(&mut self, text: &str, events: &mut Vec<StreamParseEvent>) {
        self.think_buf.push_str(text);
        if let Some(close_idx) = self.think_buf.find("</think>") {
            let reasoning = self.think_buf[..close_idx].to_string();
            let rest = self.think_buf[close_idx + "</think>".len()..].to_string();
            self.think_buf.clear();
            self.think_state = ThinkState::Done;
            if !reasoning.is_empty() {
                events.push(StreamParseEvent::ReasoningDelta(reasoning));
            }
            if !rest.is_empty() {
                self.push_body(&rest, events);
            }
        } else {
            let hold = longest_tag_prefix_suffix(&self.think_buf, "</think>");
            let safe_len = self.think_buf.len() - hold;
            if safe_len > 0 {
                let emit = self.think_buf[..safe_len].to_string();
                self.think_buf.drain(..safe_len);
                events.push(StreamParseEvent::ReasoningDelta(emit));
            }
        }
    }

    fn push_body(&mut self, text: &str, events: &mut Vec<StreamParseEvent>) {
        if !self.tools_enabled {
            if !text.is_empty() {
                events.push(StreamParseEvent::ContentDelta(text.to_string()));
            }
            return;
        }

        self.buf.push_str(text);

        loop {
            if !self.in_tool_call {
                // Skip stray closing `</tool_call>` right after a bare `</function>`.
                if self.emitted_any_tool_call {
                    let trimmed = self.buf.trim_start();
                    if let Some(rest) = trimmed.strip_prefix("</tool_call>") {
                        self.buf = rest.to_string();
                        continue;
                    }
                    // If buf is only whitespace or prefix of `</tool_call>`, hold it.
                    if trimmed.is_empty() || "</tool_call>".starts_with(trimmed) {
                        break;
                    }
                }

                if let Some((idx, is_bare_fn)) = find_next_tool_open(&self.buf) {
                    let before = &self.buf[..idx];
                    if !before.is_empty() {
                        events.push(StreamParseEvent::ContentDelta(before.to_string()));
                    }
                    if is_bare_fn {
                        self.buf = self.buf[idx..].to_string();
                        self.in_tool_call = true;
                        self.in_bare_fn = true;
                    } else {
                        self.buf = self.buf[idx + "<tool_call>".len()..].to_string();
                        self.in_tool_call = true;
                        self.in_bare_fn = false;
                    }
                } else {
                    // Hold back any tail that could be a prefix of "<tool_call>" or "<function=".
                    let hold1 = longest_tag_prefix_suffix(&self.buf, "<tool_call>");
                    let hold2 = longest_tag_prefix_suffix(&self.buf, "<function=");
                    let hold = hold1.max(hold2);
                    let safe_len = self.buf.len() - hold;
                    if safe_len > 0 {
                        let emit = self.buf[..safe_len].to_string();
                        self.buf.drain(..safe_len);
                        events.push(StreamParseEvent::ContentDelta(emit));
                    }
                    break;
                }
            } else if !self.in_bare_fn {
                if let Some(close_idx) = self.buf.find("</tool_call>") {
                    let body = self.buf[..close_idx].to_string();
                    let rest = self.buf[close_idx + "</tool_call>".len()..].to_string();
                    self.buf = rest;
                    self.in_tool_call = false;
                    if let Some(call) = parse_single_tool_call_body(&body, &self.tools) {
                        let index = self.tool_index;
                        self.tool_index += 1;
                        self.emitted_any_tool_call = true;
                        events.push(StreamParseEvent::ToolCall { index, call });
                    }
                } else {
                    break;
                }
            } else if let Some(close_idx) = self.buf.find("</function>") {
                let end = close_idx + "</function>".len();
                let body = self.buf[..end].to_string();
                let rest = self.buf[end..].to_string();
                self.buf = rest;
                self.in_tool_call = false;
                self.in_bare_fn = false;
                if let Some(call) = parse_single_tool_call_body(&body, &self.tools) {
                    let index = self.tool_index;
                    self.tool_index += 1;
                    self.emitted_any_tool_call = true;
                    events.push(StreamParseEvent::ToolCall { index, call });
                }
            } else {
                break;
            }
        }
    }

    pub fn finish(&mut self) -> Vec<StreamParseEvent> {
        let mut events = Vec::new();
        if !self.think_buf.is_empty() {
            let rem = std::mem::take(&mut self.think_buf);
            match self.think_state {
                ThinkState::InThinking => {
                    events.push(StreamParseEvent::ReasoningDelta(rem));
                }
                ThinkState::MaybeOpening => {
                    self.think_state = ThinkState::Done;
                    self.push_body(&rem, &mut events);
                }
                ThinkState::Disabled | ThinkState::Done => {}
            }
        }
        if !self.buf.is_empty() {
            if self.in_tool_call {
                if let Some(call) = parse_single_tool_call_body(&self.buf, &self.tools) {
                    let index = self.tool_index;
                    self.tool_index += 1;
                    self.emitted_any_tool_call = true;
                    events.push(StreamParseEvent::ToolCall { index, call });
                }
            } else {
                let cleaned = self.buf.replace("</tool_call>", "");
                if !self.emitted_any_tool_call || !cleaned.trim().is_empty() {
                    events.push(StreamParseEvent::ContentDelta(cleaned));
                }
            }
            self.buf.clear();
        }
        events
    }
}

/// Returns the length of the longest suffix of `haystack` that is a proper prefix of `tag`.
fn longest_tag_prefix_suffix(haystack: &str, tag: &str) -> usize {
    let max_check = haystack.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_check).rev() {
        if haystack.is_char_boundary(haystack.len() - len)
            && haystack.ends_with(&tag[..len])
        {
            return len;
        }
    }
    0
}
