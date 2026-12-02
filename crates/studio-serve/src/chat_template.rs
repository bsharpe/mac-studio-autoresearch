use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl MessageContent {
    pub fn as_text(&self) -> String {
        match self {
            MessageContent::Text(s) => s.clone(),
            MessageContent::Parts(parts) => {
                let mut out = String::new();
                for p in parts {
                    if let Some(ref t) = p.text {
                        out.push_str(t);
                    }
                }
                out
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ContentPart {
    #[serde(rename = "type")]
    pub part_type: String,
    #[serde(default)]
    pub text: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolCallFunction {
    pub name: String,
    /// OpenAI sends `arguments` as a JSON string, while some clients pass a JSON object.
    #[serde(default)]
    pub arguments: Value,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MessageToolCall {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(rename = "type", default = "default_function_type")]
    pub call_type: String,
    pub function: ToolCallFunction,
}

fn default_function_type() -> String {
    "function".to_string()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<MessageContent>,
    #[serde(default)]
    pub tool_calls: Option<Vec<MessageToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn text_content(&self) -> String {
        self.content
            .as_ref()
            .map(MessageContent::as_text)
            .unwrap_or_default()
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolDefinition {
    #[serde(rename = "type", default = "default_function_type")]
    pub tool_type: String,
    pub function: FunctionDefinition,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FunctionDefinition {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<Value>,
    #[serde(rename = "return", default)]
    pub return_schema: Option<Value>,
}

const DEFAULT_TOOL_SYSTEM_PROMPT: &str =
    "You are Qwen, a helpful AI assistant that can interact with a computer to solve tasks.";

const TOOL_FORMAT_INSTRUCTIONS: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

fn jinja_str(val: &Value) -> String {
    match val {
        Value::Null => "None".to_string(),
        Value::Bool(b) => {
            if *b {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        Value::Array(_) | Value::Object(_) => serde_json::to_string(val).unwrap_or_default(),
    }
}

fn render_item_list(out: &mut String, item_list: Option<&Value>, tag_name: &str) {
    let Some(Value::Array(items)) = item_list else {
        return;
    };
    if items.is_empty() {
        return;
    }
    if !tag_name.is_empty() {
        out.push('\n');
        out.push('<');
        out.push_str(tag_name);
        out.push('>');
    }
    out.push('[');
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        if let Value::String(s) = item {
            out.push('`');
            out.push_str(s);
            out.push('`');
        } else {
            out.push_str(&jinja_str(item));
        }
    }
    out.push(']');
    if !tag_name.is_empty() {
        out.push_str("</");
        out.push_str(tag_name);
        out.push('>');
    }
}

fn parse_tool_arguments(val: &Value) -> Map<String, Value> {
    match val {
        Value::Object(m) => m.clone(),
        Value::String(s) => {
            if let Ok(Value::Object(m)) = serde_json::from_str::<Value>(s) {
                m
            } else {
                Map::new()
            }
        }
        _ => Map::new(),
    }
}

/// Renders messages and optional OpenAI tool definitions using the exact Qwen3-Coder
/// `chat_template.jinja` shipped in `./models/qwen3-coder-30b-a3b-4bit/chat_template.jinja`.
pub fn render_qwen3_chat_template(
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    add_generation_prompt: bool,
) -> String {
    let mut out = String::with_capacity(1024);

    let (system_message, loop_messages): (Option<String>, &[ChatMessage]) =
        if let Some(first) = messages.first() {
            if first.role == "system" {
                (Some(first.text_content()), &messages[1..])
            } else {
                (None, messages)
            }
        } else {
            (None, messages)
        };

    let has_tools = !tools.is_empty();

    if let Some(ref sys) = system_message {
        out.push_str("<|im_start|>system\n");
        out.push_str(sys);
    } else if has_tools {
        out.push_str("<|im_start|>system\n");
        out.push_str(DEFAULT_TOOL_SYSTEM_PROMPT);
    }

    if has_tools {
        out.push_str("\n\nYou have access to the following functions:\n\n<tools>");
        for tool in tools {
            let f = &tool.function;
            out.push_str("\n<function>\n<name>");
            out.push_str(&f.name);
            out.push_str("</name>");
            out.push_str("\n<description>");
            if let Some(ref desc) = f.description {
                out.push_str(desc.trim());
            }
            out.push_str("</description>");
            out.push_str("\n<parameters>");
            if let Some(Value::Object(params_obj)) = &f.parameters {
                if let Some(Value::Object(props)) = params_obj.get("properties") {
                    for (param_name, param_fields) in props {
                        out.push_str("\n<parameter>");
                        out.push_str("\n<name>");
                        out.push_str(param_name);
                        out.push_str("</name>");
                        if let Value::Object(pf) = param_fields {
                            if let Some(t) = pf.get("type") {
                                out.push_str("\n<type>");
                                out.push_str(&jinja_str(t));
                                out.push_str("</type>");
                            }
                            if let Some(Value::String(d)) = pf.get("description") {
                                out.push_str("\n<description>");
                                out.push_str(d.trim());
                                out.push_str("</description>");
                            }
                            render_item_list(&mut out, pf.get("enum"), "enum");
                            for (json_key, json_val) in pf {
                                if matches!(
                                    json_key.as_str(),
                                    "type" | "description" | "enum" | "required"
                                ) {
                                    continue;
                                }
                                let normed = json_key
                                    .replace('-', "_")
                                    .replace(' ', "_")
                                    .replace('$', "");
                                out.push('\n');
                                out.push('<');
                                out.push_str(&normed);
                                out.push('>');
                                if json_val.is_object() {
                                    out.push_str(
                                        &serde_json::to_string(json_val).unwrap_or_default(),
                                    );
                                } else {
                                    out.push_str(&jinja_str(json_val));
                                }
                                out.push_str("</");
                                out.push_str(&normed);
                                out.push('>');
                            }
                            render_item_list(&mut out, pf.get("required"), "required");
                        }
                        out.push_str("\n</parameter>");
                    }
                }
                render_item_list(&mut out, params_obj.get("required"), "required");
            }
            out.push_str("\n</parameters>");
            if let Some(ref ret) = f.return_schema {
                out.push_str("\n<return>");
                if ret.is_object() {
                    out.push_str(&serde_json::to_string(ret).unwrap_or_default());
                } else {
                    out.push_str(&jinja_str(ret));
                }
                out.push_str("</return>");
            }
            out.push_str("\n</function>");
        }
        out.push_str("\n</tools>");
        out.push_str(TOOL_FORMAT_INSTRUCTIONS);
    }

    if system_message.is_some() || has_tools {
        out.push_str("<|im_end|>\n");
    }

    for (idx, msg) in loop_messages.iter().enumerate() {
        let prev_role = if idx > 0 {
            Some(loop_messages[idx - 1].role.as_str())
        } else {
            None
        };
        let next_role = loop_messages.get(idx + 1).map(|m| m.role.as_str());
        let is_last = idx + 1 == loop_messages.len();

        let has_msg_tools = msg
            .tool_calls
            .as_ref()
            .map(|tc| !tc.is_empty())
            .unwrap_or(false);

        if msg.role == "assistant" && has_msg_tools {
            out.push_str("<|im_start|>");
            out.push_str(&msg.role);
            let content = msg.text_content();
            let trimmed = content.trim();
            if !trimmed.is_empty() {
                out.push('\n');
                out.push_str(trimmed);
                out.push('\n');
            }
            if let Some(ref tcs) = msg.tool_calls {
                for tc in tcs {
                    out.push_str("\n<tool_call>\n<function=");
                    out.push_str(&tc.function.name);
                    out.push_str(">\n");
                    let args_map = parse_tool_arguments(&tc.function.arguments);
                    for (arg_name, arg_val) in &args_map {
                        out.push_str("<parameter=");
                        out.push_str(arg_name);
                        out.push_str(">\n");
                        out.push_str(&jinja_str(arg_val));
                        out.push_str("\n</parameter>\n");
                    }
                    out.push_str("</function>\n</tool_call>");
                }
            }
            out.push_str("<|im_end|>\n");
        } else if msg.role == "tool" {
            // Note: matches chat_template.jinja lines 114-124; if idx == 0 or prev != "tool", open user turn.
            if prev_role.is_none_or(|r| r != "tool") {
                out.push_str("<|im_start|>user\n");
            }
            out.push_str("<tool_response>\n");
            out.push_str(&msg.text_content());
            out.push_str("\n</tool_response>\n");
            if is_last || next_role.is_some_and(|r| r != "tool") {
                out.push_str("<|im_end|>\n");
            }
        } else {
            out.push_str("<|im_start|>");
            out.push_str(&msg.role);
            out.push('\n');
            out.push_str(&msg.text_content());
            out.push_str("<|im_end|>\n");
        }
    }

    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
    }

    out
}
