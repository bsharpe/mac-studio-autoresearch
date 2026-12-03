pub mod chat_template;
pub mod kv_cache;
pub mod sampler;
pub mod scheduler;
pub mod server;
pub mod speculate;
pub mod tokenizer;
pub mod tool_parser;

#[cfg(test)]
mod tests {
    use super::chat_template::*;
    use super::sampler::*;
    use super::tokenizer::*;
    use super::tool_parser::*;
    use serde_json::json;
    use std::path::Path;

    fn repo_root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
    }

    #[test]
    fn loads_qwen3_tokenizer_and_roundtrips_code_and_unicode() {
        let tok = Qwen3Tokenizer::from_repo_root(repo_root()).expect("load tokenizer");
        assert!(tok.is_eos(TOKEN_IM_END));
        assert!(tok.is_eos(TOKEN_ENDOFTEXT));
        assert!(!tok.is_eos(42));

        let sample = "<|im_start|>system\nYou are Qwen3-Coder 🦀.<|im_end|>\n<|im_start|>user\nfn main() { println!(\"hello\"); }\n<|im_end|>\n<|im_start|>assistant\n";
        let ids = tok.encode(sample).expect("encode");
        assert_eq!(ids[0], TOKEN_IM_START);
        assert!(ids.contains(&TOKEN_IM_END));
        let decoded_with_special = tok.decode(&ids, false).expect("decode");
        assert_eq!(decoded_with_special, sample);

        // Verify incremental UTF-8 streaming decoder handles multi-byte emoji cleanly!
        let emoji_ids = tok.encode("Rust 🦀 + Metal 4 🚀 = fast!").unwrap();
        let mut sd = tok.stream_decoder();
        let mut streamed = String::new();
        for &id in &emoji_ids {
            streamed.push_str(&sd.push(id).unwrap());
        }
        streamed.push_str(&sd.flush().unwrap());
        assert_eq!(streamed, "Rust 🦀 + Metal 4 🚀 = fast!");
    }

    #[test]
    fn renders_chat_template_with_tools_and_tool_responses() {
        let messages = vec![
            ChatMessage {
                role: "system".into(),
                content: Some(MessageContent::Text("You are a coding agent.".into())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(MessageContent::Text("Read Cargo.toml".into())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Some(MessageContent::Text("Let me read that.".into())),
                tool_calls: Some(vec![MessageToolCall {
                    id: Some("call_1".into()),
                    call_type: "function".into(),
                    function: ToolCallFunction {
                        name: "read_file".into(),
                        arguments: json!({"path": "Cargo.toml", "max_lines": 50}),
                    },
                }]),
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(MessageContent::Text("[workspace]\nmembers = []".into())),
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
                name: Some("read_file".into()),
            },
        ];
        let tools = vec![ToolDefinition {
            tool_type: "function".into(),
            function: FunctionDefinition {
                name: "read_file".into(),
                description: Some("Read a file from disk.".into()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path"},
                        "max_lines": {"type": "integer", "description": "Max lines to read"}
                    },
                    "required": ["path"]
                })),
                return_schema: None,
            },
        }];

        let rendered = render_qwen3_chat_template(&messages, &tools, true);
        assert!(rendered.starts_with("<|im_start|>system\nYou are a coding agent.\n\nYou have access to the following functions:\n\n<tools>"));
        assert!(rendered.contains("<function>\n<name>read_file</name>"));
        assert!(rendered.contains("<required>[`path`]</required>"));
        assert!(rendered.contains("<tool_call>\n<function=read_file>\n"));
        assert!(rendered.contains("<|im_start|>user\n<tool_response>\n[workspace]\nmembers = []\n</tool_response>\n<|im_end|>\n"));
        assert!(rendered.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn parses_xml_and_streaming_tool_calls_with_schema_coercion() {
        let tools = vec![ToolDefinition {
            tool_type: "function".into(),
            function: FunctionDefinition {
                name: "read_file".into(),
                description: Some("Read a file".into()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "limit": {"type": "integer"},
                        "include_hidden": {"type": "boolean"}
                    },
                    "required": ["path"]
                })),
                return_schema: None,
            },
        }];

        let raw = "I will inspect the file.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=limit>\n42\n</parameter>\n<parameter=include_hidden>\ntrue\n</parameter>\n</function>\n</tool_call>";
        let parsed = parse_assistant_output(raw, &tools);
        assert_eq!(parsed.content.as_deref(), Some("I will inspect the file."));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].function.name, "read_file");
        let args: serde_json::Value =
            serde_json::from_str(&parsed.tool_calls[0].function.arguments).unwrap();
        assert_eq!(args["path"], "src/main.rs");
        assert_eq!(args["limit"], 42);
        assert_eq!(args["include_hidden"], true);

        // Now verify character-by-character streaming never leaks "<tool_call>" into ContentDelta!
        let mut sp = StreamingToolCallParser::new(tools);
        let mut streamed_content = String::new();
        let mut streamed_calls = Vec::new();
        for ch in raw.chars() {
            let mut s = String::new();
            s.push(ch);
            for ev in sp.push(&s) {
                match ev {
                    StreamParseEvent::ContentDelta(d) => streamed_content.push_str(&d),
                    StreamParseEvent::ToolCall { call, .. } => streamed_calls.push(call),
                }
            }
        }
        for ev in sp.finish() {
            match ev {
                StreamParseEvent::ContentDelta(d) => streamed_content.push_str(&d),
                StreamParseEvent::ToolCall { call, .. } => streamed_calls.push(call),
            }
        }
        assert_eq!(streamed_content.trim(), "I will inspect the file.");
        assert!(!streamed_content.contains("<tool_call"));
        assert_eq!(streamed_calls.len(), 1);
        assert_eq!(streamed_calls[0].function.name, "read_file");
        assert_eq!(streamed_calls[0].function.arguments, parsed.tool_calls[0].function.arguments);
    }

    #[test]
    fn stop_sequence_filter_strips_stop_cleanly() {
        let mut f = StopSequenceFilter::new(vec!["```".into(), "\nUser:".into()]);
        let mut out = String::new();
        let chunks = ["def ", "foo():\n", "  return 1\n", "`", "`", "`extra"];
        for c in chunks {
            let (emit, stopped) = f.push(c);
            out.push_str(&emit);
            if stopped {
                break;
            }
        }
        assert!(f.is_stopped());
        assert_eq!(out, "def foo():\n  return 1\n");
    }

    #[test]
    fn sampler_greedy_and_seeded_top_k_work() {
        let logits = vec![-1.0f32, 0.5, 4.2, 4.1, -2.0];
        let mut greedy = TokenSampler::new(SamplingParams::default());
        assert!(greedy.is_greedy());
        assert_eq!(greedy.sample(&logits, &[]), 2);

        let mut seeded = TokenSampler::new(SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 2,
            repetition_penalty: 1.0,
            seed: Some(12345),
        });
        let tok = seeded.sample(&logits, &[]);
        assert!(tok == 2 || tok == 3);
    }
}
