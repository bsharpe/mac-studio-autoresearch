pub mod chat_template;
pub mod hybrid_cache;
pub mod kv_cache;
pub mod profile;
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
                    StreamParseEvent::ReasoningDelta(_) => {
                        panic!("Qwen3 parser must never emit ReasoningDelta")
                    }
                    StreamParseEvent::ContentDelta(d) => streamed_content.push_str(&d),
                    StreamParseEvent::ToolCall { call, .. } => streamed_calls.push(call),
                }
            }
        }
        for ev in sp.finish() {
            match ev {
                StreamParseEvent::ReasoningDelta(_) => {
                    panic!("Qwen3 parser must never emit ReasoningDelta")
                }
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

    #[test]
    fn renders_qwen4_chat_template_with_effort_tools_reordering_and_thinking() {
        use super::profile::ModelProfile;

        let messages = vec![
            ChatMessage {
                role: "developer".into(),
                content: Some(MessageContent::Text("Be concise.".into())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(MessageContent::Text("Inspect files".into())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Some(MessageContent::Text("Checking both.".into())),
                tool_calls: Some(vec![
                    MessageToolCall {
                        id: Some("call_a".into()),
                        call_type: "function".into(),
                        function: ToolCallFunction {
                            name: "read_file".into(),
                            arguments: json!({"path": "a.rs", "limit": 10}),
                        },
                    },
                    MessageToolCall {
                        id: Some("call_b".into()),
                        call_type: "function".into(),
                        function: ToolCallFunction {
                            name: "read_file".into(),
                            arguments: json!({"path": "b.rs"}),
                        },
                    },
                ]),
                tool_call_id: None,
                name: None,
            },
            // Intentionally out of order vs assistant tool_calls [call_a, call_b]
            ChatMessage {
                role: "tool".into(),
                content: Some(MessageContent::Text("contents_b".into())),
                tool_calls: None,
                tool_call_id: Some("call_b".into()),
                name: Some("read_file".into()),
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(MessageContent::Text("contents_a".into())),
                tool_calls: None,
                tool_call_id: Some("call_a".into()),
                name: Some("read_file".into()),
            },
        ];
        let tools = vec![ToolDefinition {
            tool_type: "function".into(),
            function: FunctionDefinition {
                name: "read_file".into(),
                description: Some("Read a file.".into()),
                parameters: Some(json!({"type": "object", "properties": {"path": {"type": "string"}}})),
                return_schema: None,
            },
        }];
        let reasoning = vec![None, None, Some("Plan to read a.rs and b.rs.".into()), None, None];

        let rendered = render_qwen4_chat_template_with_options(
            &messages,
            &reasoning,
            &tools,
            true,
            Qwen4TemplateOptions {
                effort: Qwen4ReasoningEffort::High,
                preserve_thinking: true,
            },
        );

        assert!(rendered.starts_with(
            "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        ));
        assert!(rendered.contains("{\"type\":\"function\",\"function\":{\"name\":\"read_file\""));
        assert!(rendered.contains("<|im_start|>system\nBe concise.<|im_end|>\n"));
        assert!(rendered.contains(
            "<|im_start|>assistant\n<think>Plan to read a.rs and b.rs.</think>Checking both.<tool_call>\n<function=read_file>\n"
        ));
        // Tool responses sorted by assistant call_ids [call_a, call_b] and wrapped in `<|im_start|>tool`
        let pos_a = rendered.find("<|im_start|>tool\ncontents_a\n<|im_end|>\n").unwrap();
        let pos_b = rendered.find("<|im_start|>tool\ncontents_b\n<|im_end|>\n").unwrap();
        assert!(pos_a < pos_b, "tool responses should be ordered by tool_call_id");
        assert!(!rendered.contains("<tool_response>"));
        assert!(rendered.ends_with("<|im_start|>assistant\n<think>"));

        // effort=off closes <think></think> in generation prompt
        let off = render_qwen4_chat_template_with_options(
            &messages[..2],
            &[],
            &[],
            true,
            Qwen4TemplateOptions {
                effort: Qwen4ReasoningEffort::Off,
                preserve_thinking: true,
            },
        );
        assert!(off.starts_with("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"));
        assert!(off.ends_with("<|im_start|>assistant\n<think></think>"));

        // Profile dispatch matches Qwen4 default
        assert_eq!(
            render_chat_template(ModelProfile::Qwen4, &messages[..2], &[], true),
            render_qwen4_chat_template(&messages[..2], &[], true)
        );

        // Conflict checks
        assert_eq!(
            Qwen4ReasoningEffort::resolve(Some(false), None).unwrap(),
            Qwen4ReasoningEffort::Off
        );
        assert!(Qwen4ReasoningEffort::resolve(Some(true), Some("off")).is_err());
        assert!(Qwen4ReasoningEffort::resolve(Some(false), Some("high")).is_err());
        assert!(Qwen4ReasoningEffort::resolve(None, Some("turbo")).is_err());
    }

    #[test]
    fn parses_qwen4_thinking_and_xml_tool_calls_streaming_and_non_streaming() {
        use super::profile::ModelProfile;

        let tools = vec![ToolDefinition {
            tool_type: "function".into(),
            function: FunctionDefinition {
                name: "read_file".into(),
                description: Some("Read a file".into()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "limit": {"type": "integer"}
                    }
                })),
                return_schema: None,
            },
        }];

        // Prompt already opened `<think>`, so model starts inside reasoning and emits `</think>`
        let raw = "Step 1: check Cargo.toml.\nStep 2: call read_file.</think>Reading now.<tool_call>\n<function=read_file>\n<parameter=path>\nCargo.toml\n</parameter>\n<parameter=limit>\n25\n</parameter>\n</function>\n</tool_call>";
        let parsed = parse_assistant_output_for_profile(ModelProfile::Qwen4, raw, &tools, true);
        assert_eq!(
            parsed.reasoning_content.as_deref(),
            Some("Step 1: check Cargo.toml.\nStep 2: call read_file.")
        );
        assert_eq!(parsed.content.as_deref(), Some("Reading now."));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].function.name, "read_file");
        let args: serde_json::Value =
            serde_json::from_str(&parsed.tool_calls[0].function.arguments).unwrap();
        assert_eq!(args["path"], "Cargo.toml");
        assert_eq!(args["limit"], 25);

        // Character-by-character streaming must never leak `</think>` or `<tool_call>`
        let mut sp = StreamingToolCallParser::for_profile(ModelProfile::Qwen4, tools, true);
        let mut streamed_reasoning = String::new();
        let mut streamed_content = String::new();
        let mut streamed_calls = Vec::new();
        for ch in raw.chars() {
            let mut s = String::new();
            s.push(ch);
            for ev in sp.push(&s) {
                match ev {
                    StreamParseEvent::ReasoningDelta(r) => streamed_reasoning.push_str(&r),
                    StreamParseEvent::ContentDelta(c) => streamed_content.push_str(&c),
                    StreamParseEvent::ToolCall { call, .. } => streamed_calls.push(call),
                }
            }
        }
        for ev in sp.finish() {
            match ev {
                StreamParseEvent::ReasoningDelta(r) => streamed_reasoning.push_str(&r),
                StreamParseEvent::ContentDelta(c) => streamed_content.push_str(&c),
                StreamParseEvent::ToolCall { call, .. } => streamed_calls.push(call),
            }
        }
        assert_eq!(
            streamed_reasoning,
            "Step 1: check Cargo.toml.\nStep 2: call read_file."
        );
        assert!(!streamed_reasoning.contains("</think"));
        assert_eq!(streamed_content, "Reading now.");
        assert!(!streamed_content.contains("<tool_call"));
        assert_eq!(streamed_calls.len(), 1);
        assert_eq!(
            streamed_calls[0].function.arguments,
            parsed.tool_calls[0].function.arguments
        );

        // Also test Qwen4 with NO tools and thinking enabled (reasoning still splits cleanly!)
        let raw_no_tools = "Let me think carefully.</think>The answer is 42.";
        let parsed_nt =
            parse_assistant_output_for_profile(ModelProfile::Qwen4, raw_no_tools, &[], true);
        assert_eq!(
            parsed_nt.reasoning_content.as_deref(),
            Some("Let me think carefully.")
        );
        assert_eq!(parsed_nt.content.as_deref(), Some("The answer is 42."));
        assert!(parsed_nt.tool_calls.is_empty());

        let mut sp_nt = StreamingToolCallParser::for_profile(ModelProfile::Qwen4, vec![], true);
        let mut r_nt = String::new();
        let mut c_nt = String::new();
        for ch in raw_no_tools.chars() {
            let mut s = String::new();
            s.push(ch);
            for ev in sp_nt.push(&s) {
                match ev {
                    StreamParseEvent::ReasoningDelta(r) => r_nt.push_str(&r),
                    StreamParseEvent::ContentDelta(c) => c_nt.push_str(&c),
                    StreamParseEvent::ToolCall { .. } => panic!("unexpected tool call"),
                }
            }
        }
        for ev in sp_nt.finish() {
            match ev {
                StreamParseEvent::ReasoningDelta(r) => r_nt.push_str(&r),
                StreamParseEvent::ContentDelta(c) => c_nt.push_str(&c),
                StreamParseEvent::ToolCall { .. } => panic!("unexpected tool call"),
            }
        }
        assert_eq!(r_nt, "Let me think carefully.");
        assert_eq!(c_nt, "The answer is 42.");
    }
}
