use anyhow::{Context, Result, anyhow};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;
use studio_metal::qwen3::{
    Q3_NUM_LAYERS, Q3LayerAddrs, Q3ModelAddrs, Q3QuantTensorAddrs, Qwen3Metal4Engine, WeightArena,
};
use studio_model::Qwen3MappedCheckpoint;

const TENSOR_ALIGN: usize = 256;

struct CopyJob {
    shard_idx: usize,
    src_start: usize,
    len: usize,
    dst_offset: usize,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct LoadTimings {
    pub mmap_ms: f64,
    pub arena_alloc_ms: f64,
    pub parallel_pack_ms: f64,
    pub engine_init_ms: f64,
    pub total_cold_load_ms: f64,
    pub arena_bytes: usize,
}

pub fn load_qwen3_engine(
    repo_root: &Path,
    max_seq_len: u32,
) -> Result<(Qwen3Metal4Engine, LoadTimings)> {
    let t_total = Instant::now();
    let ckpt = Qwen3MappedCheckpoint::open_from_repo_root(repo_root)
        .context("failed to open Qwen3 checkpoint")?;
    let mmap_ms = ckpt.mmap_load_ms;

    // 1. Plan 256-byte-aligned offsets for all 1,351 tensors across the 4 mmap'd shards.
    let mut jobs: Vec<CopyJob> = Vec::with_capacity(1400);
    let mut offsets: HashMap<String, usize> = HashMap::with_capacity(1400);
    let mut cursor: usize = 0;

    for (shard_idx, shard) in ckpt.shards.iter().enumerate() {
        for (name, meta) in &shard.tensors {
            let len = meta.data_offsets[1] - meta.data_offsets[0];
            let aligned = (cursor + (TENSOR_ALIGN - 1)) & !(TENSOR_ALIGN - 1);
            jobs.push(CopyJob {
                shard_idx,
                src_start: shard.data_start + meta.data_offsets[0],
                len,
                dst_offset: aligned,
            });
            offsets.insert(name.clone(), aligned);
            cursor = aligned + len;
        }
    }
    let total_bytes = (cursor + (TENSOR_ALIGN - 1)) & !(TENSOR_ALIGN - 1);

    // 2. Allocate ONE single unified Metal 4 weight buffer (~16.00 GiB).
    let t_alloc = Instant::now();
    let arena = WeightArena::alloc(total_bytes).context("failed to allocate Metal weight arena")?;
    let arena_alloc_ms = t_alloc.elapsed().as_secs_f64() * 1000.0;

    // 3. Parallel copy from mmap'd shards into 256-byte-aligned unified memory across 12 P-cores.
    //    Non-overlapping destinations guarantee zero data races.
    let t_pack = Instant::now();
    let dst_base = arena.host_ptr() as usize;
    let num_threads = 12usize.min(jobs.len().max(1));
    let chunk_size = jobs.len().div_ceil(num_threads);

    std::thread::scope(|s| {
        for chunk in jobs.chunks(chunk_size) {
            let shards = &ckpt.shards;
            s.spawn(move || {
                for job in chunk {
                    let src_slice =
                        &shards[job.shard_idx].mmap[job.src_start..job.src_start + job.len];
                    let dst_ptr = (dst_base + job.dst_offset) as *mut u8;
                    unsafe {
                        std::ptr::copy_nonoverlapping(src_slice.as_ptr(), dst_ptr, job.len);
                    }
                }
            });
        }
    });
    let parallel_pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;

    // 4. Resolve GPU addresses for every tensor in Q3ModelAddrs.
    let gpu_base = arena.gpu_addr();
    let addr_of = |name: &str| -> Result<u64> {
        let off = offsets
            .get(name)
            .ok_or_else(|| anyhow!("missing required tensor '{name}' in checkpoint"))?;
        Ok(gpu_base + (*off as u64))
    };
    let quant_of = |prefix: &str| -> Result<Q3QuantTensorAddrs> {
        Ok(Q3QuantTensorAddrs {
            weight: addr_of(&format!("{prefix}.weight"))?,
            scales: addr_of(&format!("{prefix}.scales"))?,
            biases: addr_of(&format!("{prefix}.biases"))?,
        })
    };

    let mut addrs = Q3ModelAddrs {
        embed_tokens: quant_of("model.embed_tokens")?,
        final_norm: addr_of("model.norm.weight")?,
        lm_head: quant_of("lm_head")?,
        layers: [Q3LayerAddrs::default(); Q3_NUM_LAYERS],
    };

    for l in 0..Q3_NUM_LAYERS {
        let p = format!("model.layers.{l}");
        addrs.layers[l] = Q3LayerAddrs {
            input_layernorm: addr_of(&format!("{p}.input_layernorm.weight"))?,
            q_proj: quant_of(&format!("{p}.self_attn.q_proj"))?,
            k_proj: quant_of(&format!("{p}.self_attn.k_proj"))?,
            v_proj: quant_of(&format!("{p}.self_attn.v_proj"))?,
            o_proj: quant_of(&format!("{p}.self_attn.o_proj"))?,
            q_norm: addr_of(&format!("{p}.self_attn.q_norm.weight"))?,
            k_norm: addr_of(&format!("{p}.self_attn.k_norm.weight"))?,
            post_attention_layernorm: addr_of(&format!("{p}.post_attention_layernorm.weight"))?,
            router_gate: quant_of(&format!("{p}.mlp.gate"))?,
            moe_gate_proj: quant_of(&format!("{p}.mlp.switch_mlp.gate_proj"))?,
            moe_up_proj: quant_of(&format!("{p}.mlp.switch_mlp.up_proj"))?,
            moe_down_proj: quant_of(&format!("{p}.mlp.switch_mlp.down_proj"))?,
        };
    }

    // 5. Initialize Metal 4 engine (KV cache, residency set, precompiled PSOs).
    let t_init = Instant::now();
    let engine = Qwen3Metal4Engine::new(
        arena,
        &addrs,
        max_seq_len,
        ckpt.config.rms_norm_eps as f32,
        ckpt.config.rope_theta as f32,
    )
    .context("failed to initialize Qwen3Metal4Engine")?;
    let engine_init_ms = t_init.elapsed().as_secs_f64() * 1000.0;

    let timings = LoadTimings {
        mmap_ms,
        arena_alloc_ms,
        parallel_pack_ms,
        engine_init_ms,
        total_cold_load_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        arena_bytes: total_bytes,
    };

    Ok((engine, timings))
}
