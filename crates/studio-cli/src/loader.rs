use anyhow::{Context, Result, anyhow};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;
use studio_metal::draft::{
    QD_NUM_LAYERS, QD_SCRATCH_OVERHEAD_BYTES, QdLayerAddrs, QdModelAddrs, Qwen3DraftEngine,
    qd_kv_bytes_for_seq_len,
};
use studio_metal::qwen3::{
    Q3_NUM_LAYERS, Q3_PACK_COPY, Q3_PACK_INTERLEAVE_ROWS, Q3_PACK_INTERLEAVE_ROWS_SB2,
    Q3_PACK_INTERLEAVE_SB2, Q3_SCRATCH_OVERHEAD_BYTES, Q3LayerAddrs, Q3ModelAddrs, Q3PackOp,
    Q3QuantTensorAddrs, Q3ShardSlice, Qwen3Metal4Engine, WeightArena, q3_kv_bytes_for_seq_len,
};
use studio_metal::qwen4::{
    Q4_HIDDEN_DIM, Q4_MAX_BATCH_SEQS, Q4_NUM_LAYERS, Q4HyperConnAddrs, Q4LayerAddrs, Q4ModelAddrs,
    Q4PleAddrs, Qwen4Metal4Engine, q4_total_runtime_bytes,
};
use studio_metal::{Metal4Error, require_working_set_fit};
use studio_model::{
    DEFAULT_MODEL_NAME, QWEN4_MOE_INTERMEDIATE_SIZE, QWEN4_NUM_EXPERTS, QWEN4_NUM_LAYERS,
    QWEN4_SHARED_EXPERT_INTERMEDIATE_SIZE, Qwen3DenseMappedCheckpoint, Qwen3MappedCheckpoint,
    Qwen4LayerType, Qwen4MappedCheckpoint, Qwen4MoeConfig, Qwen4PleTokenHistory,
    is_qwen4_active_gpu_tensor,
};

const TENSOR_ALIGN: usize = 256;

#[derive(Clone, Copy)]
struct TensorSliceLoc {
    shard_idx: usize,
    src_start: usize,
    len: usize,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct LoadTimings {
    pub mmap_ms: f64,
    pub arena_alloc_ms: f64,
    pub parallel_pack_ms: f64,
    pub engine_init_ms: f64,
    pub total_cold_load_ms: f64,
    pub arena_bytes: usize,
    pub resolved_snapshot: String,
}

pub fn load_qwen3_engine(
    repo_root: &Path,
    max_seq_len: u32,
) -> Result<(Qwen3Metal4Engine, LoadTimings)> {
    load_qwen3_engine_for_model(repo_root, DEFAULT_MODEL_NAME, max_seq_len)
}

pub fn load_qwen3_engine_for_model(
    repo_root: &Path,
    model_name: &str,
    max_seq_len: u32,
) -> Result<(Qwen3Metal4Engine, LoadTimings)> {
    let t_total = Instant::now();
    let ckpt = Qwen3MappedCheckpoint::open_model_from_repo_root(repo_root, model_name)
        .with_context(|| format!("failed to open Qwen3 checkpoint './models/{model_name}'"))?;
    let resolved_snapshot = ckpt.inspection().resolved_snapshot;
    let mmap_ms = ckpt.mmap_load_ms;

    // 1. Index all 1,351 tensor locations across the 4 mmap'd shards.
    let mut locs: HashMap<String, TensorSliceLoc> = HashMap::with_capacity(1400);
    for (shard_idx, shard) in ckpt.shards.iter().enumerate() {
        for (name, meta) in &shard.tensors {
            let len = meta.data_offsets[1] - meta.data_offsets[0];
            locs.insert(
                name.clone(),
                TensorSliceLoc {
                    shard_idx,
                    src_start: shard.data_start + meta.data_offsets[0],
                    len,
                },
            );
        }
    }
    let loc_of = |name: &str| -> Result<TensorSliceLoc> {
        locs.get(name)
            .copied()
            .ok_or_else(|| anyhow!("missing required tensor '{name}' in checkpoint"))
    };

    // 2. Plan 256-byte-aligned unified WeightArena + GPU pack descriptors:
    //    - Contiguous QKV ([5120, 256] u32 + [5120, 32] bfloat2 sb2)
    //    - Interleaved MoE Gate+Up ([128*768, 2, 256] u32 + [128*768, 2, 32] bfloat2 sb2)
    //    Zero extra bytes vs raw checkpoint!
    let mut ops: Vec<Q3PackOp> = Vec::with_capacity(900);
    let mut offsets: HashMap<String, usize> = HashMap::with_capacity(1400);
    let mut consumed: HashSet<String> = HashSet::with_capacity(700);
    let mut cursor: usize = 0;

    let mut alloc_slot = |len: usize| -> usize {
        let aligned = (cursor + (TENSOR_ALIGN - 1)) & !(TENSOR_ALIGN - 1);
        cursor = aligned + len;
        aligned
    };

    let push_copy = |ops: &mut Vec<Q3PackOp>, src: TensorSliceLoc, dst_off: usize| {
        ops.push(Q3PackOp {
            kind: Q3_PACK_COPY,
            shard0: src.shard_idx as u32,
            src_off0: src.src_start as u64,
            dst_off: dst_off as u64,
            len_or_count: src.len as u64,
            ..Default::default()
        });
    };
    let push_sb2 = |ops: &mut Vec<Q3PackOp>,
                    s: TensorSliceLoc,
                    b: TensorSliceLoc,
                    dst_off: usize| {
        ops.push(Q3PackOp {
            kind: Q3_PACK_INTERLEAVE_SB2,
            shard0: s.shard_idx as u32,
            shard1: b.shard_idx as u32,
            src_off0: s.src_start as u64,
            src_off1: b.src_start as u64,
            dst_off: dst_off as u64,
            len_or_count: (s.len / 2) as u64,
            ..Default::default()
        });
    };

    for l in 0..Q3_NUM_LAYERS {
        let p = format!("model.layers.{l}");

        // 2a. Contiguous Q+K+V weights & interleaved bfloat2 (scale, bias)
        let qw = format!("{p}.self_attn.q_proj.weight");
        let kw = format!("{p}.self_attn.k_proj.weight");
        let vw = format!("{p}.self_attn.v_proj.weight");
        let qs = format!("{p}.self_attn.q_proj.scales");
        let qb = format!("{p}.self_attn.q_proj.biases");
        let ks = format!("{p}.self_attn.k_proj.scales");
        let kb = format!("{p}.self_attn.k_proj.biases");
        let vs = format!("{p}.self_attn.v_proj.scales");
        let vb = format!("{p}.self_attn.v_proj.biases");

        let (l_qw, l_kw, l_vw) = (loc_of(&qw)?, loc_of(&kw)?, loc_of(&vw)?);
        let (l_qs, l_qb) = (loc_of(&qs)?, loc_of(&qb)?);
        let (l_ks, l_kb) = (loc_of(&ks)?, loc_of(&kb)?);
        let (l_vs, l_vb) = (loc_of(&vs)?, loc_of(&vb)?);

        let qkv_w_off = alloc_slot(l_qw.len + l_kw.len + l_vw.len);
        push_copy(&mut ops, l_qw, qkv_w_off);
        push_copy(&mut ops, l_kw, qkv_w_off + l_qw.len);
        push_copy(&mut ops, l_vw, qkv_w_off + l_qw.len + l_kw.len);
        offsets.insert(format!("{p}.self_attn.qkv_packed.weight"), qkv_w_off);

        let qkv_sb2_len = l_qs.len + l_qb.len + l_ks.len + l_kb.len + l_vs.len + l_vb.len;
        let qkv_sb2_off = alloc_slot(qkv_sb2_len);
        push_sb2(&mut ops, l_qs, l_qb, qkv_sb2_off);
        push_sb2(&mut ops, l_ks, l_kb, qkv_sb2_off + l_qs.len + l_qb.len);
        push_sb2(
            &mut ops,
            l_vs,
            l_vb,
            qkv_sb2_off + l_qs.len + l_qb.len + l_ks.len + l_kb.len,
        );
        offsets.insert(format!("{p}.self_attn.qkv_packed.sb2"), qkv_sb2_off);

        for name in [qw, kw, vw, qs, qb, ks, kb, vs, vb] {
            consumed.insert(name);
        }

        // 2b. Interleaved MoE Gate+Up weights & bfloat2 (scale, bias)
        let gw = format!("{p}.mlp.switch_mlp.gate_proj.weight");
        let uw = format!("{p}.mlp.switch_mlp.up_proj.weight");
        let gs = format!("{p}.mlp.switch_mlp.gate_proj.scales");
        let gb = format!("{p}.mlp.switch_mlp.gate_proj.biases");
        let us = format!("{p}.mlp.switch_mlp.up_proj.scales");
        let ub = format!("{p}.mlp.switch_mlp.up_proj.biases");

        let (l_gw, l_uw) = (loc_of(&gw)?, loc_of(&uw)?);
        let (l_gs, l_gb) = (loc_of(&gs)?, loc_of(&gb)?);
        let (l_us, l_ub) = (loc_of(&us)?, loc_of(&ub)?);

        let total_rows = 128usize * 768usize;
        let w_row_bytes = 256usize * 4usize; // 1024 bytes per row
        assert_eq!(l_gw.len, total_rows * w_row_bytes);
        assert_eq!(l_uw.len, total_rows * w_row_bytes);

        let gu_w_off = alloc_slot(l_gw.len + l_uw.len);
        ops.push(Q3PackOp {
            kind: Q3_PACK_INTERLEAVE_ROWS,
            shard0: l_gw.shard_idx as u32,
            shard1: l_uw.shard_idx as u32,
            param0: total_rows as u32,
            param1: w_row_bytes as u32,
            src_off0: l_gw.src_start as u64,
            src_off1: l_uw.src_start as u64,
            dst_off: gu_w_off as u64,
            ..Default::default()
        });
        offsets.insert(format!("{p}.mlp.switch_mlp.gate_up_packed.weight"), gu_w_off);

        let gu_sb2_off = alloc_slot(l_gs.len + l_gb.len + l_us.len + l_ub.len);
        let groups_per_row = 32usize;
        let sb_row_bytes = groups_per_row * 2usize; // 64 bytes per row of bf16
        assert_eq!(l_gs.len, total_rows * sb_row_bytes);
        ops.push(Q3PackOp {
            kind: Q3_PACK_INTERLEAVE_ROWS_SB2,
            shard0: l_gs.shard_idx as u32,
            shard1: l_gb.shard_idx as u32,
            shard2: l_us.shard_idx as u32,
            shard3: l_ub.shard_idx as u32,
            param0: total_rows as u32,
            param1: groups_per_row as u32,
            src_off0: l_gs.src_start as u64,
            src_off1: l_gb.src_start as u64,
            src_off2: l_us.src_start as u64,
            src_off3: l_ub.src_start as u64,
            dst_off: gu_sb2_off as u64,
            ..Default::default()
        });
        offsets.insert(format!("{p}.mlp.switch_mlp.gate_up_packed.sb2"), gu_sb2_off);

        for name in [gw, uw, gs, gb, us, ub] {
            consumed.insert(name);
        }

        // 2c. Interleaved (scale, bias) bfloat2 for o_proj
        let os = format!("{p}.self_attn.o_proj.scales");
        let ob = format!("{p}.self_attn.o_proj.biases");
        let (l_os, l_ob) = (loc_of(&os)?, loc_of(&ob)?);
        let o_sb2_off = alloc_slot(l_os.len + l_ob.len);
        push_sb2(&mut ops, l_os, l_ob, o_sb2_off);
        offsets.insert(format!("{p}.self_attn.o_proj.sb2"), o_sb2_off);
        consumed.insert(os);
        consumed.insert(ob);

        // 2d. Raw 256B-aligned MoE down_proj.weight + interleaved bfloat2 (scale, bias) sb2!
        let ds = format!("{p}.mlp.switch_mlp.down_proj.scales");
        let db = format!("{p}.mlp.switch_mlp.down_proj.biases");
        let (l_ds, l_db) = (loc_of(&ds)?, loc_of(&db)?);
        let d_sb2_off = alloc_slot(l_ds.len + l_db.len);
        push_sb2(&mut ops, l_ds, l_db, d_sb2_off);
        offsets.insert(format!("{p}.mlp.switch_mlp.down_packed.sb2"), d_sb2_off);
        consumed.insert(ds);
        consumed.insert(db);

        // 2e. Interleaved (scale, bias) bfloat2 for router_gate
        let rs = format!("{p}.mlp.gate.scales");
        let rb = format!("{p}.mlp.gate.biases");
        let (l_rs, l_rb) = (loc_of(&rs)?, loc_of(&rb)?);
        let r_sb2_off = alloc_slot(l_rs.len + l_rb.len);
        push_sb2(&mut ops, l_rs, l_rb, r_sb2_off);
        offsets.insert(format!("{p}.mlp.gate.sb2"), r_sb2_off);
        consumed.insert(rs);
        consumed.insert(rb);
    }

    // 2f. Interleaved (scale, bias) bfloat2 for lm_head
    let lms = "lm_head.scales".to_string();
    let lmb = "lm_head.biases".to_string();
    let (l_lms, l_lmb) = (loc_of(&lms)?, loc_of(&lmb)?);
    let lm_sb2_off = alloc_slot(l_lms.len + l_lmb.len);
    push_sb2(&mut ops, l_lms, l_lmb, lm_sb2_off);
    offsets.insert("lm_head.sb2".to_string(), lm_sb2_off);
    consumed.insert(lms);
    consumed.insert(lmb);

    // Copy all remaining tensors raw with 256-byte alignment
    for (name, &loc) in &locs {
        if consumed.contains(name) {
            continue;
        }
        let off = alloc_slot(loc.len);
        offsets.insert(name.clone(), off);
        push_copy(&mut ops, loc, off);
    }
    let total_bytes = (cursor + (TENSOR_ALIGN - 1)) & !(TENSOR_ALIGN - 1);

    // Pre-flight check: verify Metal 4+ + Apple GPU Family 9+ and full weights + BF16 KV + scratch
    // fit in the device working set BEFORE allocating the 16 GiB weight arena.
    let total_gpu_needed = (total_bytes as u64)
        .saturating_add(q3_kv_bytes_for_seq_len(max_seq_len))
        .saturating_add(Q3_SCRATCH_OVERHEAD_BYTES);
    require_working_set_fit(
        total_gpu_needed,
        &format!("Qwen3-Coder-30B-A3B weights + BF16 KV ({max_seq_len} ctx) + scratch"),
    )?;

    // 3. Allocate ONE single unified Metal 4 weight buffer (~16.00 GiB).
    let t_alloc = Instant::now();
    let arena = WeightArena::alloc(total_bytes).context("failed to allocate Metal weight arena")?;
    let arena_alloc_ms = t_alloc.elapsed().as_secs_f64() * 1000.0;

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

    let lm_w = addr_of("lm_head.weight")?;
    let lm_sb2 = addr_of("lm_head.sb2")?;
    let mut addrs = Q3ModelAddrs {
        embed_tokens: quant_of("model.embed_tokens")?,
        final_norm: addr_of("model.norm.weight")?,
        lm_head: Q3QuantTensorAddrs {
            weight: lm_w,
            scales: lm_sb2,
            biases: lm_sb2,
        },
        layers: [Q3LayerAddrs::default(); Q3_NUM_LAYERS],
    };

    for l in 0..Q3_NUM_LAYERS {
        let p = format!("model.layers.{l}");
        let qkv_w = addr_of(&format!("{p}.self_attn.qkv_packed.weight"))?;
        let qkv_sb2 = addr_of(&format!("{p}.self_attn.qkv_packed.sb2"))?;
        let gu_w = addr_of(&format!("{p}.mlp.switch_mlp.gate_up_packed.weight"))?;
        let gu_sb2 = addr_of(&format!("{p}.mlp.switch_mlp.gate_up_packed.sb2"))?;
        let o_w = addr_of(&format!("{p}.self_attn.o_proj.weight"))?;
        let o_sb2 = addr_of(&format!("{p}.self_attn.o_proj.sb2"))?;
        let dn_w = addr_of(&format!("{p}.mlp.switch_mlp.down_proj.weight"))?;
        let dn_sb2 = addr_of(&format!("{p}.mlp.switch_mlp.down_packed.sb2"))?;

        let rg_w = addr_of(&format!("{p}.mlp.gate.weight"))?;
        let rg_sb2 = addr_of(&format!("{p}.mlp.gate.sb2"))?;
        addrs.layers[l] = Q3LayerAddrs {
            input_layernorm: addr_of(&format!("{p}.input_layernorm.weight"))?,
            q_proj: Q3QuantTensorAddrs {
                weight: qkv_w,
                scales: qkv_sb2,
                biases: qkv_sb2,
            },
            k_proj: Q3QuantTensorAddrs::default(),
            v_proj: Q3QuantTensorAddrs::default(),
            o_proj: Q3QuantTensorAddrs {
                weight: o_w,
                scales: o_sb2,
                biases: o_sb2,
            },
            q_norm: addr_of(&format!("{p}.self_attn.q_norm.weight"))?,
            k_norm: addr_of(&format!("{p}.self_attn.k_norm.weight"))?,
            post_attention_layernorm: addr_of(&format!("{p}.post_attention_layernorm.weight"))?,
            router_gate: Q3QuantTensorAddrs {
                weight: rg_w,
                scales: rg_sb2,
                biases: rg_sb2,
            },
            moe_gate_proj: Q3QuantTensorAddrs {
                weight: gu_w,
                scales: gu_sb2,
                biases: gu_sb2,
            },
            moe_up_proj: Q3QuantTensorAddrs::default(),
            moe_down_proj: Q3QuantTensorAddrs {
                weight: dn_w,
                scales: dn_sb2,
                biases: dn_sb2,
            },
        };
    }

    // 5. Zero-copy wrap all mmap'd shards via newBufferWithBytesNoCopy and execute GPU weight
    //    packing (~455 GB/s on M4 Max) CONCURRENTLY with KV allocation & parallel 47-PSO builds!
    let shard_slices: Vec<Q3ShardSlice> = ckpt
        .shards
        .iter()
        .map(|s| Q3ShardSlice {
            ptr: s.mmap.as_ptr(),
            len: s.mmap.len(),
        })
        .collect();

    let (engine, parallel_pack_ms, engine_init_ms) = Qwen3Metal4Engine::new_with_gpu_pack(
        arena,
        &addrs,
        &shard_slices,
        &ops,
        max_seq_len,
        ckpt.config.rms_norm_eps as f32,
        ckpt.config.rope_theta as f32,
    )
    .context("failed to initialize Qwen3Metal4Engine with GPU pack")?;

    let timings = LoadTimings {
        mmap_ms,
        arena_alloc_ms,
        parallel_pack_ms,
        engine_init_ms,
        total_cold_load_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        arena_bytes: total_bytes,
        resolved_snapshot,
    };

    Ok((engine, timings))
}

/// Loads the optional dense `Qwen3-0.6B` 4-bit MLX speculative draft model if `./models/qwen3-0.6b-4bit`
/// is symlinked relative to `repo_root`. Returns `Ok(None)` with zero overhead when absent.
pub fn load_optional_qwen3_draft_engine(
    repo_root: &Path,
    max_seq_len: u32,
) -> Result<Option<(Qwen3DraftEngine, f64)>> {
    let t0 = Instant::now();
    let Some(ckpt) = Qwen3DenseMappedCheckpoint::open_optional_draft_from_repo_root(repo_root)
        .context("failed to validate optional ./models/qwen3-0.6b-4bit draft model")?
    else {
        return Ok(None);
    };

    let mut locs: HashMap<String, TensorSliceLoc> = HashMap::with_capacity(512);
    for (shard_idx, shard) in ckpt.shards.iter().enumerate() {
        for (name, meta) in &shard.tensors {
            let len = meta.data_offsets[1] - meta.data_offsets[0];
            locs.insert(
                name.clone(),
                TensorSliceLoc {
                    shard_idx,
                    src_start: shard.data_start + meta.data_offsets[0],
                    len,
                },
            );
        }
    }
    let loc_of = |name: &str| -> Result<TensorSliceLoc> {
        locs.get(name)
            .copied()
            .ok_or_else(|| anyhow!("missing required draft tensor '{name}' in checkpoint"))
    };

    let mut ops: Vec<Q3PackOp> = Vec::with_capacity(400);
    let mut offsets: HashMap<String, usize> = HashMap::with_capacity(512);
    let mut consumed: HashSet<String> = HashSet::with_capacity(400);
    let mut cursor: usize = 0;

    let mut alloc_slot = |len: usize| -> usize {
        let aligned = (cursor + (TENSOR_ALIGN - 1)) & !(TENSOR_ALIGN - 1);
        cursor = aligned + len;
        aligned
    };
    let push_copy = |ops: &mut Vec<Q3PackOp>, src: TensorSliceLoc, dst_off: usize| {
        ops.push(Q3PackOp {
            kind: Q3_PACK_COPY,
            shard0: src.shard_idx as u32,
            src_off0: src.src_start as u64,
            dst_off: dst_off as u64,
            len_or_count: src.len as u64,
            ..Default::default()
        });
    };
    let push_sb2 = |ops: &mut Vec<Q3PackOp>,
                    s: TensorSliceLoc,
                    b: TensorSliceLoc,
                    dst_off: usize| {
        ops.push(Q3PackOp {
            kind: Q3_PACK_INTERLEAVE_SB2,
            shard0: s.shard_idx as u32,
            shard1: b.shard_idx as u32,
            src_off0: s.src_start as u64,
            src_off1: b.src_start as u64,
            dst_off: dst_off as u64,
            len_or_count: (s.len / 2) as u64,
            ..Default::default()
        });
    };

    for l in 0..QD_NUM_LAYERS {
        let p = format!("model.layers.{l}");

        // Contiguous QKV ([4096, 1024])
        let qw = format!("{p}.self_attn.q_proj.weight");
        let kw = format!("{p}.self_attn.k_proj.weight");
        let vw = format!("{p}.self_attn.v_proj.weight");
        let qs = format!("{p}.self_attn.q_proj.scales");
        let qb = format!("{p}.self_attn.q_proj.biases");
        let ks = format!("{p}.self_attn.k_proj.scales");
        let kb = format!("{p}.self_attn.k_proj.biases");
        let vs = format!("{p}.self_attn.v_proj.scales");
        let vb = format!("{p}.self_attn.v_proj.biases");

        let (l_qw, l_kw, l_vw) = (loc_of(&qw)?, loc_of(&kw)?, loc_of(&vw)?);
        let (l_qs, l_qb) = (loc_of(&qs)?, loc_of(&qb)?);
        let (l_ks, l_kb) = (loc_of(&ks)?, loc_of(&kb)?);
        let (l_vs, l_vb) = (loc_of(&vs)?, loc_of(&vb)?);

        let qkv_w_off = alloc_slot(l_qw.len + l_kw.len + l_vw.len);
        push_copy(&mut ops, l_qw, qkv_w_off);
        push_copy(&mut ops, l_kw, qkv_w_off + l_qw.len);
        push_copy(&mut ops, l_vw, qkv_w_off + l_qw.len + l_kw.len);
        offsets.insert(format!("{p}.self_attn.qkv_packed.weight"), qkv_w_off);

        let qkv_sb2_off = alloc_slot(l_qs.len + l_qb.len + l_ks.len + l_kb.len + l_vs.len + l_vb.len);
        push_sb2(&mut ops, l_qs, l_qb, qkv_sb2_off);
        push_sb2(&mut ops, l_ks, l_kb, qkv_sb2_off + l_qs.len + l_qb.len);
        push_sb2(
            &mut ops,
            l_vs,
            l_vb,
            qkv_sb2_off + l_qs.len + l_qb.len + l_ks.len + l_kb.len,
        );
        offsets.insert(format!("{p}.self_attn.qkv_packed.sb2"), qkv_sb2_off);
        for name in [qw, kw, vw, qs, qb, ks, kb, vs, vb] {
            consumed.insert(name);
        }

        // o_proj sb2
        let os = format!("{p}.self_attn.o_proj.scales");
        let ob = format!("{p}.self_attn.o_proj.biases");
        let (l_os, l_ob) = (loc_of(&os)?, loc_of(&ob)?);
        let o_sb2_off = alloc_slot(l_os.len + l_ob.len);
        push_sb2(&mut ops, l_os, l_ob, o_sb2_off);
        offsets.insert(format!("{p}.self_attn.o_proj.sb2"), o_sb2_off);
        consumed.insert(os);
        consumed.insert(ob);

        // Interleaved Gate+Up ([3072, 2, 1024])
        let gw = format!("{p}.mlp.gate_proj.weight");
        let uw = format!("{p}.mlp.up_proj.weight");
        let gs = format!("{p}.mlp.gate_proj.scales");
        let gb = format!("{p}.mlp.gate_proj.biases");
        let us = format!("{p}.mlp.up_proj.scales");
        let ub = format!("{p}.mlp.up_proj.biases");
        let (l_gw, l_uw) = (loc_of(&gw)?, loc_of(&uw)?);
        let (l_gs, l_gb) = (loc_of(&gs)?, loc_of(&gb)?);
        let (l_us, l_ub) = (loc_of(&us)?, loc_of(&ub)?);

        let gu_w_off = alloc_slot(l_gw.len + l_uw.len);
        ops.push(Q3PackOp {
            kind: Q3_PACK_INTERLEAVE_ROWS,
            shard0: l_gw.shard_idx as u32,
            shard1: l_uw.shard_idx as u32,
            param0: 3072,
            param1: 128 * 4, // 512 bytes per row (1024 4-bit weights)
            src_off0: l_gw.src_start as u64,
            src_off1: l_uw.src_start as u64,
            dst_off: gu_w_off as u64,
            ..Default::default()
        });
        offsets.insert(format!("{p}.mlp.gate_up_packed.weight"), gu_w_off);

        let gu_sb2_off = alloc_slot(l_gs.len + l_gb.len + l_us.len + l_ub.len);
        ops.push(Q3PackOp {
            kind: Q3_PACK_INTERLEAVE_ROWS_SB2,
            shard0: l_gs.shard_idx as u32,
            shard1: l_gb.shard_idx as u32,
            shard2: l_us.shard_idx as u32,
            shard3: l_ub.shard_idx as u32,
            param0: 3072,
            param1: 16, // 1024 / 64 = 16 groups/row
            src_off0: l_gs.src_start as u64,
            src_off1: l_gb.src_start as u64,
            src_off2: l_us.src_start as u64,
            src_off3: l_ub.src_start as u64,
            dst_off: gu_sb2_off as u64,
            ..Default::default()
        });
        offsets.insert(format!("{p}.mlp.gate_up_packed.sb2"), gu_sb2_off);
        for name in [gw, uw, gs, gb, us, ub] {
            consumed.insert(name);
        }

        // down_proj sb2
        let ds = format!("{p}.mlp.down_proj.scales");
        let db = format!("{p}.mlp.down_proj.biases");
        let (l_ds, l_db) = (loc_of(&ds)?, loc_of(&db)?);
        let d_sb2_off = alloc_slot(l_ds.len + l_db.len);
        push_sb2(&mut ops, l_ds, l_db, d_sb2_off);
        offsets.insert(format!("{p}.mlp.down_proj.sb2"), d_sb2_off);
        consumed.insert(ds);
        consumed.insert(db);
    }

    // Handle either explicit `lm_head` or tied `model.embed_tokens`!
    let has_explicit_lm_head = locs.contains_key("lm_head.weight");
    let (lm_s_name, lm_b_name) = if has_explicit_lm_head {
        ("lm_head.scales", "lm_head.biases")
    } else {
        ("model.embed_tokens.scales", "model.embed_tokens.biases")
    };
    let (l_lms, l_lmb) = (loc_of(lm_s_name)?, loc_of(lm_b_name)?);
    let lm_sb2_off = alloc_slot(l_lms.len + l_lmb.len);
    push_sb2(&mut ops, l_lms, l_lmb, lm_sb2_off);
    offsets.insert("draft_lm_head.sb2".to_string(), lm_sb2_off);
    if has_explicit_lm_head {
        consumed.insert("lm_head.scales".to_string());
        consumed.insert("lm_head.biases".to_string());
    }

    for (name, &loc) in &locs {
        if consumed.contains(name) {
            continue;
        }
        let off = alloc_slot(loc.len);
        offsets.insert(name.clone(), off);
        push_copy(&mut ops, loc, off);
    }
    let total_bytes = (cursor + (TENSOR_ALIGN - 1)) & !(TENSOR_ALIGN - 1);

    let draft_gpu_needed = (total_bytes as u64)
        .saturating_add(qd_kv_bytes_for_seq_len(max_seq_len))
        .saturating_add(QD_SCRATCH_OVERHEAD_BYTES);
    match require_working_set_fit(
        draft_gpu_needed,
        &format!("optional Qwen3-0.6B draft model ({max_seq_len} ctx)"),
    ) {
        Ok(_) => {}
        Err(err @ Metal4Error::InsufficientWorkingSet { .. }) => {
            eprintln!("[studio] Skipping optional draft model: {err}");
            return Ok(None);
        }
        Err(err) => return Err(err.into()),
    }

    let arena = WeightArena::alloc(total_bytes).context("failed to allocate draft weight arena")?;
    let gpu_base = arena.gpu_addr();
    let addr_of = |name: &str| -> Result<u64> {
        let off = offsets
            .get(name)
            .ok_or_else(|| anyhow!("missing required draft tensor '{name}'"))?;
        Ok(gpu_base + (*off as u64))
    };

    let lm_w_addr = if has_explicit_lm_head {
        addr_of("lm_head.weight")?
    } else {
        addr_of("model.embed_tokens.weight")?
    };
    let lm_sb2_addr = addr_of("draft_lm_head.sb2")?;
    let mut addrs = QdModelAddrs {
        embed_tokens: Q3QuantTensorAddrs {
            weight: addr_of("model.embed_tokens.weight")?,
            scales: addr_of("model.embed_tokens.scales")?,
            biases: addr_of("model.embed_tokens.biases")?,
        },
        final_norm: addr_of("model.norm.weight")?,
        lm_head: Q3QuantTensorAddrs {
            weight: lm_w_addr,
            scales: lm_sb2_addr,
            biases: lm_sb2_addr,
        },
        layers: [QdLayerAddrs::default(); QD_NUM_LAYERS],
    };

    for l in 0..QD_NUM_LAYERS {
        let p = format!("model.layers.{l}");
        let qkv_sb2 = addr_of(&format!("{p}.self_attn.qkv_packed.sb2"))?;
        let o_sb2 = addr_of(&format!("{p}.self_attn.o_proj.sb2"))?;
        let gu_sb2 = addr_of(&format!("{p}.mlp.gate_up_packed.sb2"))?;
        let d_sb2 = addr_of(&format!("{p}.mlp.down_proj.sb2"))?;
        addrs.layers[l] = QdLayerAddrs {
            input_layernorm: addr_of(&format!("{p}.input_layernorm.weight"))?,
            qkv_proj: Q3QuantTensorAddrs {
                weight: addr_of(&format!("{p}.self_attn.qkv_packed.weight"))?,
                scales: qkv_sb2,
                biases: qkv_sb2,
            },
            o_proj: Q3QuantTensorAddrs {
                weight: addr_of(&format!("{p}.self_attn.o_proj.weight"))?,
                scales: o_sb2,
                biases: o_sb2,
            },
            q_norm: addr_of(&format!("{p}.self_attn.q_norm.weight"))?,
            k_norm: addr_of(&format!("{p}.self_attn.k_norm.weight"))?,
            post_attention_layernorm: addr_of(&format!("{p}.post_attention_layernorm.weight"))?,
            gate_up_proj: Q3QuantTensorAddrs {
                weight: addr_of(&format!("{p}.mlp.gate_up_packed.weight"))?,
                scales: gu_sb2,
                biases: gu_sb2,
            },
            down_proj: Q3QuantTensorAddrs {
                weight: addr_of(&format!("{p}.mlp.down_proj.weight"))?,
                scales: d_sb2,
                biases: d_sb2,
            },
        };
    }

    let shard_slices: Vec<Q3ShardSlice> = ckpt
        .shards
        .iter()
        .map(|s| Q3ShardSlice {
            ptr: s.mmap.as_ptr(),
            len: s.mmap.len(),
        })
        .collect();

    let draft_engine = Qwen3DraftEngine::new_with_gpu_pack(
        arena,
        &addrs,
        &shard_slices,
        &ops,
        max_seq_len,
        ckpt.config.rms_norm_eps as f32,
        ckpt.config.rope_theta as f32,
    )
    .context("failed to initialize Qwen3DraftEngine")?;

    Ok(Some((draft_engine, t0.elapsed().as_secs_f64() * 1000.0)))
}

// ============================================================================
// Qwen4-35B-A3B Active-Text WeightArena Planner (excludes 10.73 GiB PLE n-gram
// tables and any vision tensors; matches `studio_metal::qwen4` #7 FFI layout).
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4QuantOffsets {
    pub weight: usize,
    pub scales: usize,
    pub biases: usize,
}

impl Qwen4QuantOffsets {
    pub fn to_gpu_addrs(self, gpu_base: u64) -> Q3QuantTensorAddrs {
        Q3QuantTensorAddrs {
            weight: if self.weight == usize::MAX { 0 } else { gpu_base + self.weight as u64 },
            scales: if self.scales == usize::MAX { 0 } else { gpu_base + self.scales as u64 },
            biases: if self.biases == usize::MAX { 0 } else { gpu_base + self.biases as u64 },
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4HyperConnOffsets {
    pub hc_norm: usize,
    pub mix_down: Qwen4QuantOffsets,
    pub mix_up: Qwen4QuantOffsets,
}

impl Qwen4HyperConnOffsets {
    pub fn to_gpu_addrs(self, gpu_base: u64) -> Q4HyperConnAddrs {
        Q4HyperConnAddrs {
            hc_norm: gpu_base + self.hc_norm as u64,
            mix_down: self.mix_down.to_gpu_addrs(gpu_base),
            mix_up: self.mix_up.to_gpu_addrs(gpu_base),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4PleOffsets {
    /// Contiguous `key_proj[8192,2048] + value_proj[2048,2048] = [10240,2048]` + `sb2`.
    pub kv_proj: Qwen4QuantOffsets,
    pub norm_key: usize,
    pub norm_query: usize,
    pub norm_conv: usize,
    pub conv1d_weight: usize,
}

impl Qwen4PleOffsets {
    pub fn to_gpu_addrs(self, gpu_base: u64) -> Q4PleAddrs {
        Q4PleAddrs {
            kv_proj: self.kv_proj.to_gpu_addrs(gpu_base),
            norm_key: gpu_base + self.norm_key as u64,
            norm_query: gpu_base + self.norm_query as u64,
            norm_conv: gpu_base + self.norm_conv as u64,
            conv1d_weight: gpu_base + self.conv1d_weight as u64,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4LayerOffsets {
    pub is_full_attn: u32,
    pub full_or_linear_idx: u32,
    pub attn_hc: Qwen4HyperConnOffsets,
    pub mlp_hc: Qwen4HyperConnOffsets,
    // Linear attention (DeltaNet)
    pub lin_in_proj_qkvzab: Qwen4QuantOffsets,
    pub lin_out_proj: Qwen4QuantOffsets,
    pub lin_conv1d_weight: usize,
    pub lin_a_log: usize,
    pub lin_dt_bias: usize,
    pub lin_norm_weight: usize,
    // Full attention + QSA indexer
    pub full_qkv_idx_proj: Qwen4QuantOffsets,
    pub full_o_proj: Qwen4QuantOffsets,
    pub full_q_norm: usize,
    pub full_k_norm: usize,
    pub full_idx_q_norm: usize,
    pub full_idx_k_norm: usize,
    // MoE + shared expert
    pub router_gate_bf16: usize,
    pub shared_expert_gate: Qwen4QuantOffsets,
    pub moe_gate_up_proj: Qwen4QuantOffsets,
    pub moe_down_proj: Qwen4QuantOffsets,
    pub shared_gate_up_proj: Qwen4QuantOffsets,
    pub shared_down_proj: Qwen4QuantOffsets,
}

impl Qwen4LayerOffsets {
    pub fn to_gpu_addrs(self, gpu_base: u64) -> Q4LayerAddrs {
        let mut out = Q4LayerAddrs {
            is_full_attn: self.is_full_attn,
            full_or_linear_idx: self.full_or_linear_idx,
            attn_hc: self.attn_hc.to_gpu_addrs(gpu_base),
            mlp_hc: self.mlp_hc.to_gpu_addrs(gpu_base),
            router_gate_bf16: gpu_base + self.router_gate_bf16 as u64,
            shared_expert_gate: self.shared_expert_gate.to_gpu_addrs(gpu_base),
            moe_gate_up_proj: self.moe_gate_up_proj.to_gpu_addrs(gpu_base),
            moe_down_proj: self.moe_down_proj.to_gpu_addrs(gpu_base),
            shared_gate_up_proj: self.shared_gate_up_proj.to_gpu_addrs(gpu_base),
            shared_down_proj: self.shared_down_proj.to_gpu_addrs(gpu_base),
            ..Default::default()
        };
        if self.is_full_attn == 0 {
            out.lin_in_proj_qkvzab = self.lin_in_proj_qkvzab.to_gpu_addrs(gpu_base);
            out.lin_out_proj = self.lin_out_proj.to_gpu_addrs(gpu_base);
            out.lin_conv1d_weight = gpu_base + self.lin_conv1d_weight as u64;
            out.lin_a_log = gpu_base + self.lin_a_log as u64;
            out.lin_dt_bias = gpu_base + self.lin_dt_bias as u64;
            out.lin_norm_weight = gpu_base + self.lin_norm_weight as u64;
        } else {
            out.full_qkv_idx_proj = self.full_qkv_idx_proj.to_gpu_addrs(gpu_base);
            out.full_o_proj = self.full_o_proj.to_gpu_addrs(gpu_base);
            out.full_q_norm = gpu_base + self.full_q_norm as u64;
            out.full_k_norm = gpu_base + self.full_k_norm as u64;
            out.full_idx_q_norm = gpu_base + self.full_idx_q_norm as u64;
            out.full_idx_k_norm = gpu_base + self.full_idx_k_norm as u64;
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct Qwen4ModelOffsets {
    pub embed_tokens: Qwen4QuantOffsets,
    pub final_hc_mixer: Qwen4HyperConnOffsets,
    pub lm_head: Qwen4QuantOffsets,
    pub ple_layer_idx: u32,
    pub ple: Qwen4PleOffsets,
    pub layers: Vec<Qwen4LayerOffsets>,
}

impl Qwen4ModelOffsets {
    pub fn to_gpu_addrs(&self, gpu_base: u64) -> Result<Q4ModelAddrs> {
        if self.layers.len() != Q4_NUM_LAYERS {
            anyhow::bail!(
                "Qwen4ModelOffsets has {} layers, expected {Q4_NUM_LAYERS}",
                self.layers.len()
            );
        }
        let mut layers = [Q4LayerAddrs::default(); Q4_NUM_LAYERS];
        for (i, l) in self.layers.iter().enumerate() {
            layers[i] = l.to_gpu_addrs(gpu_base);
        }
        Ok(Q4ModelAddrs {
            embed_tokens: self.embed_tokens.to_gpu_addrs(gpu_base),
            final_hc_mixer: self.final_hc_mixer.to_gpu_addrs(gpu_base),
            final_norm: 0, // Qwen4 has no separate final norm after final_hc_mixer
            lm_head: self.lm_head.to_gpu_addrs(gpu_base),
            ple_layer_idx: self.ple_layer_idx,
            _pad: 0,
            ple: self.ple.to_gpu_addrs(gpu_base),
            layers,
        })
    }
}

#[derive(Debug)]
pub struct Qwen4ArenaPlan {
    pub ops: Vec<Q3PackOp>,
    pub total_arena_bytes: usize,
    #[allow(dead_code)]
    pub active_tensor_count: usize,
    #[allow(dead_code)]
    pub skipped_non_arena_count: usize,
    pub offsets: Qwen4ModelOffsets,
}

/// CPU-side PLE n-gram embedding gatherer backed directly by the mmap'd safetensors shards.
/// Keeps the 16 PLE n-gram tables (`10.73 GiB`) outside the wired GPU `WeightArena`.
pub struct Qwen4PleGatherer {
    ckpt: Qwen4MappedCheckpoint,
}

impl Qwen4PleGatherer {
    pub fn new(ckpt: Qwen4MappedCheckpoint) -> Self {
        Self { ckpt }
    }

    pub fn checkpoint(&self) -> &Qwen4MappedCheckpoint {
        &self.ckpt
    }

    pub fn eos_token_id(&self) -> u32 {
        self.ckpt.config.text_config.ple_eos_token_id()
    }

    pub fn new_history(&self) -> Qwen4PleTokenHistory {
        Qwen4PleTokenHistory::new(self.eos_token_id())
    }

    pub fn gather_token(
        &self,
        token_id: u32,
        history: &mut Qwen4PleTokenHistory,
        out_2048: &mut [f32],
    ) -> Result<()> {
        self.ckpt
            .gather_ple_embed_token(token_id, history, out_2048)
            .context("failed to gather Qwen4 PLE n-gram embedding for token")
    }

    pub fn gather_batch(
        &self,
        token_ids: &[u32],
        history: &mut Qwen4PleTokenHistory,
    ) -> Result<Vec<f32>> {
        self.ckpt
            .gather_ple_embed_batch(token_ids, history)
            .context("failed to gather Qwen4 PLE n-gram embeddings for batch")
    }

    pub fn gather_multi_seq_into(
        &self,
        seq_slots: &[u32],
        token_ids: &[u32],
        histories: &mut [Qwen4PleTokenHistory],
        out: &mut Vec<f32>,
    ) -> Result<()> {
        if seq_slots.len() != token_ids.len() {
            anyhow::bail!(
                "gather_multi_seq length mismatch: seq_slots={} vs token_ids={}",
                seq_slots.len(),
                token_ids.len()
            );
        }
        let histories_len = histories.len();
        out.resize(token_ids.len() * Q4_HIDDEN_DIM, 0.0f32);
        for (i, (&slot, &tok)) in seq_slots.iter().zip(token_ids.iter()).enumerate() {
            let hist = histories.get_mut(slot as usize).ok_or_else(|| {
                anyhow!("PLE history seq_slot {slot} out of bounds (len={histories_len})")
            })?;
            let start = i * Q4_HIDDEN_DIM;
            self.gather_token(tok, hist, &mut out[start..start + Q4_HIDDEN_DIM])?;
        }
        Ok(())
    }

    pub fn gather_multi_seq(
        &self,
        seq_slots: &[u32],
        token_ids: &[u32],
        histories: &mut [Qwen4PleTokenHistory],
    ) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(token_ids.len() * Q4_HIDDEN_DIM);
        self.gather_multi_seq_into(seq_slots, token_ids, histories, &mut out)?;
        Ok(out)
    }
}

/// Loads a validated Qwen4-35B-A3B checkpoint via `./models/<model_name>`, packs only the
/// `18.39 GiB` active text tensors into a wired GPU `WeightArena`, and returns the live
/// `Qwen4Metal4Engine` alongside `Qwen4PleGatherer` (keeping the mmap'd shards alive for
/// zero-GPU-memory CPU PLE n-gram gathers).
pub fn load_qwen4_engine_for_model(
    repo_root: &Path,
    model_name: &str,
    max_seq_len: u32,
    max_snapshot_slots: u32,
) -> Result<(Qwen4Metal4Engine, Qwen4PleGatherer, LoadTimings)> {
    let max_active_seqs = if max_snapshot_slots > 0 {
        Q4_MAX_BATCH_SEQS as u32
    } else {
        8
    };
    load_qwen4_engine_with_slots(
        repo_root,
        model_name,
        max_seq_len,
        max_active_seqs,
        max_snapshot_slots,
    )
}

pub fn load_qwen4_engine_with_slots(
    repo_root: &Path,
    model_name: &str,
    max_seq_len: u32,
    max_active_seqs: u32,
    max_snapshot_slots: u32,
) -> Result<(Qwen4Metal4Engine, Qwen4PleGatherer, LoadTimings)> {
    let t_total = Instant::now();
    let ckpt = Qwen4MappedCheckpoint::open_from_repo_root(repo_root, model_name)
        .with_context(|| format!("failed to open Qwen4 checkpoint './models/{model_name}'"))?;
    let resolved_snapshot = ckpt.inspection().resolved_snapshot;
    let mmap_ms = ckpt.mmap_load_ms;

    // 1. Plan 256-byte-aligned active-text GPU WeightArena (~18.39 GiB; excludes 16 PLE n-gram tables).
    let plan = plan_qwen4_weight_arena(&ckpt)?;
    let total_bytes = plan.total_arena_bytes;

    // 2. Pre-flight working-set check BEFORE allocating the 18.39 GiB WeightArena.
    let total_gpu_needed = (total_bytes as u64).saturating_add(q4_total_runtime_bytes(
        max_seq_len,
        max_active_seqs,
        max_snapshot_slots,
    ));
    require_working_set_fit(
        total_gpu_needed,
        &format!(
            "Qwen4-35B-A3B active weights (18.39 GiB) + BF16 KV ({max_seq_len} ctx) + BF16 indexer + {max_active_seqs} active / {max_snapshot_slots} snap recurrent states + scratch"
        ),
    )?;

    // 3. Allocate ONE single unified Metal 4 weight buffer (~18.39 GiB).
    let t_alloc = Instant::now();
    let arena =
        WeightArena::alloc(total_bytes).context("failed to allocate Qwen4 Metal weight arena")?;
    let arena_alloc_ms = t_alloc.elapsed().as_secs_f64() * 1000.0;

    // 4. Resolve GPU addresses for every active text tensor in Q4ModelAddrs.
    let addrs = plan.offsets.to_gpu_addrs(arena.gpu_addr())?;

    // 5. Zero-copy wrap all mmap'd shards and execute GPU weight packing in parallel with PSO build.
    let shard_slices: Vec<Q3ShardSlice> = ckpt
        .shards
        .iter()
        .map(|s| Q3ShardSlice {
            ptr: s.mmap.as_ptr(),
            len: s.mmap.len(),
        })
        .collect();

    let (engine, parallel_pack_ms, engine_init_ms) = Qwen4Metal4Engine::new_with_gpu_pack(
        arena,
        &addrs,
        &shard_slices,
        &plan.ops,
        max_seq_len,
        max_active_seqs,
        max_snapshot_slots,
        ckpt.config.text_config.rms_norm_eps as f32,
        ckpt.config.text_config.effective_rope_theta() as f32,
    )
    .context("failed to initialize Qwen4Metal4Engine with GPU pack")?;

    let timings = LoadTimings {
        mmap_ms,
        arena_alloc_ms,
        parallel_pack_ms,
        engine_init_ms,
        total_cold_load_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        arena_bytes: total_bytes,
        resolved_snapshot,
    };

    Ok((engine, Qwen4PleGatherer::new(ckpt), timings))
}

/// Plans the 256-byte-aligned unified GPU `WeightArena` (~18.39 GiB) and `Q3PackOp` GPU-pack
/// descriptors for a validated `Qwen4MappedCheckpoint`, strictly keeping the 16 PLE n-gram tables
/// (10.73 GiB) and any `model.vision_tower.*` tensors OUTSIDE `WeightArena`.
pub fn plan_qwen4_weight_arena(ckpt: &Qwen4MappedCheckpoint) -> Result<Qwen4ArenaPlan> {
    let mut locs: HashMap<String, TensorSliceLoc> = HashMap::with_capacity(2300);
    let mut skipped_non_arena = 0usize;
    for (shard_idx, shard) in ckpt.shards.iter().enumerate() {
        for (name, meta) in &shard.tensors {
            if !is_qwen4_active_gpu_tensor(name) {
                skipped_non_arena += 1;
                continue;
            }
            let len = meta.data_offsets[1] - meta.data_offsets[0];
            locs.insert(
                name.clone(),
                TensorSliceLoc {
                    shard_idx,
                    src_start: shard.data_start + meta.data_offsets[0],
                    len,
                },
            );
        }
    }
    plan_qwen4_weight_arena_from_locs(&ckpt.config, &locs, skipped_non_arena)
}

struct Qwen4ArenaBuilder<'a> {
    locs: &'a HashMap<String, TensorSliceLoc>,
    ops: Vec<Q3PackOp>,
    consumed: HashSet<String>,
    cursor: usize,
}

impl<'a> Qwen4ArenaBuilder<'a> {
    fn new(locs: &'a HashMap<String, TensorSliceLoc>) -> Self {
        Self {
            locs,
            ops: Vec::with_capacity(1600),
            consumed: HashSet::with_capacity(2400),
            cursor: 0,
        }
    }

    fn loc_of(&self, name: &str) -> Result<TensorSliceLoc> {
        self.locs
            .get(name)
            .copied()
            .ok_or_else(|| anyhow!("missing required active Qwen4 tensor '{name}'"))
    }

    fn alloc_slot(&mut self, len: usize) -> usize {
        let aligned = (self.cursor + (TENSOR_ALIGN - 1)) & !(TENSOR_ALIGN - 1);
        self.cursor = aligned + len;
        aligned
    }

    fn push_copy(&mut self, src: TensorSliceLoc, dst_off: usize) {
        self.ops.push(Q3PackOp {
            kind: Q3_PACK_COPY,
            shard0: src.shard_idx as u32,
            src_off0: src.src_start as u64,
            dst_off: dst_off as u64,
            len_or_count: src.len as u64,
            ..Default::default()
        });
    }

    fn push_sb2(&mut self, s: TensorSliceLoc, b: TensorSliceLoc, dst_off: usize) {
        self.ops.push(Q3PackOp {
            kind: Q3_PACK_INTERLEAVE_SB2,
            shard0: s.shard_idx as u32,
            shard1: b.shard_idx as u32,
            src_off0: s.src_start as u64,
            src_off1: b.src_start as u64,
            dst_off: dst_off as u64,
            len_or_count: (s.len / 2) as u64,
            ..Default::default()
        });
    }

    fn pack_raw(&mut self, name: &str) -> Result<usize> {
        let loc = self.loc_of(name)?;
        let off = self.alloc_slot(loc.len);
        self.push_copy(loc, off);
        self.consumed.insert(name.to_string());
        Ok(off)
    }

    fn pack_single_sb2(&mut self, prefix: &str) -> Result<Qwen4QuantOffsets> {
        let wn = format!("{prefix}.weight");
        let sn = format!("{prefix}.scales");
        let bn = format!("{prefix}.biases");
        let (lw, ls, lb) = (self.loc_of(&wn)?, self.loc_of(&sn)?, self.loc_of(&bn)?);
        let w_off = self.alloc_slot(lw.len);
        self.push_copy(lw, w_off);
        let sb2_off = self.alloc_slot(ls.len + lb.len);
        self.push_sb2(ls, lb, sb2_off);
        self.consumed.insert(wn);
        self.consumed.insert(sn);
        self.consumed.insert(bn);
        Ok(Qwen4QuantOffsets {
            weight: w_off,
            scales: sb2_off,
            biases: sb2_off,
        })
    }

    fn pack_concat_sb2(&mut self, prefixes: &[String]) -> Result<Qwen4QuantOffsets> {
        let mut ws = Vec::with_capacity(prefixes.len());
        let mut sbs = Vec::with_capacity(prefixes.len());
        let mut total_w = 0usize;
        let mut total_sb = 0usize;
        for p in prefixes {
            let wn = format!("{p}.weight");
            let sn = format!("{p}.scales");
            let bn = format!("{p}.biases");
            let (lw, ls, lb) = (self.loc_of(&wn)?, self.loc_of(&sn)?, self.loc_of(&bn)?);
            total_w += lw.len;
            total_sb += ls.len + lb.len;
            ws.push(lw);
            sbs.push((ls, lb));
            self.consumed.insert(wn);
            self.consumed.insert(sn);
            self.consumed.insert(bn);
        }
        let w_off = self.alloc_slot(total_w);
        let mut cur_w = w_off;
        for lw in ws {
            self.push_copy(lw, cur_w);
            cur_w += lw.len;
        }
        let sb2_off = self.alloc_slot(total_sb);
        let mut cur_sb = sb2_off;
        for (ls, lb) in sbs {
            self.push_sb2(ls, lb, cur_sb);
            cur_sb += ls.len + lb.len;
        }
        Ok(Qwen4QuantOffsets {
            weight: w_off,
            scales: sb2_off,
            biases: sb2_off,
        })
    }

    fn pack_interleaved_gate_up(
        &mut self,
        gate_prefix: &str,
        up_prefix: &str,
        total_rows: usize,
        w_row_bytes: usize,
        groups_per_row: usize,
    ) -> Result<Qwen4QuantOffsets> {
        let gw = format!("{gate_prefix}.weight");
        let uw = format!("{up_prefix}.weight");
        let gs = format!("{gate_prefix}.scales");
        let gb = format!("{gate_prefix}.biases");
        let us = format!("{up_prefix}.scales");
        let ub = format!("{up_prefix}.biases");
        let (l_gw, l_uw) = (self.loc_of(&gw)?, self.loc_of(&uw)?);
        let (l_gs, l_gb) = (self.loc_of(&gs)?, self.loc_of(&gb)?);
        let (l_us, l_ub) = (self.loc_of(&us)?, self.loc_of(&ub)?);

        if l_gw.len != total_rows * w_row_bytes || l_uw.len != total_rows * w_row_bytes {
            anyhow::bail!(
                "unexpected gate/up weight byte size for '{gate_prefix}': got {}/{} expected {}",
                l_gw.len,
                l_uw.len,
                total_rows * w_row_bytes
            );
        }
        let sb_row_bytes = groups_per_row * 2;
        if l_gs.len != total_rows * sb_row_bytes || l_us.len != total_rows * sb_row_bytes {
            anyhow::bail!(
                "unexpected gate/up scales byte size for '{gate_prefix}': got {}/{} expected {}",
                l_gs.len,
                l_us.len,
                total_rows * sb_row_bytes
            );
        }

        let gu_w_off = self.alloc_slot(l_gw.len + l_uw.len);
        self.ops.push(Q3PackOp {
            kind: Q3_PACK_INTERLEAVE_ROWS,
            shard0: l_gw.shard_idx as u32,
            shard1: l_uw.shard_idx as u32,
            param0: total_rows as u32,
            param1: w_row_bytes as u32,
            src_off0: l_gw.src_start as u64,
            src_off1: l_uw.src_start as u64,
            dst_off: gu_w_off as u64,
            ..Default::default()
        });

        let gu_sb2_off = self.alloc_slot(l_gs.len + l_gb.len + l_us.len + l_ub.len);
        self.ops.push(Q3PackOp {
            kind: Q3_PACK_INTERLEAVE_ROWS_SB2,
            shard0: l_gs.shard_idx as u32,
            shard1: l_gb.shard_idx as u32,
            shard2: l_us.shard_idx as u32,
            shard3: l_ub.shard_idx as u32,
            param0: total_rows as u32,
            param1: groups_per_row as u32,
            src_off0: l_gs.src_start as u64,
            src_off1: l_gb.src_start as u64,
            src_off2: l_us.src_start as u64,
            src_off3: l_ub.src_start as u64,
            dst_off: gu_sb2_off as u64,
            ..Default::default()
        });

        for name in [gw, uw, gs, gb, us, ub] {
            self.consumed.insert(name);
        }
        Ok(Qwen4QuantOffsets {
            weight: gu_w_off,
            scales: gu_sb2_off,
            biases: gu_sb2_off,
        })
    }
}

fn plan_qwen4_weight_arena_from_locs(
    config: &Qwen4MoeConfig,
    locs: &HashMap<String, TensorSliceLoc>,
    skipped_non_arena_count: usize,
) -> Result<Qwen4ArenaPlan> {
    let mut b = Qwen4ArenaBuilder::new(locs);

    // 1. Global tensors: embed_tokens (separate weight/scales/biases), lm_head (+sb2), final_hc_mixer
    let embed_tokens = Qwen4QuantOffsets {
        weight: b.pack_raw("model.embed_tokens.weight")?,
        scales: b.pack_raw("model.embed_tokens.scales")?,
        biases: b.pack_raw("model.embed_tokens.biases")?,
    };
    let lm_head = b.pack_single_sb2("lm_head")?;
    let final_hc_mixer = Qwen4HyperConnOffsets {
        hc_norm: b.pack_raw("model.hyper_connection_mixer.hc_norm.weight")?,
        mix_down: b.pack_single_sb2("model.hyper_connection_mixer.input_mix_weight_down")?,
        mix_up: b.pack_single_sb2("model.hyper_connection_mixer.input_mix_weight_up")?,
    };

    // 2. PLE active projections (16 n-gram tables stay OUTSIDE WeightArena!)
    let ple_layer_idx = config
        .text_config
        .ple_zero_based_layer_indices()
        .first()
        .copied()
        .ok_or_else(|| anyhow!("Qwen4 config has empty ple_layer_ids"))?;
    let pp = format!("model.layers.{ple_layer_idx}.ple");
    let ple = Qwen4PleOffsets {
        kv_proj: b.pack_concat_sb2(&[format!("{pp}.key_proj"), format!("{pp}.value_proj")])?,
        norm_key: b.pack_raw(&format!("{pp}.norm_key.weight"))?,
        norm_query: b.pack_raw(&format!("{pp}.norm_query.weight"))?,
        norm_conv: b.pack_raw(&format!("{pp}.norm_conv.weight"))?,
        conv1d_weight: b.pack_raw(&format!("{pp}.conv1d.weight"))?,
    };

    // 3. Per-layer packing (40 layers: 30 linear + 10 full)
    let mut layers = Vec::with_capacity(QWEN4_NUM_LAYERS);
    let mut linear_idx = 0u32;
    let mut full_idx = 0u32;
    let w_row_bytes_2048 = 256usize * 4usize; // 2048 / 8 * 4 = 1024 B
    let groups_per_row_2048 = 32usize; // 2048 / 64

    for (l, &layer_type) in config.text_config.layer_types.iter().enumerate() {
        let p = format!("model.layers.{l}");
        let attn_hc = Qwen4HyperConnOffsets {
            hc_norm: b.pack_raw(&format!("{p}.attn_hyper_connection.hc_norm.weight"))?,
            mix_down: b.pack_single_sb2(&format!("{p}.attn_hyper_connection.input_mix_weight_down"))?,
            mix_up: b.pack_single_sb2(&format!("{p}.attn_hyper_connection.input_mix_weight_up"))?,
        };
        let mlp_hc = Qwen4HyperConnOffsets {
            hc_norm: b.pack_raw(&format!("{p}.mlp_hyper_connection.hc_norm.weight"))?,
            mix_down: b.pack_single_sb2(&format!("{p}.mlp_hyper_connection.input_mix_weight_down"))?,
            mix_up: b.pack_single_sb2(&format!("{p}.mlp_hyper_connection.input_mix_weight_up"))?,
        };

        let mut layer = Qwen4LayerOffsets {
            attn_hc,
            mlp_hc,
            ..Default::default()
        };

        match layer_type {
            Qwen4LayerType::LinearAttention => {
                layer.is_full_attn = 0;
                layer.full_or_linear_idx = linear_idx;
                linear_idx += 1;
                let lp = format!("{p}.linear_attn");
                layer.lin_in_proj_qkvzab = b.pack_concat_sb2(&[
                    format!("{lp}.in_proj_qkv"),
                    format!("{lp}.in_proj_z"),
                    format!("{lp}.in_proj_a"),
                    format!("{lp}.in_proj_b"),
                ])?;
                layer.lin_out_proj = b.pack_single_sb2(&format!("{lp}.out_proj"))?;
                layer.lin_conv1d_weight = b.pack_raw(&format!("{lp}.conv1d.weight"))?;
                layer.lin_a_log = b.pack_raw(&format!("{lp}.A_log"))?;
                layer.lin_dt_bias = b.pack_raw(&format!("{lp}.dt_bias"))?;
                layer.lin_norm_weight = b.pack_raw(&format!("{lp}.norm.weight"))?;
            }
            Qwen4LayerType::FullAttention => {
                layer.is_full_attn = 1;
                layer.full_or_linear_idx = full_idx;
                full_idx += 1;
                let sp = format!("{p}.self_attn");
                layer.full_qkv_idx_proj = b.pack_concat_sb2(&[
                    format!("{sp}.q_proj"),
                    format!("{sp}.k_proj"),
                    format!("{sp}.v_proj"),
                    format!("{sp}.indexer.index_qk_proj"),
                ])?;
                layer.full_o_proj = b.pack_single_sb2(&format!("{sp}.o_proj"))?;
                layer.full_q_norm = b.pack_raw(&format!("{sp}.q_norm.weight"))?;
                layer.full_k_norm = b.pack_raw(&format!("{sp}.k_norm.weight"))?;
                layer.full_idx_q_norm = b.pack_raw(&format!("{sp}.indexer.q_layernorm.weight"))?;
                layer.full_idx_k_norm = b.pack_raw(&format!("{sp}.indexer.k_layernorm.weight"))?;
            }
        }

        // MoE + shared expert
        let mp = format!("{p}.mlp");
        layer.router_gate_bf16 = b.pack_raw(&format!("{mp}.gate.weight"))?;
        layer.shared_expert_gate = b.pack_single_sb2(&format!("{mp}.shared_expert_gate"))?;
        layer.moe_gate_up_proj = b.pack_interleaved_gate_up(
            &format!("{mp}.switch_mlp.gate_proj"),
            &format!("{mp}.switch_mlp.up_proj"),
            QWEN4_NUM_EXPERTS * QWEN4_MOE_INTERMEDIATE_SIZE,
            w_row_bytes_2048,
            groups_per_row_2048,
        )?;
        layer.moe_down_proj = b.pack_single_sb2(&format!("{mp}.switch_mlp.down_proj"))?;
        layer.shared_gate_up_proj = b.pack_interleaved_gate_up(
            &format!("{mp}.shared_expert.gate_proj"),
            &format!("{mp}.shared_expert.up_proj"),
            QWEN4_SHARED_EXPERT_INTERMEDIATE_SIZE,
            w_row_bytes_2048,
            groups_per_row_2048,
        )?;
        layer.shared_down_proj = b.pack_single_sb2(&format!("{mp}.shared_expert.down_proj"))?;

        layers.push(layer);
    }

    // Sanity check: every active text tensor must be accounted for with zero leftovers.
    let unconsumed: Vec<&String> = locs.keys().filter(|k| !b.consumed.contains(*k)).collect();
    if !unconsumed.is_empty() {
        anyhow::bail!(
            "Qwen4 arena planner left {} active text tensors unpacked (e.g. '{}')",
            unconsumed.len(),
            unconsumed[0]
        );
    }

    let total_arena_bytes = (b.cursor + (TENSOR_ALIGN - 1)) & !(TENSOR_ALIGN - 1);
    Ok(Qwen4ArenaPlan {
        ops: b.ops,
        total_arena_bytes,
        active_tensor_count: b.consumed.len(),
        skipped_non_arena_count,
        offsets: Qwen4ModelOffsets {
            embed_tokens,
            final_hc_mixer,
            lm_head,
            ple_layer_idx: ple_layer_idx as u32,
            ple,
            layers,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use studio_model::QWEN4_PLE_NGRAM_PRIMES;

    fn add_loc(locs: &mut HashMap<String, TensorSliceLoc>, name: &str, bytes: usize) {
        locs.insert(
            name.to_string(),
            TensorSliceLoc {
                shard_idx: 0,
                src_start: 0,
                len: bytes,
            },
        );
    }

    fn add_q4_2d(locs: &mut HashMap<String, TensorSliceLoc>, prefix: &str, rows: usize, cols: usize) {
        add_loc(locs, &format!("{prefix}.weight"), rows * (cols / 8) * 4);
        add_loc(locs, &format!("{prefix}.scales"), rows * (cols / 64) * 2);
        add_loc(locs, &format!("{prefix}.biases"), rows * (cols / 64) * 2);
    }

    fn add_q4_3d(
        locs: &mut HashMap<String, TensorSliceLoc>,
        prefix: &str,
        experts: usize,
        rows: usize,
        cols: usize,
    ) {
        add_loc(locs, &format!("{prefix}.weight"), experts * rows * (cols / 8) * 4);
        add_loc(locs, &format!("{prefix}.scales"), experts * rows * (cols / 64) * 2);
        add_loc(locs, &format!("{prefix}.biases"), experts * rows * (cols / 64) * 2);
    }

    #[test]
    fn qwen4_arena_plan_excludes_ple_ngrams_and_vision_and_packs_18_39_gib() {
        let cfg_raw = r#"{
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "eos_token_id": [248046, 248044],
            "language_model_only": false,
            "model_type": "qwen4_moe",
            "quantization": { "group_size": 64, "bits": 4, "mode": "affine" },
            "text_config": {
                "eos_token_id": 248044,
                "hc_count": 4,
                "hc_lowrank": 256,
                "head_dim": 256,
                "heads_per_ngram": 8,
                "hidden_size": 2048,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "indexer_head_dim": 128,
                "indexer_kv_heads": 1,
                "indexer_n_heads": 4,
                "layer_types": [
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention"
                ],
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "mamba_ssm_dtype": "float32",
                "max_position_embeddings": 1048576,
                "model_type": "qwen4_moe_text",
                "moe_intermediate_size": 512,
                "ngram_size": 3,
                "ngram_vocab_size_base": 10000000,
                "num_attention_heads": 16,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "num_hidden_layers": 40,
                "num_key_value_heads": 2,
                "output_gate_type": "sigmoid",
                "partial_rotary_factor": 0.25,
                "ple_conv_kernel_size": 4,
                "ple_embed_dim": 2048,
                "ple_layer_ids": [2],
                "rms_norm_eps": 1e-06,
                "rope_parameters": {
                    "mrope_interleaved": true,
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000,
                    "rope_type": "default"
                },
                "shared_expert_intermediate_size": 512,
                "tie_word_embeddings": false,
                "vocab_size": 248320
            }
        }"#;
        let cfg = Qwen4MoeConfig::from_json_str(cfg_raw, Path::new("config.json")).unwrap();

        let mut all_locs: HashMap<String, TensorSliceLoc> = HashMap::new();
        add_q4_2d(&mut all_locs, "model.embed_tokens", 248_320, 2048);
        add_q4_2d(&mut all_locs, "lm_head", 248_320, 2048);
        add_loc(&mut all_locs, "model.hyper_connection_mixer.hc_norm.weight", 8192 * 2);
        add_q4_2d(&mut all_locs, "model.hyper_connection_mixer.input_mix_weight_down", 256, 8192);
        add_q4_2d(&mut all_locs, "model.hyper_connection_mixer.input_mix_weight_up", 8192, 256);

        for l in 0..40 {
            let p = format!("model.layers.{l}");
            for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
                let hp = format!("{p}.{hc}");
                add_loc(&mut all_locs, &format!("{hp}.hc_norm.weight"), 8192 * 2);
                add_q4_2d(&mut all_locs, &format!("{hp}.input_mix_weight_down"), 260, 8192);
                add_q4_2d(&mut all_locs, &format!("{hp}.input_mix_weight_up"), 8192, 256);
            }
            if (l + 1) % 4 == 0 {
                let sp = format!("{p}.self_attn");
                add_q4_2d(&mut all_locs, &format!("{sp}.q_proj"), 8192, 2048);
                add_q4_2d(&mut all_locs, &format!("{sp}.k_proj"), 512, 2048);
                add_q4_2d(&mut all_locs, &format!("{sp}.v_proj"), 512, 2048);
                add_q4_2d(&mut all_locs, &format!("{sp}.o_proj"), 2048, 4096);
                add_loc(&mut all_locs, &format!("{sp}.q_norm.weight"), 256 * 2);
                add_loc(&mut all_locs, &format!("{sp}.k_norm.weight"), 256 * 2);
                add_q4_2d(&mut all_locs, &format!("{sp}.indexer.index_qk_proj"), 640, 2048);
                add_loc(&mut all_locs, &format!("{sp}.indexer.q_layernorm.weight"), 128 * 2);
                add_loc(&mut all_locs, &format!("{sp}.indexer.k_layernorm.weight"), 128 * 2);
            } else {
                let lp = format!("{p}.linear_attn");
                add_loc(&mut all_locs, &format!("{lp}.A_log"), 32 * 2);
                add_loc(&mut all_locs, &format!("{lp}.dt_bias"), 32 * 2);
                add_loc(&mut all_locs, &format!("{lp}.conv1d.weight"), 8192 * 4 * 2);
                add_loc(&mut all_locs, &format!("{lp}.norm.weight"), 128 * 2);
                add_q4_2d(&mut all_locs, &format!("{lp}.in_proj_qkv"), 8192, 2048);
                add_q4_2d(&mut all_locs, &format!("{lp}.in_proj_z"), 4096, 2048);
                add_q4_2d(&mut all_locs, &format!("{lp}.in_proj_a"), 32, 2048);
                add_q4_2d(&mut all_locs, &format!("{lp}.in_proj_b"), 32, 2048);
                add_q4_2d(&mut all_locs, &format!("{lp}.out_proj"), 2048, 4096);
            }
            let mp = format!("{p}.mlp");
            add_loc(&mut all_locs, &format!("{mp}.gate.weight"), 256 * 2048 * 2);
            add_q4_2d(&mut all_locs, &format!("{mp}.shared_expert.gate_proj"), 512, 2048);
            add_q4_2d(&mut all_locs, &format!("{mp}.shared_expert.up_proj"), 512, 2048);
            add_q4_2d(&mut all_locs, &format!("{mp}.shared_expert.down_proj"), 2048, 512);
            add_q4_2d(&mut all_locs, &format!("{mp}.shared_expert_gate"), 1, 2048);
            add_q4_3d(&mut all_locs, &format!("{mp}.switch_mlp.gate_proj"), 256, 512, 2048);
            add_q4_3d(&mut all_locs, &format!("{mp}.switch_mlp.up_proj"), 256, 512, 2048);
            add_q4_3d(&mut all_locs, &format!("{mp}.switch_mlp.down_proj"), 256, 2048, 512);

            if l == 1 {
                let pp = format!("{p}.ple");
                add_q4_2d(&mut all_locs, &format!("{pp}.key_proj"), 8192, 2048);
                add_q4_2d(&mut all_locs, &format!("{pp}.value_proj"), 2048, 2048);
                add_loc(&mut all_locs, &format!("{pp}.norm_key.weight"), 8192 * 2);
                add_loc(&mut all_locs, &format!("{pp}.norm_query.weight"), 8192 * 2);
                add_loc(&mut all_locs, &format!("{pp}.norm_conv.weight"), 8192 * 2);
                add_loc(&mut all_locs, &format!("{pp}.conv1d.weight"), 8192 * 4 * 2);
                for (head, &prime) in QWEN4_PLE_NGRAM_PRIMES.iter().enumerate() {
                    add_q4_2d(
                        &mut all_locs,
                        &format!("{pp}.ple_embedding.ngram_embedding.{head}"),
                        prime,
                        128,
                    );
                }
            }
        }
        add_loc(&mut all_locs, "model.vision_tower.patch_embed.proj.weight", 1_000_000);

        let mut active_locs = HashMap::new();
        let mut skipped = 0usize;
        for (k, v) in all_locs {
            if is_qwen4_active_gpu_tensor(&k) {
                active_locs.insert(k, v);
            } else {
                skipped += 1;
            }
        }
        assert_eq!(skipped, 49); // 48 PLE n-gram tensors + 1 vision tensor

        let plan = plan_qwen4_weight_arena_from_locs(&cfg, &active_locs, skipped)
            .expect("Qwen4 arena planning should succeed");
        assert_eq!(plan.active_tensor_count, 2223);
        assert_eq!(plan.offsets.ple_layer_idx, 1);
        assert_eq!(plan.offsets.layers.len(), 40);
        // Raw active bytes = 19,741,269,248 (~18.3855 GiB); 256B alignment adds < 1 MiB.
        assert!(plan.total_arena_bytes >= 19_741_269_248);
        assert!(plan.total_arena_bytes < 19_741_269_248 + 1024 * 1024);

        // Verify zero destination overlap across all Q3PackOps in WeightArena.
        let mut spans: Vec<(u64, u64)> = plan
            .ops
            .iter()
            .map(|op| {
                let len = match op.kind {
                    Q3_PACK_COPY => op.len_or_count,
                    Q3_PACK_INTERLEAVE_SB2 => op.len_or_count * 4, // 2 bf16 per group = 4 B
                    Q3_PACK_INTERLEAVE_ROWS => (op.param0 as u64) * (op.param1 as u64) * 2,
                    Q3_PACK_INTERLEAVE_ROWS_SB2 => (op.param0 as u64) * (op.param1 as u64) * 8,
                    _ => unreachable!(),
                };
                (op.dst_off, op.dst_off + len)
            })
            .collect();
        spans.sort_by_key(|&(s, _)| s);
        for w in spans.windows(2) {
            assert!(
                w[0].1 <= w[1].0,
                "overlapping arena pack ops: {:?} vs {:?}",
                w[0],
                w[1]
            );
        }
    }
}
