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
use studio_metal::{Metal4Error, require_working_set_fit};
use studio_model::{Qwen3DenseMappedCheckpoint, Qwen3MappedCheckpoint};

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
    let t_total = Instant::now();
    let ckpt = Qwen3MappedCheckpoint::open_from_repo_root(repo_root)
        .context("failed to open Qwen3 checkpoint")?;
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
