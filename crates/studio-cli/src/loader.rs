use anyhow::{Context, Result, anyhow};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;
use studio_metal::qwen3::{
    Q3_NUM_LAYERS, Q3LayerAddrs, Q3ModelAddrs, Q3QuantTensorAddrs, Qwen3Metal4Engine, WeightArena,
};
use studio_model::Qwen3MappedCheckpoint;

const TENSOR_ALIGN: usize = 256;

#[derive(Clone, Copy)]
struct TensorSliceLoc {
    shard_idx: usize,
    src_start: usize,
    len: usize,
}

enum PackJob {
    RawCopy {
        src: TensorSliceLoc,
        dst_offset: usize,
    },
    /// Interleave (scales[N], biases[N]) bf16 -> packed bfloat2[N] (4 bytes/elem)
    InterleaveSb2 {
        scales: TensorSliceLoc,
        biases: TensorSliceLoc,
        dst_offset: usize,
    },
    /// Contiguous Q+K+V weights [4096+512+512, 256 u32]
    Concat3 {
        a: TensorSliceLoc,
        b: TensorSliceLoc,
        c: TensorSliceLoc,
        dst_offset: usize,
    },
    /// Contiguous Q+K+V interleaved (scale, bias) bfloat2 [5120, 32]
    Concat3Sb2 {
        sa: TensorSliceLoc,
        ba: TensorSliceLoc,
        sb: TensorSliceLoc,
        bb: TensorSliceLoc,
        sc: TensorSliceLoc,
        bc: TensorSliceLoc,
        dst_offset: usize,
    },
    /// Interleave MoE gate_proj and up_proj row-by-row: [128*768, 2, row_bytes]
    InterleaveRows {
        gate: TensorSliceLoc,
        up: TensorSliceLoc,
        num_rows: usize,
        row_bytes: usize,
        dst_offset: usize,
    },
    /// Interleave MoE gate_proj and up_proj (scale, bias) row-by-row as bfloat2: [128*768, 2, 32]
    InterleaveRowsSb2 {
        gate_s: TensorSliceLoc,
        gate_b: TensorSliceLoc,
        up_s: TensorSliceLoc,
        up_b: TensorSliceLoc,
        num_rows: usize,
        groups_per_row: usize,
        dst_offset: usize,
    },
    /// Interleave pairs of consecutive rows of MoE down_proj into uint2: [128*1024, 96] uint2
    InterleavePairColsU32 {
        src: TensorSliceLoc,
        num_pairs: usize,
        cols_u32: usize,
        dst_offset: usize,
    },
    /// Interleave pairs of consecutive rows of (scales, biases) into bfloat4(s0,b0,s1,b1): [128*1024, 12] bfloat4
    InterleavePairSb4 {
        scales: TensorSliceLoc,
        biases: TensorSliceLoc,
        num_pairs: usize,
        groups_per_row: usize,
        dst_offset: usize,
    },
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

#[inline]
unsafe fn interleave_bf16_pair(s_ptr: *const u16, b_ptr: *const u16, dst_u16: *mut u16, count: usize) {
    for i in 0..count {
        unsafe {
            *dst_u16.add(i * 2) = *s_ptr.add(i);
            *dst_u16.add(i * 2 + 1) = *b_ptr.add(i);
        }
    }
}

pub fn load_qwen3_engine(
    repo_root: &Path,
    max_seq_len: u32,
) -> Result<(Qwen3Metal4Engine, LoadTimings)> {
    let t_total = Instant::now();
    let ckpt = Qwen3MappedCheckpoint::open_from_repo_root(repo_root)
        .context("failed to open Qwen3 checkpoint")?;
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

    // 2. Plan 256-byte-aligned unified WeightArena with fused hardware-optimal layouts:
    //    - Contiguous QKV ([5120, 256] u32 + [5120, 32] bfloat2 sb2)
    //    - Interleaved MoE Gate+Up ([128*768, 2, 256] u32 + [128*768, 2, 32] bfloat2 sb2)
    //    Zero extra bytes vs raw checkpoint!
    let mut jobs: Vec<PackJob> = Vec::with_capacity(1400);
    let mut offsets: HashMap<String, usize> = HashMap::with_capacity(1400);
    let mut consumed: HashSet<String> = HashSet::with_capacity(700);
    let mut cursor: usize = 0;

    let mut alloc_slot = |len: usize| -> usize {
        let aligned = (cursor + (TENSOR_ALIGN - 1)) & !(TENSOR_ALIGN - 1);
        cursor = aligned + len;
        aligned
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
        jobs.push(PackJob::Concat3 {
            a: l_qw,
            b: l_kw,
            c: l_vw,
            dst_offset: qkv_w_off,
        });
        offsets.insert(format!("{p}.self_attn.qkv_packed.weight"), qkv_w_off);

        let qkv_sb2_len = l_qs.len + l_qb.len + l_ks.len + l_kb.len + l_vs.len + l_vb.len;
        let qkv_sb2_off = alloc_slot(qkv_sb2_len);
        jobs.push(PackJob::Concat3Sb2 {
            sa: l_qs,
            ba: l_qb,
            sb: l_ks,
            bb: l_kb,
            sc: l_vs,
            bc: l_vb,
            dst_offset: qkv_sb2_off,
        });
        offsets.insert(format!("{p}.self_attn.qkv_packed.sb2"), qkv_sb2_off);

        for name in [qw, kw, vw, qs, qb, ks, kb, vs, vb] {
            consumed.insert(name);
        }

        // 2b. Interleaved MoE Gate+Up weights & bfloat2 (scale, bias)
        //     Split across 8 chunks of 16 experts each for balanced 12-core parallel packing!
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
        let chunks = 8usize;
        let rows_per_chunk = total_rows / chunks;
        for c in 0..chunks {
            let r_off_bytes = c * rows_per_chunk * w_row_bytes;
            let len_chunk = rows_per_chunk * w_row_bytes;
            jobs.push(PackJob::InterleaveRows {
                gate: TensorSliceLoc {
                    shard_idx: l_gw.shard_idx,
                    src_start: l_gw.src_start + r_off_bytes,
                    len: len_chunk,
                },
                up: TensorSliceLoc {
                    shard_idx: l_uw.shard_idx,
                    src_start: l_uw.src_start + r_off_bytes,
                    len: len_chunk,
                },
                num_rows: rows_per_chunk,
                row_bytes: w_row_bytes,
                dst_offset: gu_w_off + r_off_bytes * 2,
            });
        }
        offsets.insert(format!("{p}.mlp.switch_mlp.gate_up_packed.weight"), gu_w_off);

        let gu_sb2_off = alloc_slot(l_gs.len + l_gb.len + l_us.len + l_ub.len);
        let groups_per_row = 32usize;
        let sb_row_bytes = groups_per_row * 2usize; // 64 bytes per row of bf16
        assert_eq!(l_gs.len, total_rows * sb_row_bytes);
        jobs.push(PackJob::InterleaveRowsSb2 {
            gate_s: l_gs,
            gate_b: l_gb,
            up_s: l_us,
            up_b: l_ub,
            num_rows: total_rows,
            groups_per_row,
            dst_offset: gu_sb2_off,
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
        jobs.push(PackJob::InterleaveSb2 {
            scales: l_os,
            biases: l_ob,
            dst_offset: o_sb2_off,
        });
        offsets.insert(format!("{p}.self_attn.o_proj.sb2"), o_sb2_off);
        consumed.insert(os);
        consumed.insert(ob);

        // 2d. 2-row interleaved uint2 + bfloat4(s0,b0,s1,b1) for MoE down_proj!
        //     Split across 4 chunks of 32 experts for fast 12-core parallel packing.
        let dw = format!("{p}.mlp.switch_mlp.down_proj.weight");
        let ds = format!("{p}.mlp.switch_mlp.down_proj.scales");
        let db = format!("{p}.mlp.switch_mlp.down_proj.biases");
        let (l_dw, l_ds, l_db) = (loc_of(&dw)?, loc_of(&ds)?, loc_of(&db)?);
        let d_pairs = 128usize * 1024usize;
        let d_cols_u32 = 96usize;
        assert_eq!(l_dw.len, d_pairs * 2 * d_cols_u32 * 4);
        let dw_off = alloc_slot(l_dw.len);
        let d_chunks = 4usize;
        let pairs_per_chunk = d_pairs / d_chunks;
        for c in 0..d_chunks {
            let byte_off = c * pairs_per_chunk * 2 * d_cols_u32 * 4;
            let byte_len = pairs_per_chunk * 2 * d_cols_u32 * 4;
            jobs.push(PackJob::InterleavePairColsU32 {
                src: TensorSliceLoc {
                    shard_idx: l_dw.shard_idx,
                    src_start: l_dw.src_start + byte_off,
                    len: byte_len,
                },
                num_pairs: pairs_per_chunk,
                cols_u32: d_cols_u32,
                dst_offset: dw_off + byte_off,
            });
        }
        offsets.insert(format!("{p}.mlp.switch_mlp.down_packed.weight"), dw_off);

        let d_groups = 12usize;
        assert_eq!(l_ds.len, d_pairs * 2 * d_groups * 2);
        let d_sb4_off = alloc_slot(l_ds.len + l_db.len);
        jobs.push(PackJob::InterleavePairSb4 {
            scales: l_ds,
            biases: l_db,
            num_pairs: d_pairs,
            groups_per_row: d_groups,
            dst_offset: d_sb4_off,
        });
        offsets.insert(format!("{p}.mlp.switch_mlp.down_packed.sb4"), d_sb4_off);
        for name in [dw, ds, db] {
            consumed.insert(name);
        }
    }

    // Copy all remaining tensors raw with 256-byte alignment
    for (name, &loc) in &locs {
        if consumed.contains(name) {
            continue;
        }
        let off = alloc_slot(loc.len);
        jobs.push(PackJob::RawCopy {
            src: loc,
            dst_offset: off,
        });
        offsets.insert(name.clone(), off);
    }
    let total_bytes = (cursor + (TENSOR_ALIGN - 1)) & !(TENSOR_ALIGN - 1);

    // 3. Allocate ONE single unified Metal 4 weight buffer (~16.00 GiB).
    let t_alloc = Instant::now();
    let arena = WeightArena::alloc(total_bytes).context("failed to allocate Metal weight arena")?;
    let arena_alloc_ms = t_alloc.elapsed().as_secs_f64() * 1000.0;

    // 4. Parallel pack from mmap'd shards into 256-byte-aligned unified memory across 12 P-cores.
    let t_pack = Instant::now();
    let dst_base = arena.host_ptr() as usize;
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let num_threads = 12usize.min(jobs.len().max(1));

    std::thread::scope(|s| {
        for _ in 0..num_threads {
            let shards = &ckpt.shards;
            let jobs_ref = &jobs;
            let counter = &next_idx;
            s.spawn(move || {
                loop {
                    let idx = counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= jobs_ref.len() {
                        break;
                    }
                    let slice_of = |loc: TensorSliceLoc| -> &[u8] {
                        &shards[loc.shard_idx].mmap[loc.src_start..loc.src_start + loc.len]
                    };
                    match jobs_ref[idx] {
                        PackJob::RawCopy { src, dst_offset } => {
                            let s = slice_of(src);
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    s.as_ptr(),
                                    (dst_base + dst_offset) as *mut u8,
                                    s.len(),
                                );
                            }
                        }
                        PackJob::InterleaveSb2 {
                            scales,
                            biases,
                            dst_offset,
                        } => {
                            let ss = slice_of(scales);
                            let bs = slice_of(biases);
                            let count = ss.len() / 2;
                            unsafe {
                                interleave_bf16_pair(
                                    ss.as_ptr() as *const u16,
                                    bs.as_ptr() as *const u16,
                                    (dst_base + dst_offset) as *mut u16,
                                    count,
                                );
                            }
                        }
                        PackJob::Concat3 {
                            a,
                            b,
                            c,
                            dst_offset,
                        } => {
                            let sa = slice_of(a);
                            let sb = slice_of(b);
                            let sc = slice_of(c);
                            unsafe {
                                let dst = (dst_base + dst_offset) as *mut u8;
                                std::ptr::copy_nonoverlapping(sa.as_ptr(), dst, sa.len());
                                std::ptr::copy_nonoverlapping(
                                    sb.as_ptr(),
                                    dst.add(sa.len()),
                                    sb.len(),
                                );
                                std::ptr::copy_nonoverlapping(
                                    sc.as_ptr(),
                                    dst.add(sa.len() + sb.len()),
                                    sc.len(),
                                );
                            }
                        }
                        PackJob::Concat3Sb2 {
                            sa,
                            ba,
                            sb,
                            bb,
                            sc,
                            bc,
                            dst_offset,
                        } => {
                            let (psa, pba) = (slice_of(sa), slice_of(ba));
                            let (psb, pbb) = (slice_of(sb), slice_of(bb));
                            let (psc, pbc) = (slice_of(sc), slice_of(bc));
                            let ca = psa.len() / 2;
                            let cb = psb.len() / 2;
                            let cc = psc.len() / 2;
                            unsafe {
                                let dst = (dst_base + dst_offset) as *mut u16;
                                interleave_bf16_pair(
                                    psa.as_ptr() as *const u16,
                                    pba.as_ptr() as *const u16,
                                    dst,
                                    ca,
                                );
                                interleave_bf16_pair(
                                    psb.as_ptr() as *const u16,
                                    pbb.as_ptr() as *const u16,
                                    dst.add(ca * 2),
                                    cb,
                                );
                                interleave_bf16_pair(
                                    psc.as_ptr() as *const u16,
                                    pbc.as_ptr() as *const u16,
                                    dst.add((ca + cb) * 2),
                                    cc,
                                );
                            }
                        }
                        PackJob::InterleaveRows {
                            gate,
                            up,
                            num_rows,
                            row_bytes,
                            dst_offset,
                        } => {
                            let gs = slice_of(gate);
                            let us = slice_of(up);
                            unsafe {
                                let dst = (dst_base + dst_offset) as *mut u8;
                                for r in 0..num_rows {
                                    let src_off = r * row_bytes;
                                    let dst_off = r * row_bytes * 2;
                                    std::ptr::copy_nonoverlapping(
                                        gs.as_ptr().add(src_off),
                                        dst.add(dst_off),
                                        row_bytes,
                                    );
                                    std::ptr::copy_nonoverlapping(
                                        us.as_ptr().add(src_off),
                                        dst.add(dst_off + row_bytes),
                                        row_bytes,
                                    );
                                }
                            }
                        }
                        PackJob::InterleaveRowsSb2 {
                            gate_s,
                            gate_b,
                            up_s,
                            up_b,
                            num_rows,
                            groups_per_row,
                            dst_offset,
                        } => {
                            let (gs, gb) = (slice_of(gate_s), slice_of(gate_b));
                            let (us, ub) = (slice_of(up_s), slice_of(up_b));
                            unsafe {
                                let gs_u16 = gs.as_ptr() as *const u16;
                                let gb_u16 = gb.as_ptr() as *const u16;
                                let us_u16 = us.as_ptr() as *const u16;
                                let ub_u16 = ub.as_ptr() as *const u16;
                                let dst = (dst_base + dst_offset) as *mut u16;
                                for r in 0..num_rows {
                                    let src_g = r * groups_per_row;
                                    let dst_row = r * groups_per_row * 4;
                                    interleave_bf16_pair(
                                        gs_u16.add(src_g),
                                        gb_u16.add(src_g),
                                        dst.add(dst_row),
                                        groups_per_row,
                                    );
                                    interleave_bf16_pair(
                                        us_u16.add(src_g),
                                        ub_u16.add(src_g),
                                        dst.add(dst_row + groups_per_row * 2),
                                        groups_per_row,
                                    );
                                }
                            }
                        }
                        PackJob::InterleavePairColsU32 {
                            src,
                            num_pairs,
                            cols_u32,
                            dst_offset,
                        } => {
                            let s = slice_of(src);
                            unsafe {
                                let src_u32 = s.as_ptr() as *const u32;
                                let dst_u32 = (dst_base + dst_offset) as *mut u32;
                                for p in 0..num_pairs {
                                    let r0 = src_u32.add((p * 2) * cols_u32);
                                    let r1 = src_u32.add((p * 2 + 1) * cols_u32);
                                    let out = dst_u32.add(p * cols_u32 * 2);
                                    for c in 0..cols_u32 {
                                        *out.add(c * 2) = *r0.add(c);
                                        *out.add(c * 2 + 1) = *r1.add(c);
                                    }
                                }
                            }
                        }
                        PackJob::InterleavePairSb4 {
                            scales,
                            biases,
                            num_pairs,
                            groups_per_row,
                            dst_offset,
                        } => {
                            let (ss, bs) = (slice_of(scales), slice_of(biases));
                            unsafe {
                                let s_u16 = ss.as_ptr() as *const u16;
                                let b_u16 = bs.as_ptr() as *const u16;
                                let dst = (dst_base + dst_offset) as *mut u16;
                                for p in 0..num_pairs {
                                    let s0 = s_u16.add((p * 2) * groups_per_row);
                                    let b0 = b_u16.add((p * 2) * groups_per_row);
                                    let s1 = s_u16.add((p * 2 + 1) * groups_per_row);
                                    let b1 = b_u16.add((p * 2 + 1) * groups_per_row);
                                    let out = dst.add(p * groups_per_row * 4);
                                    for g in 0..groups_per_row {
                                        *out.add(g * 4 + 0) = *s0.add(g);
                                        *out.add(g * 4 + 1) = *b0.add(g);
                                        *out.add(g * 4 + 2) = *s1.add(g);
                                        *out.add(g * 4 + 3) = *b1.add(g);
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    let parallel_pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;

    // 5. Resolve GPU addresses for every tensor in Q3ModelAddrs.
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
        let qkv_w = addr_of(&format!("{p}.self_attn.qkv_packed.weight"))?;
        let qkv_sb2 = addr_of(&format!("{p}.self_attn.qkv_packed.sb2"))?;
        let gu_w = addr_of(&format!("{p}.mlp.switch_mlp.gate_up_packed.weight"))?;
        let gu_sb2 = addr_of(&format!("{p}.mlp.switch_mlp.gate_up_packed.sb2"))?;
        let o_w = addr_of(&format!("{p}.self_attn.o_proj.weight"))?;
        let o_sb2 = addr_of(&format!("{p}.self_attn.o_proj.sb2"))?;
        let dn_w = addr_of(&format!("{p}.mlp.switch_mlp.down_packed.weight"))?;
        let dn_sb4 = addr_of(&format!("{p}.mlp.switch_mlp.down_packed.sb4"))?;

        addrs.layers[l] = Q3LayerAddrs {
            input_layernorm: addr_of(&format!("{p}.input_layernorm.weight"))?,
            // q_proj stores the fused contiguous [5120, 2048] QKV weights + interleaved sb2!
            q_proj: Q3QuantTensorAddrs {
                weight: qkv_w,
                scales: qkv_sb2,
                biases: qkv_sb2,
            },
            k_proj: Q3QuantTensorAddrs::default(),
            v_proj: Q3QuantTensorAddrs::default(),
            // o_proj stores weights + interleaved bfloat2 (scale, bias) in scales!
            o_proj: Q3QuantTensorAddrs {
                weight: o_w,
                scales: o_sb2,
                biases: o_sb2,
            },
            q_norm: addr_of(&format!("{p}.self_attn.q_norm.weight"))?,
            k_norm: addr_of(&format!("{p}.self_attn.k_norm.weight"))?,
            post_attention_layernorm: addr_of(&format!("{p}.post_attention_layernorm.weight"))?,
            router_gate: quant_of(&format!("{p}.mlp.gate"))?,
            // moe_gate_proj stores interleaved [128, 768, 2, 2048] Gate+Up weights + sb2!
            moe_gate_proj: Q3QuantTensorAddrs {
                weight: gu_w,
                scales: gu_sb2,
                biases: gu_sb2,
            },
            moe_up_proj: Q3QuantTensorAddrs::default(),
            // moe_down_proj stores 2-row interleaved uint2 weights + bfloat4(s0,b0,s1,b1) in scales!
            moe_down_proj: Q3QuantTensorAddrs {
                weight: dn_w,
                scales: dn_sb4,
                biases: dn_sb4,
            },
        };
    }

    // 6. Initialize Metal 4 engine (KV cache, residency set, precompiled PSOs).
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
