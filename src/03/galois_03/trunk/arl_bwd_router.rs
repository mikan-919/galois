//! Axis 4 (`ARL`): Uncensored multi-horizon reducible-loss (`\Delta^\star_r`) router oracle backward (CPU & GPU).

use super::*;

impl Galois03WordTrunk {
    /// Computes non-monotonic horizon-minimum reducible BPB targets
    /// `\Delta^\star_{r, w} = max(0, \ell^{(r-1)}_w - min_{k >= r} \ell^{(k)}_w)`
    /// and accumulates Smooth-L1 gradients into the ARL Router parameters (`stop_grad` from trunk).
    pub fn backward_router_oracle(
        &mut self,
        word_bpb_per_loop: &[Vec<f32>],
        beta_route: f32,
        tp: &Galois03ArlLoopTape,
        tb: &TreeBatch,
        accumulate_grad: bool,
    ) -> f64 {
        let ArlLoopTapes::Dual(ref dt_list) = tp.loop_tapes else {
            return 0.0;
        };
        let r_active = dt_list.len().min(word_bpb_per_loop.len());
        if r_active <= 1 || tb.total_words == 0 || beta_route <= 0.0 {
            return 0.0;
        }
        let bsz = tb.batch_size;
        let w_max = tp.w_max;
        let n_pad = bsz * w_max;
        let n_route_loops = r_active - 1;
        let loss_scale = beta_route / ((tb.total_words * n_route_loops) as f32);

        let mut total_route_loss = 0.0f64;
        let mut dummy_wz = if accumulate_grad {
            Buf::uninit(1)
        } else {
            Buf::zeros(self.w_route_z.g.len())
        };
        let mut dummy_wg = if accumulate_grad {
            Buf::uninit(1)
        } else {
            Buf::zeros(self.w_route_gap.g.len())
        };
        let mut dummy_sg = if accumulate_grad {
            Buf::uninit(1)
        } else {
            Buf::zeros(self.scale_route_gap.g.len())
        };
        let mut dummy_br = if accumulate_grad {
            Buf::uninit(1)
        } else {
            Buf::zeros(self.bias_route.g.len())
        };

        for r in 1..r_active {
            let lt = &dt_list[r];
            let (Some(ref rq), Some(ref rdh)) = (&lt.router_q, &lt.router_delta_hat) else {
                continue;
            };

            let mut tgt_pad = vec![0.0f32; n_pad];
            for b in 0..bsz {
                let w_off = tb.seq_word_offs[b] as usize;
                let w_len = (tb.seq_word_offs[b + 1] - tb.seq_word_offs[b]) as usize;
                for t in 0..w_len {
                    let w_idx = w_off + t;
                    let prev_bpb = word_bpb_per_loop[r - 1][w_idx];
                    let mut future_min = word_bpb_per_loop[r][w_idx];
                    for k in (r + 1)..r_active {
                        future_min = future_min.min(word_bpb_per_loop[k][w_idx]);
                    }
                    tgt_pad[b * w_max + t] = (prev_bpb - future_min).max(0.0);
                }
            }
            let tgt_buf = Buf::from_slice(&tgt_pad);

            let (dwz, dwg, dsg, dbr) = if accumulate_grad {
                (
                    &mut self.w_route_z.g,
                    &mut self.w_route_gap.g,
                    &mut self.scale_route_gap.g,
                    &mut self.bias_route.g,
                )
            } else {
                (&mut dummy_wz, &mut dummy_wg, &mut dummy_sg, &mut dummy_br)
            };

            total_route_loss += arl_ffi::router_loss_bwd(
                &lt.z_prev,
                &lt.y_prev,
                rq,
                rdh,
                &tgt_buf,
                &tp.d_seq_word_offs,
                r,
                loss_scale,
                dwz,
                dwg,
                dsg,
                dbr,
                bsz,
                w_max,
                self.d3,
            );
        }
        total_route_loss
    }

    /// Zero-Sync GPU variant of `backward_router_oracle`: consumes device-resident per-word BPB
    /// buffers directly on GPU without `.to_vec()` D2H or `Buf::from_slice` H2D round-trips.
    pub fn backward_router_oracle_gpu(
        &mut self,
        wbpb_devs: &[Buf],
        beta_route: f32,
        tp: &Galois03ArlLoopTape,
        tb: &TreeBatch,
        accumulate_grad: bool,
        read_loss: bool,
    ) -> f64 {
        let ArlLoopTapes::Dual(ref dt_list) = tp.loop_tapes else {
            return 0.0;
        };
        let r_active = dt_list.len().min(wbpb_devs.len());
        if r_active <= 1 || tb.total_words == 0 || beta_route <= 0.0 {
            return 0.0;
        }
        let bsz = tb.batch_size;
        let w_max = tp.w_max;
        let n_route_loops = r_active - 1;
        let loss_scale = beta_route / ((tb.total_words * n_route_loops) as f32);

        let mut total_route_loss = 0.0f64;
        let mut dummy_wz = if accumulate_grad {
            Buf::uninit(1)
        } else {
            Buf::zeros(self.w_route_z.g.len())
        };
        let mut dummy_wg = if accumulate_grad {
            Buf::uninit(1)
        } else {
            Buf::zeros(self.w_route_gap.g.len())
        };
        let mut dummy_sg = if accumulate_grad {
            Buf::uninit(1)
        } else {
            Buf::zeros(self.scale_route_gap.g.len())
        };
        let mut dummy_br = if accumulate_grad {
            Buf::uninit(1)
        } else {
            Buf::zeros(self.bias_route.g.len())
        };

        for r in 1..r_active {
            let lt = &dt_list[r];
            let (Some(ref rq), Some(ref rdh)) = (&lt.router_q, &lt.router_delta_hat) else {
                continue;
            };
            let tgt_buf = arl_ffi::build_oracle_target_pad_gpu(
                &wbpb_devs[..r_active],
                r,
                &tp.d_seq_word_offs,
                bsz,
                w_max,
            );
            let (dwz, dwg, dsg, dbr) = if accumulate_grad {
                (
                    &mut self.w_route_z.g,
                    &mut self.w_route_gap.g,
                    &mut self.scale_route_gap.g,
                    &mut self.bias_route.g,
                )
            } else {
                (&mut dummy_wz, &mut dummy_wg, &mut dummy_sg, &mut dummy_br)
            };
            total_route_loss += arl_ffi::router_loss_bwd_ex(
                &lt.z_prev,
                &lt.y_prev,
                rq,
                rdh,
                &tgt_buf,
                &tp.d_seq_word_offs,
                r,
                loss_scale,
                read_loss,
                dwz,
                dwg,
                dsg,
                dbr,
                bsz,
                w_max,
                self.d3,
            );
        }
        total_route_loss
    }
}
