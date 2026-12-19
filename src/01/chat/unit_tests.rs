#[allow(unused_imports)]
use super::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_babelea_span_to_1m_prose_and_swarm_seat_injection() {
        let md_block = "[my-obsidian/Projects/schorl/progress.md]\n## 2026-12-14 時点（v0.2.0 Second Brain Pulse）\n- **概要**: [[Projects/localscale/progress|Localscale]] と非干渉の超軽量 Web Vault サーバー（`1.8 MB`）\n- **実測メモリ**: 起動時 `2.75 MiB` で高速動作";
        let prose =
            babelea_span_to_1m_prose("W1: my-obsidian/Projects/schorl/progress.md", md_block)
                .unwrap();
        assert!(!prose.contains("[["));
        assert!(!prose.contains('`'));
        assert!(prose.contains("Localscale"));
        assert!(prose.contains("2.75 MiB"));

        let code_block = "[src/babelea/session_mmu.rs :: struct SessionMmu]\n/// Stateful Context MMU.\npub struct SessionMmu {\n    pub turn_index: u32,\n    pub last_prefix_text: String,\n}";
        let cprose = babelea_span_to_1m_prose(
            "W1: src/babelea/session_mmu.rs :: struct SessionMmu",
            code_block,
        )
        .unwrap();
        assert!(cprose.contains("struct SessionMmu"));
        assert!(cprose.contains("turn_index"));

        let dir = std::env::temp_dir().join(format!("galois_wf_bab_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cache = dir.join("wf.gidx");
        fs::write(
            dir.join("schorl.md"),
            "# Schorl Notes\n\n## Architecture\nSchorlは外部依存ゼロの軽量Web Vaultサーバーで実測メモリは2.75 MiBです。\n",
        )
        .unwrap();

        let (idx, _) = MappedSpanIndex::open_or_sync(&[dir.clone()], &cache, 1600).unwrap();
        let mut mmu = SessionMmu::new();
        let cfg = MmuConfig {
            budget_tokens: 1024,
            min_top_score: 1.5,
            ..MmuConfig::default()
        };
        let out = mmu.execute_turn(&idx, "Schorlの実測メモリは？", &[], &[], &cfg);
        assert!(!out.passthrough);
        let groups = build_babelea_seat_groups(&out, false);
        assert_eq!(groups.len(), 1);

        let kb = LocalWaterfallKb {
            entries: Vec::new(),
            postings: HashMap::new(),
            avg_dl: 1.0,
        };
        let res = run_waterfall_swarm_core(
            &kb,
            "Schorlの実測メモリは？",
            &[],
            "",
            &groups,
            4,
            0.0,
            0.0,
            64,
            |batches, _, _, _, _, _| {
                assert_eq!(batches.len(), 4);
                let seat1 = String::from_utf8_lossy(&batches[0][1]);
                assert!(seat1.contains("2.75 MiB"), "Seat 1 got: {seat1}");
                batches
                    .iter()
                    .map(|_| {
                        (
                            "Schorlの実測メモリは2.75 MiBです。".to_string(),
                            true,
                            true,
                            2.0,
                            -0.5,
                        )
                    })
                    .collect()
            },
        );
        assert!(res.reply.contains("2.75 MiB"));
        assert!(res
            .seat_previews
            .iter()
            .any(|s| s.contains("Babelea MMU #1")));

        // Verify `< 50 µs` post-decode Swarm clone reranking: if Clone #1 hallucinates `9.99 MiB`
        // while Clone #2 faithfully cites `2.75 MiB`, Clone #2 is promoted automatically!
        let ev = collect_babelea_evidence_for_verifier(&idx, &out);
        let clones = vec![
            (1, 3.5, "Schorlの実測メモリは9.99 MiBです。".to_string()),
            (2, 3.1, "Schorlの実測メモリは2.75 MiBです。".to_string()),
        ];
        let (promoted_id, promoted_txt, ver_ok, viols, _) =
            verify_and_rerank_swarm_output(1, &clones[0].2, &clones, &ev);
        assert_eq!(promoted_id, 2);
        assert!(ver_ok);
        assert_eq!(viols, 0);
        assert!(promoted_txt.contains("2.75 MiB"));

        let _ = fs::remove_dir_all(&dir);
    }
}
