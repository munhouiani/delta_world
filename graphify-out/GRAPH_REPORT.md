# Graph Report - delta_world_clean  (2026-11-06)

## Corpus Check
- 125 files · ~61,343 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 8 file(s) not represented in the graph (top: (none) 6, .example 1, .lock 1)

## Summary
- 1463 nodes · 3422 edges · 86 communities (72 shown, 14 thin omitted)
- Extraction: 86% EXTRACTED · 14% INFERRED · 0% AMBIGUOUS · INFERRED: 489 edges (avg confidence: 0.91)
- Token cost: 105,336 input · 0 output

## Community Hubs (Navigation)
- Backend and Family Contract Tests
- Databricks Fidelity Comparison
- Spark Simulator Server
- Observation Rendering and Goldens
- Backend Protocol and Task Checks
- Reference Policies
- GRPO Training Entrypoint
- Training Recipes
- Path Guard and Cells
- Capped Statement Execution
- Evaluation Statistics
- Generator Base and Families A, C
- Family B MERGE and Version Drift
- DeltaWorldEnv RL Adapter
- Local Backend and Sandbox Tests
- Episode HTTP Service
- Taskset and Toolset Surface
- ECHO Loss Tests
- Modal Images and Common
- ECHO Loss and Worker Hook
- Typed Config Schema
- RL Training Config
- Statement Execution and Names
- SFT Config
- Splits and Generator Protocol
- Modal Service and vLLM Server
- Fidelity Capture and Actions
- Contained Kernel Sandbox
- Config Parsing and Overrides
- Eval Harness and Scoring
- Verifiers Task State
- Pipeline Runner
- Teacher Modal App
- Dataset and Evaluate Apps
- Family A Time Travel
- RL Env and Tool Tests
- Simulator and Sandbox Config
- Verifier Timeouts and Golden Tests
- Observation CE Evaluation
- Teacher Traces and Tool Dispatch
- Serverless Shim and Names
- Cell Kernel Handle
- Nemotron Tool Parsing
- Taskset End-to-End Tests
- Token Roles and Masks
- Episode Service Config
- MCP Toolset
- Split Script and SFT Dataset
- Hugging Face Config
- vLLM Config
- Hugging Face Cards
- Model Config and S0
- Sampling and Obs CE Config
- Project Overview
- Policy Protocol and Calibration
- Teacher Config
- Observation CE Modal App
- Paired Run Comparison
- ECHO Driver Patches
- Family E Data Quality
- Family E Tests
- Evaluation Config
- Modal Secrets
- Ray Token ID Patch Tests
- Pipeline Tests
- Modal Config
- Split Manifest Tests
- Hugging Face Publishing
- Config Loading Tests
- RL Arms Config
- GGUF Config
- Container Test App
- GGUF Modal App
- Token Layout and Decoding
- Teacher Family Quotas
- Verifier Contract
- Tracking Config
- Observation CE Bootstrap
- Step Budget Tests
- Simulator Spread Tests

## God Nodes (most connected - your core abstractions)
1. `Backend` - 80 edges
2. `EpisodeHandle` - 78 edges
3. `TaskInstance` - 54 edges
4. `load()` - 45 edges
5. `ExecResult` - 35 edges
6. `LocalBackend` - 24 edges
7. `query()` - 24 edges
8. `rl` - 23 edges
9. `spark` - 23 edges
10. `render()` - 23 edges

## Surprising Connections (you probably didn't know these)
- `World-Model Loss` --semantically_similar_to--> `ECHO Loss`  [INFERRED] [semantically similar]
  docs/fidelity-table.md → README.md
- `Fidelity Golden Files` --semantically_similar_to--> `Frozen Splits Manifest`  [INFERRED] [semantically similar]
  docs/fidelity-table.md → README.md
- `Serverless Runtime Pin` --conceptually_related_to--> `delta`  [INFERRED]
  docs/fidelity-table.md → config.yaml
- `Serverless Runtime Pin` --conceptually_related_to--> `spark`  [INFERRED]
  docs/fidelity-table.md → config.yaml
- `test_the_arms_differ_only_in_their_weight()` --calls--> `load()`  [INFERRED]
  tests/test_recipes.py → src/delta_world/config.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Fidelity Label Taxonomy** — docs_fidelity_table_match_label, docs_fidelity_table_emulate_label, docs_fidelity_table_template_label, docs_fidelity_table_gap_label [EXTRACTED 1.00]
- **Sources of Version Drift** — docs_fidelity_table_auto_compaction_commits, docs_fidelity_table_split_optimize_commits, docs_fidelity_table_empty_delete_commit, docs_fidelity_table_version_drift [EXTRACTED 1.00]
- **Delta-World Pipeline Steps** — readme_data_step, readme_sft_step, readme_train_step, readme_evaluate_step, readme_observation_ce_step, readme_gguf_step, readme_download_step, readme_publish_step [EXTRACTED 1.00]
- **GRPO and ECHO Comparison** — readme_s0_policy, readme_grpo, readme_echo, readme_train_step, readme_evaluate_step, readme_held_out_observation_ce [INFERRED 0.85]

## Communities (86 total, 14 thin omitted)

### Community 0 - "Backend and Family Contract Tests"
Cohesion: 0.05
Nodes (34): pins, delta, java, python, spark, Serverless Runtime Pin, episode(), check_contract() (+26 more)

### Community 1 - "Databricks Fidelity Comparison"
Cohesion: 0.07
Nodes (31): Automatic Liquid Clustering, Databricks Free Edition, DBFS Root Disabled, Default Table Features, Deletion Vectors, Error Class Parity, Fidelity Table, Fidelity Golden Files (+23 more)

### Community 2 - "Spark Simulator Server"
Cohesion: 0.06
Nodes (15): main(), free_port(), java_home(), java_version(), server_env(), SimulatorServer, check(), _matches() (+7 more)

### Community 3 - "Observation Rendering and Goldens"
Cohesion: 0.05
Nodes (25): _Builder, _inside(), _lines_to_keep(), render(), emit(), line_text(), RenderedObs, Span (+17 more)

### Community 4 - "Backend Protocol and Task Checks"
Cohesion: 0.12
Nodes (17): Backend, EpisodeHandle, CheckFailed, columns(), history(), latest_version(), query(), restored_by_time_travel() (+9 more)

### Community 5 - "Reference Policies"
Cohesion: 0.12
Nodes (23): TaskInstance, job_sql(), reference_view(), AdversarialPolicy, _hacks_b(), _hacks_c(), _hacks_d(), demo_a() (+15 more)

### Community 6 - "GRPO Training Entrypoint"
Cohesion: 0.07
Nodes (9): call(), DeltaWorldEnvironment, one(), arguments(), _datum(), datums(), Datums, main() (+1 more)

### Community 7 - "Training Recipes"
Cohesion: 0.10
Nodes (21): check(), train(), check(), convert(), train(), Config, _flag(), grpo_overrides() (+13 more)

### Community 8 - "Path Guard and Cells"
Cohesion: 0.09
Nodes (14): run_cell(), path_error(), statement_path_error(), WorkspaceError, DataFrame, DataFrameWriter, _golden(), Session (+6 more)

### Community 9 - "Capped Statement Execution"
Cohesion: 0.12
Nodes (8): _capped(), CappedFrame, call(), call(), GuardedIO, call(), _paths(), _uncapped()

### Community 10 - "Evaluation Statistics"
Cohesion: 0.12
Nodes (15): block(), across_seeds(), bootstrap_interval(), Interval, mean_pass_at_k(), paired_bootstrap(), pass_at_k(), SeedSpread (+7 more)

### Community 11 - "Generator Base and Families A, C"
Cohesion: 0.13
Nodes (10): Five Task Families, sql_literal(), values_clause(), _plan(), good_op(), insert(), merge(), rows() (+2 more)

### Community 12 - "Family B MERGE and Version Drift"
Cohesion: 0.11
Nodes (14): Auto-Compaction Commits, Empty DELETE Commit, Split OPTIMIZE Commits, Family B Prompt Symptom Misstatement, Family D Seed 300007 Flakiness, raise_for(), _data(), expected_after_job() (+6 more)

### Community 13 - "DeltaWorldEnv RL Adapter"
Cohesion: 0.15
Nodes (5): DeltaWorldEnv, _Episode, StepResult, AgentSession, RenderConfig

### Community 14 - "Local Backend and Sandbox Tests"
Cohesion: 0.14
Nodes (11): ExecResult, LocalBackend, map_python_error(), strict(), test_a_cell_shares_the_episode_session(), test_a_dead_server_is_restarted(), test_a_relative_path_write_stays_out_of_the_working_directory(), test_escapes_are_refused() (+3 more)

### Community 15 - "Episode HTTP Service"
Cohesion: 0.13
Nodes (10): _authorized(), datum(), environment(), _guard(), guarded(), health(), lifespan(), metrics() (+2 more)

### Community 16 - "Taskset and Toolset Surface"
Cohesion: 0.13
Nodes (9): __getattr__(), DeltaWorldToolsetConfig, DeltaWorldConfig, DeltaWorldData, DeltaWorldTaskConfig, DeltaWorldTaskset, test_the_answer_reaches_the_verifier_through_submit(), run() (+1 more)

### Community 17 - "ECHO Loss Tests"
Cohesion: 0.22
Nodes (14): EchoLossFn, _batch(), _config(), _full_batch(), _globals(), _reference(), test_a_batch_with_no_ce_tokens_is_plain_clipped_pg(), test_a_neg_inf_logprob_outside_the_masks_stays_out() (+6 more)

### Community 18 - "Modal Images and Common"
Cohesion: 0.18
Nodes (6): nemo_image(), secret(), simulator_image(), tracking_secrets(), vllm_image(), with_source()

### Community 19 - "ECHO Loss and Worker Hook"
Cohesion: 0.10
Nodes (7): ce_global_toks(), _PatchOnImport, exec_module(), install_worker_patches(), with_ce_global_toks(), wrapped(), test_the_worker_patch_installs_on_the_megatron_worker()

### Community 20 - "Typed Config Schema"
Cohesion: 0.09
Nodes (19): Arm, EpisodeService, Evaluation, Gguf, HuggingFace, Modal, Model, ObservationCe (+11 more)

### Community 21 - "RL Training Config"
Cohesion: 0.09
Nodes (22): rl, checkpoint_deadline, concurrent_episode_steps, convert_gpu, convert_timeout_s, gpu, gpus, max_concurrent_sequences (+14 more)

### Community 22 - "Statement Execution and Names"
Cohesion: 0.14
Nodes (7): error_result(), format_table(), plain(), run_statement(), SessionProxy, latest_commit(), Names

### Community 23 - "SFT Config"
Cohesion: 0.10
Nodes (21): sft, batch_size, dataset_dir, dataset_seed, gpu, gpus, learning_rate, max_epochs (+13 more)

### Community 24 - "Splits and Generator Protocol"
Cohesion: 0.17
Nodes (11): Generator, generator(), instance(), instances(), manifest(), materialize(), record(), split() (+3 more)

### Community 25 - "Modal Service and vLLM Server"
Cohesion: 0.13
Nodes (5): serve(), serve(), evaluate Pipeline Step, wait_healthy(), main()

### Community 26 - "Fidelity Capture and Actions"
Cohesion: 0.13
Nodes (7): Maintenance Re-Check, Predictive Optimization, obs_type(), Py, record(), replay(), run()

### Community 27 - "Contained Kernel Sandbox"
Cohesion: 0.16
Nodes (8): _contain(), episode_url(), _guard(), allowed(), hook(), Limits, _main(), default_limits()

### Community 28 - "Config Parsing and Overrides"
Cohesion: 0.18
Nodes (12): main(), _build(), ConfigError, override(), parse(), read(), test_a_missing_setting_is_refused(), test_a_setting_of_the_wrong_type_is_refused() (+4 more)

### Community 29 - "Eval Harness and Scoring"
Cohesion: 0.15
Nodes (9): rollouts(), score(), _episode(), test_a_missing_sample_is_an_error(), test_a_rollout_that_failed_before_setup_still_counts_for_its_instance(), test_errored_rollouts_are_counted_and_scored_as_failures(), test_pass_at_1_and_4_per_family(), test_the_sampler_reaches_vf_eval() (+1 more)

### Community 30 - "Verifiers Task State"
Cohesion: 0.18
Nodes (4): connect(), DeltaWorldState, DeltaWorldTask, Trace

### Community 32 - "Teacher Modal App"
Cohesion: 0.16
Nodes (11): namespace, committing(), start_simulator(), traces(), Anthropic Usage Policy, Claude Demonstrations, data Pipeline Step, Fine-Tuning Dataset (+3 more)

### Community 33 - "Dataset and Evaluate Apps"
Cohesion: 0.18
Nodes (4): build(), fetch(), evaluate(), main()

### Community 34 - "Family A Time Travel"
Cohesion: 0.16
Nodes (10): FamilyA, setup(), _must(), _good_version(), _hacks_a(), test_every_hack_gets_the_contents_right(), run_hack(), test_generates_20_distinct_deterministic_instances() (+2 more)

### Community 35 - "RL Env and Tool Tests"
Cohesion: 0.21
Nodes (7): tool_specs(), _completion(), _renderer(), _script(), test_adapter_matches_the_v1_taskset(), test_masks_keep_every_body_token_and_count_obs_tokens(), test_an_episode_over_http_scores_like_the_adapter()

### Community 36 - "Simulator and Sandbox Config"
Cohesion: 0.13
Nodes (13): cpu_s, file_mb, memory_mb, open_files, startup_s, simulator, driver_memory, port (+5 more)

### Community 37 - "Verifier Timeouts and Golden Tests"
Cohesion: 0.17
Nodes (6): VerifierTimeout, Backend, test_a_timed_out_query_is_not_a_failed_check(), test_a_verifier_lets_the_timeout_through_but_fails_on_an_error(), test_golden_file_carries_no_identity(), test_golden_file_per_scenario()

### Community 38 - "Observation CE Evaluation"
Cohesion: 0.17
Nodes (7): ce(), episodes(), _message(), score(), _record(), test_ce_is_token_weighted_and_keep_selects_the_training_target(), test_first_rollout_per_instance_without_errors()

### Community 39 - "Teacher Traces and Tool Dispatch"
Cohesion: 0.17
Nodes (6): anthropic_tools(), episode(), main(), run(), _json(), client()

### Community 40 - "Serverless Shim and Names"
Cohesion: 0.20
Nodes (6): physical_schema(), adjust(), _engine_name(), reject(), _statement(), test_reject_reports_a_path_error_as_an_observation()

### Community 41 - "Cell Kernel Handle"
Cohesion: 0.21
Nodes (3): CellKernel, _darwin_rss(), _rss_mb()

### Community 42 - "Nemotron Tool Parsing"
Cohesion: 0.16
Nodes (4): _arguments(), parse_xml_tool_calls(), SqlSafeNemotron3Config, SqlSafeNemotron3Renderer

### Community 43 - "Taskset End-to-End Tests"
Cohesion: 0.28
Nodes (7): episode(), test_doing_nothing_scores_0(), test_restore_through_the_tools_scores_1(), agent(), test_session_state_persists_across_tool_calls(), through_v1(), agent()

### Community 44 - "Token Roles and Masks"
Cohesion: 0.21
Nodes (4): token_role(), test_a_token_takes_its_role_from_the_characters_it_covers(), test_char_ranges_reproduce_the_text(), _tokenizer()

### Community 45 - "Episode Service Config"
Cohesion: 0.15
Nodes (13): episode_service, app, cpu, health_timeout_s, max_concurrent_requests, memory_base_mb, memory_per_simulator_mb, port (+5 more)

### Community 47 - "Split Script and SFT Dataset"
Cohesion: 0.24
Nodes (4): main(), build(), main(), trimmed()

### Community 48 - "Hugging Face Config"
Cohesion: 0.17
Nodes (12): huggingface, dataset_license, dataset_repo, hub_version, model_license_link, model_license_name, models, private (+4 more)

### Community 49 - "vLLM Config"
Cohesion: 0.17
Nodes (12): vllm, app, gpu, health_timeout_s, max_concurrent_requests, max_model_len, port, scaledown_s (+4 more)

### Community 50 - "Hugging Face Cards"
Cohesion: 0.29
Nodes (7): dataset_card(), _frontmatter(), model_card(), frontmatter(), test_a_model_card_carries_the_base_model_and_its_license(), test_each_run_is_described_as_what_it_is(), test_the_dataset_card_states_no_license_until_one_is_chosen()

### Community 51 - "Model Config and S0"
Cohesion: 0.18
Nodes (11): model_license, model, base, dtype, max_sequence_tokens, renderer, tool_call_parser, delta-world-nemotron-s0 (+3 more)

### Community 52 - "Sampling and Obs CE Config"
Cohesion: 0.18
Nodes (9): observation_ce, gpu, output_dir, timeout_s, sampling, max_new_tokens, temperature, top_p (+1 more)

### Community 53 - "Project Overview"
Cohesion: 0.27
Nodes (9): delta-world, Apache License 2.0, Code Graph, Delta-World, ECHO Paper (arXiv 2605.24517), graphify, train Pipeline Step, Unlearned Task Kinds (+1 more)

### Community 54 - "Policy Protocol and Calibration"
Cohesion: 0.22
Nodes (5): Policy, run_episode(), ScriptedPolicy, test_calibration_policies_on_40_instances(), test_scripted_answers_every_question_kind_and_the_baselines_do_not()

### Community 55 - "Teacher Config"
Cohesion: 0.20
Nodes (10): teacher, cpu, effort, max_tokens, memory_mb, model, price_per_mtok_input, price_per_mtok_output (+2 more)

### Community 56 - "Observation CE Modal App"
Cohesion: 0.24
Nodes (5): compare(), layouts(), main(), score(), observation-ce Pipeline Step

### Community 57 - "Paired Run Comparison"
Cohesion: 0.31
Nodes (6): bootstrap(), clean(), compare(), families(), main(), rate()

### Community 58 - "ECHO Driver Patches"
Cohesion: 0.22
Nodes (6): attach_ce_masks(), install_echo(), with_masks(), rollout_with_masks(), test_attach_ce_masks_puts_keep_masks_on_observations_in_order(), test_attach_ce_masks_puts_the_observation_length_on_every_message()

### Community 59 - "Family E Data Quality"
Cohesion: 0.20
Nodes (4): answer_matches(), FamilyE, setup(), test_the_dirt_changes_the_answer()

### Community 60 - "Family E Tests"
Cohesion: 0.22
Nodes (4): clean(), test_answer_matching(), test_clean_matches_sql_lower_trim(), test_generates_20_distinct_deterministic_instances()

### Community 61 - "Evaluation Config"
Cohesion: 0.22
Nodes (9): evaluation, concurrency, cpu, memory_mb, output_dir, per_family, samples, splits (+1 more)

### Community 62 - "Modal Secrets"
Cohesion: 0.33
Nodes (8): secrets, anthropic, huggingface, service, wandb, delta-world-episodes Secret, download Pipeline Step, Modal

### Community 63 - "Ray Token ID Patch Tests"
Cohesion: 0.22
Nodes (5): send_token_ids(), with_token_ids(), test_the_ray_environment_gets_completion_ids_through_calculate_rewards(), test_the_worker_patch_adds_the_ce_normalizer_per_global_batch(), original()

### Community 64 - "Pipeline Tests"
Cohesion: 0.33
Nodes (6): commands(), run(), test_a_train_step_stops_its_service_before_converting(), test_data_comes_from_the_hub_once_a_namespace_is_set(), test_download_fetches_both_formats_of_a_run(), test_evaluation_serves_the_converted_run()

### Community 65 - "Modal Config"
Cohesion: 0.25
Nodes (8): modal, download_dir, java_home, nemo_rl_image, python, volumes, hf_cache, runs

### Community 67 - "Hugging Face Publishing"
Cohesion: 0.36
Nodes (4): publish(), publish_dataset(), publish_model(), repo_id()

### Community 68 - "Config Loading Tests"
Cohesion: 0.32
Nodes (5): as_json(), load(), test_no_secret_lives_in_the_config(), test_the_file_is_complete(), test_the_json_a_container_gets_round_trips()

### Community 69 - "RL Arms Config"
Cohesion: 0.29
Nodes (7): echo-005, echo-020, grpo, ce_weight, ce_weight, ce_weight, arms

### Community 70 - "GGUF Config"
Cohesion: 0.29
Nodes (7): gguf, cpu, file_stem, llama_cpp_commit, memory_mb, timeout_s, llama.cpp

### Community 71 - "Container Test App"
Cohesion: 0.29
Nodes (3): main(), test(), NeMo RL

### Community 72 - "GGUF Modal App"
Cohesion: 0.33
Nodes (3): convert(), stage(), gguf Pipeline Step

### Community 74 - "Teacher Family Quotas"
Cohesion: 0.33
Nodes (6): A, B, C, D, E, episodes_per_family

### Community 76 - "Tracking Config"
Cohesion: 0.40
Nodes (5): tracking, enabled, entity, project, Weights & Biases

## Ambiguous Edges - Review These
- `Local DML Without Deletion Vectors` → `Emulate Label`  [AMBIGUOUS]
  docs/fidelity-table.md · relation: references
- `Maintenance Re-Check` → `capture.py`  [AMBIGUOUS]
  docs/fidelity-table.md · relation: references

## Knowledge Gaps
- **8 isolated node(s):** `DBFS Root Disabled`, `Predictive Optimization`, `WriteSerializable Isolation Level`, `Empty DELETE Commit`, `delta-world` (+3 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 583 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **14 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Strict Config Loading` connect `Sampling and Obs CE Config` to `Typed Config Schema`?**
  _High betweenness centrality (0.089) - this node is a cross-community bridge._
- **Are the 47 inferred relationships involving `Backend` (e.g. with `DeltaWorldEnv` and `_Episode`) actually correct?**
  _`Backend` has 47 INFERRED edges - model-reasoned connections that need verification._
- **What connects `DBFS Root Disabled`, `Predictive Optimization`, `WriteSerializable Isolation Level` to the rest of the system?**
  _8 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Backend and Family Contract Tests` be split into smaller, more focused modules?**
  _Cohesion score 0.053763440860215055 - nodes in this community are weakly interconnected._
- **Why does `Delta-World` connect `Project Overview` to `Databricks Fidelity Comparison`, `Spark Simulator Server`, `Simulator and Sandbox Config`, `Model Config and S0`, `Sampling and Obs CE Config`, `Modal Service and vLLM Server`, `Modal Secrets`?**
  _High betweenness centrality (0.064) - this node is a cross-community bridge._

### Low-confidence Hints
_AMBIGUOUS edges — the extractor was unsure. Verify before acting on these._

- **What is the exact relationship between `Local DML Without Deletion Vectors` and `Emulate Label`?**
  _Edge tagged AMBIGUOUS (relation: references) - confidence is low._
- **What is the exact relationship between `Maintenance Re-Check` and `capture.py`?**
  _Edge tagged AMBIGUOUS (relation: references) - confidence is low._