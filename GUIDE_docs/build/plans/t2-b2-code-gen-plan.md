# T2.B2 Code Generation Plan: RAD-DINO Zone Features

Status: approved by KVS on 2026-12-29, with five additions (worked in below). R1 to R21 are in `GUIDE_docs/discover/requirements/requirements.md`, files, configs and the guide in `GUIDE_docs/discover/plans/execution-plan.md` (both approved
2026-12-29).

**How each step works:** I write the tests and see them fail, write the code, run the command of the step, and tick the box. In Unit 2 the report shows the failing run of each step, made before its code (KVS, 2026-12-29). A step is done when its tests pass and ruff is clean. After two failed
fixes I stop and look for the cause again. If a decision is missing, I stop and ask.

**Three stops for KVS:** **STOP 1** after the change of the lock file (step 1.1), **STOP 2** after Unit 1 (step 1.12), **STOP 3** after Unit 2 (step 2.16).

**Place:** every AGENT step runs on [LOCAL PC], on branch `t2-b2-features`, with invented data only. Tests write to temporary folders only.

**Times and memory** are estimates for KVS's PC, unless marked "measured". What is measured: loading torch takes 10 s and 200 MB; reading and resizing one film of 3000 x 2500 takes 0.20 s, its nine masks
0.16 s. Limit for every command: about 2 minutes and 2 GB, one command at a time. If one needs more, I split it.

**Before each test run** I check the free memory of the PC: `[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB, 2)` (in GB). Below 1.5 GB I stop and ask KVS to close programs.

**Commands** are for PowerShell in the root of the repository. Before the first one: `$env:PYTHONPATH="src"; $env:MPLBACKEND="Agg"`. `PYTEST` stands for `.\.venv\Scripts\python.exe -m pytest`.

## 1. Functions

### `src/cxr/shared/features.py` (everything that changes a number in C08)

| Name | Inputs | Output | Units and errors |
|---|---|---|---|
| `EncoderSpec` | part `encoder` of the config: id, revision, folder, three SHA-256, processor settings, backend, input size, patch size, vector length, attention, number type, device, batch size | checked settings | refuses "main" and short hashes |
| `ImageProblem` | reason: `missing`, `unreadable`, `more_than_8_bits`, `wrong_size` | error with `.reason` | the message holds no id and no path |
| `bit_depth(path)` | JPG or PNG file | bits per colour channel | bits, from the PNG or JPG header |
| `read_grey(path, rows, cols)` | file; size from C01 | array (rows, cols), `uint8` | pixels; grey 0 to 255; raises `ImageProblem` with the first reason of R5 |
| `Geometry`, `geometry(rows, cols, size, patch)` | film size, 518, 14 | new rows and columns, first row and column of the crop | pixels of the resized film |
| `zone_weights(mask_rle, bbox, area_px, geo)` | mask text, box and area of C07; geometry | weights (37, 37), `float64`; visible share | both 0 to 1; stops if the mask in the box does not have `area_px` pixels |
| `blank_image(size)` | 518 | black image (518, 518), `uint8` | always the same |
| `load_processor(spec)` | settings | processor of transformers | stops if the backend or a setting differs (R4) |
| `to_pixels(grey, spec, processor)` | grey image, settings, processor | pixels (3, 518, 518), `float32` | used for films and for the blank image (added while working) |
| `prepare(job, spec, processor)` | one film: path, size, its zones | `Ready`: pixels (3, 518, 518) `float32` or a reason; weights (zones, 1369) `float32`; visible shares | runs in a worker process |
| `check_files(spec)` | folder and three SHA-256 | nothing | stops with the name of the file |
| `load_encoder(spec)` | settings | model in `float32` on the device | network off, `use_safetensors`, no remote code; stops if a size differs (R2) or the GPU is missing |
| `fix_calculation()` | - | the deterministic settings, for the header | also sets `CUBLAS_WORKSPACE_CONFIG`, before the GPU is used first, and switches TF32 off |
| `embed_batch(model, images, blank, spec)` | up to `batch_size` arrays (3, 518, 518), or None for a gap | CLS (k, 768) and patches (k, 1369, 768), `float32`, for the k real images, in order | fills up with the blank image; drops its output; stops if the number of tokens is not 1 + 1369 |
| `zone_pool(patches, cls, weights)` | (1369, 768), (768), (zones, 1369) | (zones, 1536), `float32` | [weighted mean; CLS]; on the device of the model; stops at a weight sum of 0 |
| `to_float16(values)` | `float32` array | `float16` array | stops if a value is not finite before or after |

### `src/cxr/shared/feature_files.py` (everything around it)

| Name | Inputs | Output |
|---|---|---|
| `write_json(path, data)`, `file_sha(path)`, `read_note(path)` | - | complete file only; SHA-256; a note or None |
| `code_version()` | - | SHA-256 of `features.py` and of the text of `decode_rle`, without line endings |
| `check_zone_table(path, split, films, test)` | C07, split hash, C01 films, test patients | ids in order with their row groups; counts. Stops as in R10 |
| `film_zones(table, ids)` | checked C07 file; ids of one shard | one film after the other with its zone rows; one row group in memory; every part validated |
| `InputHash`, `input_hash(films)` | ids, sizes, zone names, areas, boxes, masks | SHA-256 of the inputs of a shard |
| `worker_pool(workers)` | number of worker processes | pool of new processes ("spawn"), each with one calculation thread for numpy and torch. If the main process is killed, they end too (fix of 2026-12-30) |
| `in_order(tasks, submit, ahead)` | tasks; at most `ahead` open ones | results in the order of the tasks |
| `fixed_fields(spec, deterministic, split, shard_size)`, `package_version(name)` | settings | the fixed fields of section 3 of the requirements |
| `check_fixed(folder, fixed)` | fixed fields of section 3 | writes `fixed.json`, or compares and stops with the names of the fields |
| `ShardNote` | - | name, group, films, rows, SHA-256, input hash, SHA-256 of C07, GPU, CPU, reasons, seconds |
| `late_images(note, rows, films, read)` | a finished shard | how many images that could not be used can be used now |
| `index_hash(rows)`, `feature_hash(fixed, notes)` | - | SHA-256 of the index rows of a shard; the feature-cache hash, with the same function for the non-test shards |
| `check_non_test(folder, fixed, notes)` | the shards without test films | stops if they are not those of the last complete run without test films (`non_test.json`) |
| `visible_counts(side, levels)` | side table; shares from the config | number of zones below each share, by zone name |
| `join_tables(folder, notes)` | all notes | the tables beside the shards, one after the other |
| `finish(folder, index, side, rows, notes, fixed, recorded)` | all notes and rows | index through `write_table`, side table, `header.json` |

Beside each `shard_00000.npy` lie `shard_00000.json` (the note) and `shard_00000.parquet` (its index rows, visible shares and reasons). Both are ignored by git, and `FeatureStore` does not read them.

### Scripts

| Name | What it does |
|---|---|
| `scripts/t2b2_features.py`: `FeatureConfig`, `check_paths(cfg)`, `check_start(...)`, `check_packages(cfg)` (a real or open run without the extra stops before a worker starts or `fixed.json` is written), `select_films(...)`, `check_images(films, limit)`, `shard_values(...)`, `make_shard(...)`, `check_known_shards(...)`, `make_all(...)`, `count_zones(...)`, `report(m)`, `main(config, load=load_encoder, processor=load_processor)` | One run from start to end. The command line never sets `load` or `processor` |
| `scripts/t2b2_checks.py`: `fetch`, `tokens`, `repeat`, `speed`, `cut`, `figure` | Encoder files; order of the tokens (R3); one shard twice, or against the stored one; speed; small NIH run; figure |

**Values from the config, not in the code:** 518, 14, 768, batch size, shard size, limit for image problems, levels of the visible share, speed limits.

## 2. Unit 1: from a film to its features

- [x] **1.1 AGENT: the extra** (D-T2B2-1; nothing random)
  - Files: `pyproject.toml`, `uv.lock`
  - I add `encoder = ["transformers==5.27.1", "pillow==13.0.0"]`, run `uv lock`, and compare the new lock file with the old one and with the trial.
  - Command: `uv lock --check; git diff --stat -- pyproject.toml uv.lock`. Seconds, under 200 MB.
  - Done when: 23 packages added, none removed, no version changed. If a version would change, I undo my change and report it.

**STOP 1. I wait for KVS.**

- [x] **1.2 KVS: install the extra and compare the versions.** Commands and expected output: execution plan, section 10. Up to 26.5 MB.

- [x] **1.3 AGENT: invented films and stand-ins** (used by R1 to R9, R14; seed 6251)
  - Files: `tests/unit/test_features.py`, then `tests/synthetic_features.py`
  - Tests: `test_invented_films_are_the_same_for_the_same_seed`, `test_invented_problems_are_planted_the_stated_number_of_times`, `test_stand_in_has_the_shape_of_rad_dino`,
    `test_invented_squares_are_written_down_correctly` (added while working)
  - Command: `PYTEST tests/unit/test_features.py -k invented`. About 20 s, 400 MB.
- [x] **1.4 AGENT: reader** (R5; seed 6252)
  - Files: `tests/unit/test_features.py`, then `src/cxr/shared/features.py` (also in the next steps)
  - Tests: `test_reader_bit_depth_from_the_file` (four PNG types with 8 and 16 bits, a 12-bit JPG header), `test_reader_same_pixels_as_grey`, `test_reader_first_reason`, `test_reader_wrong_size` (also height and
    width exchanged), `test_reader_cut_off_files`, `test_reader_message_has_no_path`
  - Command: `PYTEST tests/unit/test_features.py -k reader`. About 15 s, 200 MB.
- [x] **1.5 AGENT: geometry** (R6; seed 6253)
  - Tests: `test_geometry_by_hand` (3056 x 2544 gives 622 x 518 and 52), `test_geometry_crop_is_rounded_down` (sizes with remainder 3), `test_geometry_tall_wide_square_odd`
  - Command: `PYTEST tests/unit/test_features.py -k geometry`. About 10 s, 150 MB.
- [x] **1.6 AGENT: weights** (R7; seed 6254)
  - Tests: `test_weights_equal_a_second_version_in_whole_numbers`, `test_weights_with_and_without_the_box` (at most 1e-12 apart, also at the image edge), `test_weights_tiny_zones`,
    `test_weights_cut_by_the_crop`, `test_weights_visible_share_by_hand`, `test_weights_wrong_area_stops`
  - Command: `PYTEST tests/unit/test_features.py -k weights`. About 40 s, 400 MB.
- [x] **1.7 AGENT: pooling, float16, masks follow the image** (R8, R9; seeds 6255, 6256)
  - Tests: `test_pool_by_hand` (every patch has another value, so an exchange of rows and columns shows), `test_pool_equal_patches_give_their_value`, `test_pool_empty_weights_stop`, `test_half_not_finite_before`,
    `test_half_too_large_after`, `test_follow_whole_patches`, `test_follow_other_squares`, `test_follow_shifted_mask_is_far_off`
  - The tolerances 0.01, 6 and 3 and the distance of 10 grey levels come from R8. I do not change them.
  - Command: `PYTEST tests/unit/test_features.py -k "pool or half or follow"`. About 60 s, 600 MB.
- [x] **1.8 AGENT: batches** (R3, R14; seeds 6261, 6263)
  - Tests: `test_batches_tokens_know_their_place`, `test_batches_have_the_same_size`, `test_batches_gap_moves_no_film`, `test_batches_blank_output_is_dropped`, `test_batches_wrong_number_of_tokens`
  - Command: `PYTEST tests/unit/test_features.py -k batches`. About 30 s, 600 MB.
- [x] **1.9 AGENT: loading and the real processor** (R1, R2, R4, R6, R8; seeds 6251, 6253, 6255)
  - Files: `tests/unit/test_encoder.py`, then `src/cxr/shared/features.py`
  - Tests: `test_loading_changed_file_stops` (each of the three files), `test_loading_refuses_main_and_short_hash`, `test_loading_without_network`, `test_loading_other_shape_stops`,
    `test_loading_no_gpu_no_fallback`, `test_loading_deterministic_mode` (R18, added while writing the tests), `test_processor_pil_is_accepted`, `test_processor_named_torchvision_stops`, `test_processor_changed_setting_stops`, `test_real_geometry` (our crop against the real one, pixel by
    pixel), `test_real_masks_follow_the_image`, `test_real_processor_is_not_skipped_silently`
  - The small model of these tests has random weights and is made in the test. Nothing is downloaded. On GitHub, the tests that need transformers are skipped, and a warning names them.
  - Command: `$env:FEATURE_REQUIRE_PROCESSOR="1"; PYTEST tests/unit/test_encoder.py; Remove-Item Env:FEATURE_REQUIRE_PROCESSOR`. About 90 s, 900 MB.
- [x] **1.10 AGENT: one film in a worker, and the boundary** (R14, R16, P1; seed 6263)
  - Tests in `tests/unit/test_features.py`: `test_prepare_gives_pixels_weights_and_shares`, `test_prepare_unreadable_image_still_gives_shares`, `test_boundary_features_imports_only_decode_rle`,
    `test_boundary_loads_torch_and_transformers_late`
  - I also measure the peak memory of one worker with the real processor and a film of 3000 x 2500, and enter it in the execution plan. *Measured on 2026-12-29:* 474 MB (500 MB were planned).
  - Command: `PYTEST tests/unit/test_features.py -k "prepare or boundary"`. About 30 s, 600 MB.
- [x] **1.11 AGENT: planted errors 1 to 20 and 53** (table in section 3)
  - I copy code and tests to a temporary folder outside the repository, change one thing, and run the test that has to find it. Never in the project. Each error: 15 to 30 s.
  - Command, in each copy: `PYTEST <file> -k <test>`. In four parts of about 2 minutes, 600 MB each.
  - Done when: the unchanged copy passes, and the named test fails for every error.
- [x] **1.12 AGENT: close Unit 1** (new seeds 6271 to 6274)
  - New variations through `FEATURE_TEST_SEEDS`: other sizes and mask forms, films just above 518 pixels, very long films.
  - Commands, one after the other, each under 2 minutes: `PYTEST tests/unit/test_features.py`; `PYTEST tests/unit/test_encoder.py`; `PYTEST tests/unit/test_zones.py tests/unit/test_make_zones.py
    tests/unit/test_temporal_probe.py`; `.\.venv\Scripts\python.exe -m ruff check src tests scripts`
  - The report shows: the first failing and the last passing run of each new test file, ruff, R8 with the largest error found, and the table of planted errors.

**STOP 2. I wait for KVS's approval of Unit 1.**

- [x] **1.13 KVS:** read the report and approve Unit 1.
- [x] **1.14 AGENT: commit 2,** after the approval. Audit and state first, then the key check (section 7), then the list of staged files. No push.

## 3. Planted errors in Unit 1

| # | Wrong change in `features.py` | Test that has to find it |
|---|---|---|
| 1 | Bit depth taken from `im.mode` | `test_reader_bit_depth_from_the_file` |
| 2 | Size checked before the bit depth | `test_reader_first_reason` |
| 3 | Height and width exchanged is accepted | `test_reader_wrong_size` |
| 4 | Start of the crop rounded to the nearest number | `test_geometry_crop_is_rounded_down` |
| 5 | Crop one pixel too low | `test_geometry_by_hand` |
| 6 | One scale for rows and columns | `test_weights_equal_a_second_version_in_whole_numbers` |
| 7 | Box of the mask moved back one pixel too far | `test_weights_with_and_without_the_box` |
| 8 | Visible share counts patches, not pixels | `test_weights_visible_share_by_hand` |
| 9 | Weights made without the crop | `test_follow_whole_patches` |
| 10 | Patches read column by column | `test_pool_by_hand` |
| 11 | Sum instead of mean | `test_pool_equal_patches_give_their_value` |
| 12 | Finite values checked only before the rounding | `test_half_too_large_after` |
| 13 | CLS taken from the last position | `test_batches_tokens_know_their_place` |
| 14 | Last batch not filled up | `test_batches_have_the_same_size` |
| 15 | A gap is closed by the next film | `test_batches_gap_moves_no_film` |
| 16 | Output of the blank image is returned | `test_batches_blank_output_is_dropped` |
| 17 | Only the weights file is checked by SHA-256 | `test_loading_changed_file_stops` |
| 18 | Loaded backend not compared with the config | `test_processor_named_torchvision_stops` |
| 19 | Four extra tokens are accepted | `test_batches_wrong_number_of_tokens` |
| 20 | A helper imported from another file of ours | `test_boundary_features_imports_only_decode_rle` |
| 53 | TF32 for convolutions is left on | `test_loading_deterministic_mode` |

## 4. Unit 2: from the features to C08

Files for steps 2.2 to 2.4: `tests/unit/test_feature_files.py`, then `src/cxr/shared/feature_files.py`. For steps 2.5 to 2.9: `tests/integration/test_t2b2_features.py`, then `scripts/t2b2_features.py`. For steps
2.10 to 2.13: `tests/integration/test_t2b2_checks.py`, then the file named there.

- [x] **2.1 AGENT: invented C01, C05, C07 and image files** (R10 to R20; seed 6257)
  - Files: `tests/unit/test_feature_files.py`, then `tests/synthetic_features.py`, `configs/shared/features_synthetic.yaml`
  - Tests: `test_world_tables_pass_their_contracts`, `test_world_every_reason_is_planted`, `test_world_config_loads`
  - Command: `PYTEST tests/unit/test_feature_files.py -k world`. About 20 s, 400 MB.
- [x] **2.2 AGENT: C07 in parts** (R10; seed 6257)
  - Tests: `test_c07_same_rows_as_read_zones`, `test_c07_test_film_stops`, `test_c07_film_in_two_parts`, `test_c07_every_part_is_read`, `test_c07_ids_out_of_order`, `test_c07_eight_zones`, `test_c07_film_not_in_c01`,
    `test_c07_other_split`, `test_c07_bad_part_is_validated`; added: `test_c07_zones_come_in_their_fixed_order`
  - Command: `PYTEST tests/unit/test_feature_files.py -k c07`. About 30 s, 300 MB.
- [x] **2.3 AGENT: order and waiting batches** (R14; seed 6263)
  - Tests: `test_order_slow_first_film` (1, 2 and 3 workers, the first films take longest), `test_order_never_more_than_three_batches`, `test_order_error_in_a_worker_stops_the_run`,
    `test_order_one_thread_per_worker` (a worker reports the threads of numpy and torch); added: `test_order_later_films_are_done_already`,
    `test_order_no_worker_is_left_after_a_kill` (condition of KVS for Unit 2; a real main process is killed)
  - Command: `PYTEST tests/unit/test_feature_files.py -k order`. About 40 s, 500 MB. The case with 3 workers uses threads, so that no more than 2 processes run on the PC.
- [x] **2.4 AGENT: fixed fields, hashes, side table** (R12, R16, section 3; seed 6258)
  - Tests: `test_fixed_each_field_stops`, `test_fixed_recorded_fields_may_change`, `test_code_version_line_endings`, `test_code_version_other_functions_of_zones`, `test_hash_changes`, `test_hash_stays`,
    `test_side_counts_by_zone_name`, `test_boundary_src_imports_no_scripts_or_tests`; added: `test_hash_of_the_inputs_of_a_shard`
  - Command: `PYTEST tests/unit/test_feature_files.py -k "fixed or code or hash or side or boundary"`. About 30 s, 300 MB.
- [x] **2.5 AGENT: the script, refusals, limit, run record** (R10, R11, R20, guardrails; seeds 6265, 6266)
  - Tests: `test_refusals_open_prefix`, `test_refusals_synthetic_into_processed`, `test_refusals_stand_in_in_an_open_run`, `test_refusals_real_run_from_a_changed_commit`, `test_refusals_real_run_without_a_commit`,
    `test_refusals_output_is_an_input`, `test_refusals_changed_processor_file_before_a_worker_starts` (one extra entry in `preprocessor_config.json`),
    `test_limit_just_below_and_above`, `test_limit_during_the_run`, `test_limit_wrong_folder_before_the_model`, `test_record_registry_unchanged`, `test_record_has_the_hash`, `test_record_of_a_failed_run`,
    `test_no_id_in_output_log_or_record`; added: `test_refusals_real_and_open_runs_write_to_ignored_folders_only`,
    `test_refusals_open_and_real_run_without_transformers` (after STOP 3, seed 6297)
  - Command: `PYTEST tests/integration/test_t2b2_features.py -k "refusals or limit or record or no_id"`. About 90 s, 900 MB.
- [x] **2.6 AGENT: C08 from start to end** (R11 to R14; seeds 6258, 6262)
  - Tests: `test_c08_feature_store_returns_every_row`, `test_c08_no_row_without_a_feature`, `test_c08_low_quality_zones_have_features`, `test_c08_planted_counts`, `test_c08_header_fields`,
    `test_c08_shard_alone_has_the_same_bytes`, `test_c08_side_table_is_complete_and_ignored`
  - Command: `PYTEST tests/integration/test_t2b2_features.py -k c08`. About 60 s, 900 MB.
- [x] **2.7 AGENT: resume and late images** (R15, P2, P3; seeds 6259, 6267)
  - Tests: `test_resume_after_one_shard`, `test_resume_stop_between_shard_and_note`, `test_resume_deleted_shard`, `test_resume_cut_off_shard`, `test_resume_other_bytes_stop`, `test_resume_one_and_two_workers`, `test_resume_no_header_before_the_end`,
    `test_late_image_before_the_end`, `test_late_image_after_the_end`, `test_late_image_right_size`, `test_late_image_counts_changed_rows`; added: `test_resume_stops_at_the_limit_again`,
    `test_resume_changed_inputs_stop`, `test_late_image_in_a_damaged_shard`, `test_late_image_stop_in_between`
  - Command: `PYTEST tests/integration/test_t2b2_features.py -k "resume or late"`. About 100 s, 900 MB.
- [x] **2.8 AGENT: test films at G-P4** (R17, P4; seeds 6260, 6266)
  - Tests: `test_gp4_other_shards_keep_their_bytes`, `test_gp4_changed_zone_stops`, `test_gp4_new_rca_limit_passes`, `test_gp4_without_the_lock_stops`, `test_gp4_limit_counts_test_films_only`,
    `test_gp4_other_images_may_be_gone`, `test_gp4_late_image_only_in_test_shards`, `test_gp4_hash_of_the_other_shards_stays`; added: `test_gp4_missing_shard_stops`,
    `test_gp4_needs_a_finished_run_without_test_films`, `test_gp4_shards_need_the_flag_later_too`
  - Command: `PYTEST tests/integration/test_t2b2_features.py -k gp4`. About 90 s, 900 MB.
- [x] **2.9 AGENT: real and NIH config** (all; nothing random)
  - Files: also `configs/shared/features.yaml`, `configs/devrun/nih_features.yaml`
  - Revision and SHA-256 of the three encoder files: execution plan, section 7.
  - Tests: `test_configs_load`, `test_configs_outputs_are_ignored_by_git`, `test_configs_fit_t4a3`, `test_configs_same_encoder_and_settings`
  - Command: `PYTEST tests/integration/test_t2b2_features.py -k configs`. About 15 s, 300 MB.
- [x] **2.10 AGENT: encoder files, tokens, repeat** (R1, R3, R18; seed 6264)
  - File: `scripts/t2b2_checks.py` (also in the next two steps)
  - Tests: `test_fetch_asks_for_three_names`, `test_fetch_wrong_sha_leaves_no_file`, `test_tokens_finds_an_exchange`, `test_repeat_equal`, `test_repeat_finds_one_step`, `test_repeat_against_the_stored_shard`,
    `test_repeat_prints_the_machine`
  - Command: `PYTEST tests/integration/test_t2b2_checks.py -k "fetch or tokens or repeat"`. About 60 s, 900 MB.
- [x] **2.11 AGENT: speed check** (R19; nothing random in the projection, films with seed 6264)
  - Tests: `test_speed_just_below_and_above_the_limit`, `test_speed_counts_from_start_to_end`, `test_speed_making_films_is_not_counted`, `test_speed_uses_the_real_settings`, `test_speed_films_are_different`,
    `test_speed_prints_the_mean_file_size`. The tests use 6 films; 512 are made only on Kaggle
  - Command: `PYTEST tests/integration/test_t2b2_checks.py -k speed`. About 60 s, 900 MB.
- [x] **2.12 AGENT: small NIH run and figure** (R21; seed 6264)
  - Tests: `test_cut_films_and_masks_alike`, `test_cut_uses_its_own_folder`, `test_figure_has_no_id`, `test_figure_stays_in_interim`; added after STOP 3:
    `test_figure_says_how_many_zones_are_not_shown`
  - Command: `PYTEST tests/integration/test_t2b2_checks.py -k "cut or figure"`. About 45 s, 800 MB.
- [x] **2.13 AGENT: guide** (R17, R21; nothing random)
  - File: `docs/t2b2_runs.md`, with the content of the execution plan, section 11
  - Tests: `test_guide_files_and_config_keys_exist`, `test_guide_never_installs_with_conda`, `test_guide_restores_the_two_files_before_the_zones`, `test_guide_has_no_mimic_and_no_training_list`,
    `test_guide_last_cell_packs_everything` (the cell runs on the synthetic output), `test_guide_python_cells_have_no_syntax_error`; added: `test_guide_messages_are_those_of_the_code`,
    `test_guide_uses_the_seeds_of_the_plan`, `test_guide_opens_the_lock_only_after_the_comparison`, `test_guide_prepared_files_arrive_complete` (after STOP 3: as a tar
    file, and unpacked in two forms), `test_guide_compares_the_shard_on_disk_after_the_run` (after STOP 3),
    `test_guide_says_how_to_stop_a_run` (with the approval of Unit 2)
  - Command: `PYTEST tests/integration/test_t2b2_checks.py -k guide`. About 30 s, 400 MB.
- [x] **2.14 AGENT: planted errors 21 to 52 and 54** (table in section 5; 55 to 60 added while working, 61 to 63 after STOP 3)
  - Method and command as in 1.11. In eight parts of about 2 minutes, 900 MB each.
- [x] **2.15 AGENT: synthetic run** (seed of the config)
  - Commands: `.\.venv\Scripts\python.exe -m tests.synthetic_features data/interim/t2b2_synthetic --run`. About 60 s, 900 MB.
  - Done when: the printed counts equal the planted ones.
- [x] **2.16 AGENT: close Unit 2** (new seeds 6275 to 6278)
  - New variations: other shard and batch sizes, several problems in one batch, a stop at another place.
  - Tests in `tests/integration/test_t2b2_features.py`: `test_round_4_other_sizes_and_stops`, `test_round_4_shards_without_a_feature` (no usable image in a whole shard)
  - Commands, one after the other: the five new test files; `PYTEST tests/unit/test_zones.py tests/unit/test_temporal_probe.py`; ruff. The integration tests run in the parts of steps 2.5 to 2.13. The whole suite runs on
    GitHub and on Kaggle, not on this PC.
  - The report shows the same parts as in Unit 1, and also the printed counts next to the planted ones, the header, and the figure from invented data.

**STOP 3. I wait for KVS's approval of Unit 2.**

- [x] **2.17 KVS:** read the report, the figure and the guide, review the pushed code, and approve Unit 2. On KVS's decision (2026-12-29) this comes after 2.18. Approved on 2026-12-29, on condition of step 2.19.
- [x] **2.18 AGENT: commit 3,** a checkpoint, after the four points of KVS. No push.
- [x] **2.19 AGENT: no worker stays after the main process is killed** (2026-12-30)
  - Files: `tests/unit/test_feature_files.py`, `tests/synthetic_features.py`, then `src/cxr/shared/feature_files.py`; `tests/integration/test_t2b2_checks.py`, then `docs/t2b2_runs.md`, section 2.4
  - Tests: `test_order_no_worker_is_left_after_a_kill`, `test_guide_says_how_to_stop_a_run`
  - Done when: both tests fail before the change and pass after it, and the code version and the feature-cache hash stay the same.
  - Also corrected: `test_c07_test_film_stops`. With seed 6300 it planted a lateral film without rows. Now it plants every test film with rows, one at a time.
  - Then **commit 4**. No push.

## 5. Planted errors in Unit 2

| # | Wrong change | File | Test that has to find it |
|---|---|---|---|
| 21 | Test films in C07 are not looked for | `feature_files.py` | `test_c07_test_film_stops` |
| 22 | Films compared only inside one part | `feature_files.py` | `test_c07_film_in_two_parts` |
| 23 | The last row group is not read | `feature_files.py` | `test_c07_every_part_is_read` |
| 24 | Results used in the order in which they are done | `feature_files.py` | `test_order_slow_first_film` |
| 25 | All films handed out at once | `feature_files.py` | `test_order_never_more_than_three_batches` |
| 26 | The numpy version is left out of the fixed fields | `feature_files.py` | `test_fixed_each_field_stops` |
| 27 | Line endings count in the code version | `feature_files.py` | `test_code_version_line_endings` |
| 28 | The whole file `zones.py` counts | `feature_files.py` | `test_code_version_other_functions_of_zones` |
| 29 | The GPU name enters the feature-cache hash | `feature_files.py` | `test_hash_stays` |
| 30 | An import from `scripts/` | `feature_files.py` | `test_boundary_src_imports_no_scripts_or_tests` |
| 31 | An open run accepts `mimic:` | `t2b2_features.py` | `test_refusals_open_prefix` |
| 32 | The stand-in is accepted in an open run | `t2b2_features.py` | `test_refusals_stand_in_in_an_open_run` |
| 33 | The model is loaded before the files are checked | `t2b2_features.py` | `test_limit_wrong_folder_before_the_model` |
| 34 | During the run only "missing" counts for the limit | `t2b2_features.py` | `test_limit_during_the_run` |
| 35 | Run record without `runs_dir` | `t2b2_features.py` | `test_record_registry_unchanged` |
| 36 | The hash is not set on the run record | `t2b2_features.py` | `test_record_has_the_hash` |
| 37 | An error message names the film | `t2b2_features.py` | `test_no_id_in_output_log_or_record` |
| 38 | A row of zeros for a zone without a feature | `t2b2_features.py` | `test_c08_no_row_without_a_feature` |
| 39 | "Empty" and "outside the crop" exchanged | `t2b2_features.py` | `test_c08_planted_counts` |
| 40 | Batches run on into the next shard | `t2b2_features.py` | `test_c08_shard_alone_has_the_same_bytes` |
| 41 | The note is written before the shard | `t2b2_features.py` | `test_resume_stop_between_shard_and_note` |
| 42 | Only "missing" and "unreadable" are looked at again | `feature_files.py` | `test_late_image_right_size` |
| 43 | A late image counts as a failed comparison | `t2b2_features.py` | `test_late_image_before_the_end` |
| 44 | No message that the hash changes | `t2b2_features.py` | `test_late_image_after_the_end` |
| 45 | At G-P4 a changed non-test shard is made again | `t2b2_features.py` | `test_gp4_changed_zone_stops` |
| 46 | At G-P4 the whole C07 file is compared, not the inputs | `t2b2_features.py` | `test_gp4_new_rca_limit_passes` |
| 47 | At G-P4 the share is taken of all films | `t2b2_features.py` | `test_gp4_limit_counts_test_films_only` |
| 48 | Repeat compares a shard with itself | `t2b2_checks.py` | `test_repeat_finds_one_step` |
| 49 | The speed is that of the slower side, not of the whole script | `t2b2_checks.py` | `test_speed_counts_from_start_to_end` |
| 50 | The whole model repository is downloaded | `t2b2_checks.py` | `test_fetch_asks_for_three_names` |
| 51 | The test lock is not asked for at G-P4 | `t2b2_features.py` | `test_gp4_without_the_lock_stops` |
| 52 | A real run starts from a changed commit | `t2b2_features.py` | `test_refusals_real_run_from_a_changed_commit` |
| 54 | The workers start before the encoder files are checked | `t2b2_features.py` | `test_refusals_changed_processor_file_before_a_worker_starts` |
| 55 | The masks are cut one row lower than the film | `t2b2_checks.py` | `test_cut_films_and_masks_alike` |
| 56 | A title in the figure holds an id | `t2b2_checks.py` | `test_figure_has_no_id` |
| 57 | The old header stays while a shard changes | `t2b2_features.py` | `test_late_image_stop_in_between` |
| 58 | The run with cut films writes into the shards of the main run | `t2b2_checks.py` | `test_cut_uses_its_own_folder` |
| 59 | A later film is taken if it is done before the oldest one | `feature_files.py` | `test_order_later_films_are_done_already` |
| 60 | The figure file holds an id in its metadata | `t2b2_checks.py` | `test_figure_has_no_id` |
| 61 | The packages are checked only after the workers have started | `t2b2_features.py` | `test_refusals_open_and_real_run_without_transformers` |
| 62 | "Empty" and "outside the crop" exchanged in the titles of the figure | `t2b2_checks.py` | `test_figure_says_how_many_zones_are_not_shown` |
| 63 | Cell B4 does not compare unpacked files | `docs/t2b2_runs.md` | `test_guide_prepared_files_arrive_complete` |

Errors 55 to 60 were added while working, 61 to 63 for the four points after STOP 3 (2026-12-29).

## 6. Seeds

| Round | Seeds | Where |
|---|---|---|
| 1, before the code of Unit 1 | 6251 to 6256, 6261, 6263 | fixed in the tests |
| 2, before STOP 2 | 6271 to 6274 | `FEATURE_TEST_SEEDS`, then fixed in the tests |
| 3, before the code of Unit 2 | 6257 to 6260, 6262, 6264 to 6267 | fixed in the tests |
| 4, before STOP 3 | 6275 to 6278 | as in round 2 |
| 5, Kaggle | 6291 to 6294 | `FEATURE_TEST_SEEDS` |
| After the correction of `test_figure_has_no_id` (2026-12-29) | 6295, 6296 | `FEATURE_TEST_SEEDS` |
| The four points after STOP 3 (2026-12-29) | 6297 | fixed in `test_refusals_open_and_real_run_without_transformers` |
| | 6298, 6299 | `FEATURE_TEST_SEEDS` |
| The fix of step 2.19, and the correction of `test_c07_test_film_stops` (2026-12-30) | 6300 to 6302 | `FEATURE_TEST_SEEDS` |
| After every later fix | from 6303 | a test that shows the error first |

Not to be used again: 6241 to 6243 and 6281 to 6290 (measurements for the documents), 9301 (early GPU check on Kaggle), and 7411, 7412, 88031 and 70551 (KVS's own checks).

## 7. After Unit 2

- [ ] **3.1 KVS [LOCAL PC]:** push the branch, after commit 4.
- [ ] **3.2 KVS [KAGGLE]:** notebook A, notebook B, as in `docs/t2b2_runs.md`.
- [ ] **3.3 KVS [LOCAL PC]:** unpack the results, look at the figure, paste the outputs back.
- [ ] **3.4 AGENT:** compare the outputs with R3, R4, R6, R18, R19 and R21, and record them with the commit. If a run fails, I look for the cause before I change anything.
- [ ] **4.1 AGENT: Finish.** `docs/datasets.md`, `docs/t2b2_runs.md` (results), `KNOWN_ISSUES.md`, the five drafts for `DECISIONS.md` after KVS's approval of the wording, audit and state. The entry about MIMIC in the
  pretraining stays open.
- [ ] **4.2 AGENT: commit 5,** after KVS's yes.
- [ ] **4.3 KVS [LOCAL PC]:** push, open the pull request.
- [ ] **4.4 KVS [COLLEGE MACHINE], later:** the real run. T2.B2 is not complete before it.

**Commit 1** holds only documents and comes right after the approval of this plan: requirements, questions, both plans, `KNOWN_ISSUES.md`, `docs/t2b1_runs.md` (one link), the draft note, state, audit, and the renamed T2.B1
records.

**Key check before every commit:** `git diff --cached --name-only | xargs grep -lsE "AIza[0-9A-Za-z_-]{30}|lsv2_[a-z]{2}_"` in Git Bash. It must print nothing.
