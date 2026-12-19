%% Generate Improvised v2 Hybrid eLORETA + Deep Learning Datasets
% Key improvements over v1:
%   1. Ipsilateral multi-source trials (50% of r>=2, including close pairs 10-35 mm apart)
%   2. Smooth geodesic Gaussian patches (sigma 4-18 mm) + intra-patch propagation lag + unequal amplitudes (0.3-1.0)
%   3. Mixed realistic waveforms: AR(5) [1-40 Hz], Epileptiform Spike-and-Slow-Wave, Evoked Damped Bursts
%   4. Depth-balanced source sampling (superficial + deep dipoles)
%   5. Physical forward-model mismatch (L_pert_1..4 with skull conductivity + cap shift) + pink 1/f + EOG/EMG + bad channels
%   6. Exact 1D eLORETA operators (lambda = 0.005, 0.05, 0.25) saved + S_eloreta precomputed on val/test benchmarks

clear all
close all
clc

rng(20261212, 'twister');

root_path = 'generate_brain_data';
subject_path = fullfile(root_path, '2052_files');
addpath(root_path);
addpath(subject_path);
addpath(fullfile(root_path, 'tools'));
if ~exist('pwelch', 'file') || ~exist('butter', 'file') || ~exist('filtfilt', 'file')
    addpath(fullfile(root_path, 'sp_compat'));
end

out_root = fullfile('..', '..', 'data', 'v2');
train_dir = fullfile(out_root, 'train');
val_dir   = fullfile(out_root, 'val');
test_dir  = fullfile(out_root, 'test');
for d = {out_root, train_dir, val_dir, test_dir}
    if ~exist(d{1}, 'dir')
        mkdir(d{1});
    end
end

%% Load head model, neighbor graph, and perturbed leadfields
load(fullfile(subject_path, 'G_short_dist_mat.mat'), 'src_graph_binary', 'src_graph_weighted', 'G_short_dist_mat');
save(fullfile(out_root, 'G_short_dist_mat.mat'), 'src_graph_binary', 'src_graph_weighted', 'G_short_dist_mat', '-v7.3');

src_1_neighbors = get_src_neighbors(src_graph_binary, 1);
src_2_neighbors = get_src_neighbors(src_graph_binary, 2);
src_3_neighbors = get_src_neighbors(src_graph_binary, 3);
only_3 = src_3_neighbors - src_2_neighbors;
only_2 = src_2_neighbors - src_1_neighbors;
only_1 = src_1_neighbors;
only_centers = speye(size(only_1, 1));
neighbors_info.src_1_neighbors = only_centers + only_1 * 0.8;
neighbors_info.src_2_neighbors = only_centers + only_1 * 0.8 + only_2 * 0.60;
neighbors_info.src_3_neighbors = only_centers + only_1 * 0.8 + only_2 * 0.60 + only_3 * 0.4;

lf_data = load(fullfile(subject_path, 'new_leadfield.mat'), 'leadfield');
leadfield = lf_data.leadfield / 1000;
[M, N] = size(leadfield);
N_normalizer = sqrt(sum(leadfield .* leadfield, 1));
L_nom = leadfield ./ (ones(M, 1) * N_normalizer);

pert_data = load(fullfile(subject_path, 'perturbed_leadfields.mat'), 'L_pert', 'raw_col_norms', 'sensor_xyz');
L_pert = pert_data.L_pert;          % 4 x 128 x 2052
raw_col_norms = pert_data.raw_col_norms(:); % 2052 x 1
sensor_xyz = pert_data.sensor_xyz;  % 128 x 3

L = L_nom;
save(fullfile(out_root, 'Lead_Field.mat'), 'L', 'raw_col_norms', 'sensor_xyz');

%% Compute exact 1D eLORETA inverse operators for nominal leadfield
fprintf('Computing 1D eLORETA operators (lambda = 0.005, 0.05, 0.25)...\n');
K_0005 = single(compute_eloreta_1d(L_nom, 0.005));
K_005  = single(compute_eloreta_1d(L_nom, 0.05));
K_025  = single(compute_eloreta_1d(L_nom, 0.25));
lambdas = [0.005, 0.05, 0.25];
save(fullfile(out_root, 'eLORETA_operators.mat'), 'K_0005', 'K_005', 'K_025', 'lambdas', '-v7.3');

%% Depth pools (bottom 40% norms = deep dipoles; top 60% = superficial dipoles)
sorted_norms = sort(raw_col_norms);
deep_thresh = sorted_norms(round(0.40 * N));
deep_mask = (raw_col_norms <= deep_thresh);

n_lh = 1026;
all_perm = randperm(N);
train_r1_pool = all_perm(1:1642);
val_r1_pool   = all_perm(1643:1847);
test_r1_pool  = all_perm(1848:2052);
seen_multi = containers.Map('KeyType', 'char', 'ValueType', 'logical');

fs = 100;
Nt = 100;
t_all = tic;

%% 1. Training Shards (6 shards x 1,000 trials = 6,000 trials = 600,000 samples)
r1_train_order = train_r1_pool(randperm(length(train_r1_pool)));
r1_cursor = 1;

cfg_train = struct();
cfg_train.snr_sensor_choices = [0, 5, 10, 15, 20, 30, 40];
cfg_train.snr_source_choices = [10000, 10000, 25, 20, 15];
cfg_train.prob_ipsi          = 0.50;
cfg_train.prob_close_ipsi    = 0.50;
cfg_train.prob_pert_L        = 0.50;
cfg_train.prob_artifact      = 0.30;
cfg_train.prob_bad_ch        = 0.15;
cfg_train.force_deep_pair    = false;

for shard = 1:6
    num_trials = 1000;
    reg_list = repmat([1, 2, 3, 4], 1, num_trials / 4);
    reg_list = reg_list(randperm(num_trials));

    n_r1 = sum(reg_list == 1);
    r1_slice = r1_train_order(r1_cursor : r1_cursor + n_r1 - 1);
    r1_cursor = r1_cursor + n_r1;

    [EEG, source, meta, seen_multi] = run_v2_batch( ...
        L_nom, L_pert, G_short_dist_mat, neighbors_info, sensor_xyz, deep_mask, ...
        num_trials, fs, Nt, reg_list, r1_slice, n_lh, seen_multi, cfg_train);

    save_v2_mat(fullfile(train_dir, sprintf('train_v2_part_%d.mat', shard)), EEG, source, [], meta, fs, Nt);
    fprintf('Saved train_v2_part_%d.mat (%d trials) [%.1fs elapsed]\n', shard, num_trials, toc(t_all));
    clear EEG source;
end

%% 2. Validation Set (600 trials = 60,000 samples, includes S_eloreta @ lambda=0.05)
num_val = 600;
reg_val = repmat([1, 2, 3, 4], 1, num_val / 4);
reg_val = reg_val(randperm(num_val));
r1_val = val_r1_pool(randperm(length(val_r1_pool), sum(reg_val == 1)));

cfg_val = cfg_train;
cfg_val.snr_sensor_choices = [0, 10, 20, 30, 40];
cfg_val.snr_source_choices = [10000, 20];

[EEG, source, meta, seen_multi] = run_v2_batch( ...
    L_nom, L_pert, G_short_dist_mat, neighbors_info, sensor_xyz, deep_mask, ...
    num_val, fs, Nt, reg_val, r1_val, n_lh, seen_multi, cfg_val);
S_eloreta = K_005 * EEG;
save_v2_mat(fullfile(val_dir, 'val_v2_dataset.mat'), EEG, source, S_eloreta, meta, fs, Nt);
fprintf('Saved val_v2_dataset.mat (%d trials) [%.1fs elapsed]\n', num_val, toc(t_all));
clear EEG source S_eloreta;

%% 3. Mixed Realistic Test Set (1,000 trials = 100,000 samples, includes S_eloreta)
num_test = 1000;
reg_test = repmat([1, 2, 3, 4], 1, num_test / 4);
reg_test = reg_test(randperm(num_test));
r1_test_cyc = [test_r1_pool(randperm(length(test_r1_pool))), test_r1_pool(randperm(length(test_r1_pool)))];
r1_test = r1_test_cyc(1:sum(reg_test == 1));

[EEG, source, meta, seen_multi] = run_v2_batch( ...
    L_nom, L_pert, G_short_dist_mat, neighbors_info, sensor_xyz, deep_mask, ...
    num_test, fs, Nt, reg_test, r1_test, n_lh, seen_multi, cfg_train);
S_eloreta = K_005 * EEG;
save_v2_mat(fullfile(test_dir, 'test_v2_mixed.mat'), EEG, source, S_eloreta, meta, fs, Nt);
fprintf('Saved test_v2_mixed.mat (%d trials) [%.1fs elapsed]\n', num_test, toc(t_all));
clear EEG source S_eloreta;

%% 4. Targeted Stress-Test Benchmarks (5 x 200 trials = 100,000 samples, each with S_eloreta)
% Benchmark A: Close ipsilateral 2-source pairs (10-35 mm apart)
cfg_b = cfg_train;
cfg_b.snr_sensor_choices = [20]; cfg_b.snr_source_choices = [10000];
cfg_b.prob_ipsi = 1.0; cfg_b.prob_close_ipsi = 1.0; cfg_b.prob_pert_L = 0.0; cfg_b.prob_artifact = 0.0; cfg_b.prob_bad_ch = 0.0;
[EEG, source, meta, seen_multi] = run_v2_batch(L_nom, L_pert, G_short_dist_mat, neighbors_info, sensor_xyz, deep_mask, 200, fs, Nt, repmat(2, 1, 200), [], n_lh, seen_multi, cfg_b);
S_eloreta = K_005 * EEG;
save_v2_mat(fullfile(test_dir, 'bench_ipsilateral_close.mat'), EEG, source, S_eloreta, meta, fs, Nt);
clear EEG source S_eloreta;

% Benchmark B: Transient Spike-and-Slow-Wave @ 10 dB + Pink + Artifacts
cfg_b = cfg_train;
cfg_b.snr_sensor_choices = [10]; cfg_b.snr_source_choices = [20];
cfg_b.force_waveform = 2; cfg_b.prob_pert_L = 0.0; cfg_b.prob_artifact = 0.50;
[EEG, source, meta, seen_multi] = run_v2_batch(L_nom, L_pert, G_short_dist_mat, neighbors_info, sensor_xyz, deep_mask, 200, fs, Nt, repmat(2, 1, 200), [], n_lh, seen_multi, cfg_b);
S_eloreta = K_005 * EEG;
save_v2_mat(fullfile(test_dir, 'bench_spikes_snr10.mat'), EEG, source, S_eloreta, meta, fs, Nt);
clear EEG source S_eloreta;

% Benchmark C: Mismatched Leadfield (L_pert skull/cap shift vs nominal eLORETA)
cfg_b = cfg_train;
cfg_b.snr_sensor_choices = [20]; cfg_b.snr_source_choices = [10000];
cfg_b.prob_pert_L = 1.0; cfg_b.prob_artifact = 0.25;
[EEG, source, meta, seen_multi] = run_v2_batch(L_nom, L_pert, G_short_dist_mat, neighbors_info, sensor_xyz, deep_mask, 200, fs, Nt, repmat(2, 1, 200), [], n_lh, seen_multi, cfg_b);
S_eloreta = K_005 * EEG;
save_v2_mat(fullfile(test_dir, 'bench_mismatched_leadfield.mat'), EEG, source, S_eloreta, meta, fs, Nt);
clear EEG source S_eloreta;

% Benchmark D: Unequal Deep + Superficial Dipoles
cfg_b = cfg_train;
cfg_b.snr_sensor_choices = [15]; cfg_b.snr_source_choices = [10000];
cfg_b.prob_pert_L = 0.0; cfg_b.prob_ipsi = 0.0; cfg_b.force_deep_pair = true;
[EEG, source, meta, seen_multi] = run_v2_batch(L_nom, L_pert, G_short_dist_mat, neighbors_info, sensor_xyz, deep_mask, 200, fs, Nt, repmat(2, 1, 200), [], n_lh, seen_multi, cfg_b);
S_eloreta = K_005 * EEG;
save_v2_mat(fullfile(test_dir, 'bench_unequal_deep_superficial.mat'), EEG, source, S_eloreta, meta, fs, Nt);
clear EEG source S_eloreta;

% Benchmark E: 4 Simultaneous Active Regions @ 20 dB
cfg_b = cfg_train;
cfg_b.snr_sensor_choices = [20]; cfg_b.snr_source_choices = [20];
[EEG, source, meta, seen_multi] = run_v2_batch(L_nom, L_pert, G_short_dist_mat, neighbors_info, sensor_xyz, deep_mask, 200, fs, Nt, repmat(4, 1, 200), [], n_lh, seen_multi, cfg_b);
S_eloreta = K_005 * EEG;
save_v2_mat(fullfile(test_dir, 'bench_multi_4regions_snr20.mat'), EEG, source, S_eloreta, meta, fs, Nt);
clear EEG source S_eloreta;

fprintf('ALL V2 HYBRID eLORETA+DL DATASETS COMPLETED in %.2f seconds!\n', toc(t_all));

%% Helpers
function save_v2_mat(fpath, EEG, source, S_eloreta, meta, fs, Nt)
    trial_regions      = meta.regions;
    trial_snr_sensor   = meta.snr_sensor;
    trial_snr_source   = meta.snr_source;
    trial_centers      = meta.centers;
    trial_waveform     = meta.waveform;
    trial_sigma_mm     = meta.sigma_mm;
    trial_is_ipsi      = meta.is_ipsi;
    trial_leadfield_id = meta.leadfield_id;
    trial_has_artifact = meta.has_artifact;
    if isempty(S_eloreta)
        save(fpath, 'EEG', 'source', 'trial_regions', 'trial_snr_sensor', 'trial_snr_source', ...
            'trial_centers', 'trial_waveform', 'trial_sigma_mm', 'trial_is_ipsi', ...
            'trial_leadfield_id', 'trial_has_artifact', 'fs', 'Nt', '-v7.3');
    else
        save(fpath, 'EEG', 'source', 'S_eloreta', 'trial_regions', 'trial_snr_sensor', 'trial_snr_source', ...
            'trial_centers', 'trial_waveform', 'trial_sigma_mm', 'trial_is_ipsi', ...
            'trial_leadfield_id', 'trial_has_artifact', 'fs', 'Nt', '-v7.3');
    end
end

function [EEG, source, meta, seen_multi] = run_v2_batch( ...
    L_nom, L_pert, dist_mat, neighbors_info, sensor_xyz, deep_mask, ...
    num_trials, fs, Nt, reg_list, r1_slice, n_lh, seen_multi, cfg)

    [M, N] = size(L_nom);
    EEG    = zeros(M, num_trials * Nt, 'single');
    source = zeros(N, num_trials * Nt, 'single');

    meta.regions      = zeros(1, num_trials, 'int32');
    meta.snr_sensor   = zeros(1, num_trials, 'int32');
    meta.snr_source   = zeros(1, num_trials, 'int32');
    meta.centers      = zeros(num_trials, 4, 'int32');
    meta.waveform     = zeros(1, num_trials, 'int32');
    meta.sigma_mm     = zeros(1, num_trials, 'single');
    meta.is_ipsi      = zeros(1, num_trials, 'int32');
    meta.leadfield_id = zeros(1, num_trials, 'int32');
    meta.has_artifact = zeros(1, num_trials, 'int32');

    deep_idx = find(deep_mask);
    sup_idx  = find(~deep_mask);
    deep_lh  = deep_idx(deep_idx <= n_lh);
    sup_lh   = sup_idx(sup_idx <= n_lh);
    deep_rh  = deep_idx(deep_idx > n_lh);
    sup_rh   = sup_idx(sup_idx > n_lh);

    t_vec = (0:(Nt - 1)) / fs;
    % Precompute frontal (EOG) & temporal (EMG) spatial artifact patterns
    eog_top = max(0, sensor_xyz(:, 2) - 0.02) .^ 1.5;
    if norm(eog_top) > 0, eog_top = eog_top / norm(eog_top); end
    emg_top = double(abs(sensor_xyz(:, 1)) > 0.055);
    if norm(emg_top) > 0, emg_top = emg_top / norm(emg_top); end

    r1_idx = 1;
    for i = 1:num_trials
        r  = reg_list(i);
        sn = cfg.snr_sensor_choices(randi(length(cfg.snr_sensor_choices)));
        ss = cfg.snr_source_choices(randi(length(cfg.snr_source_choices)));

        % Sample centers (bilateral, ipsilateral close/far, or deep+superficial pair)
        is_ipsi = 0;
        if r == 1
            centers = r1_slice(r1_idx);
            r1_idx = r1_idx + 1;
        elseif cfg.force_deep_pair && r == 2
            while true
                if rand < 0.5
                    c1 = sup_lh(randi(length(sup_lh)));
                    c2 = deep_rh(randi(length(deep_rh)));
                else
                    c1 = sup_rh(randi(length(sup_rh)));
                    c2 = deep_lh(randi(length(deep_lh)));
                end
                centers = sort([c1, c2]);
                key = sprintf('%d_', centers);
                if ~isKey(seen_multi, key), seen_multi(key) = true; break; end
            end
        else
            want_ipsi = (rand < cfg.prob_ipsi);
            want_close = want_ipsi && (rand < cfg.prob_close_ipsi);
            while true
                if want_ipsi
                    is_ipsi = 1;
                    hemi_off = (rand < 0.5) * n_lh;
                    if want_close
                        c1 = randi(n_lh) + hemi_off;
                        drow = dist_mat(c1, :);
                        cands = find(drow >= 10 & drow <= 35);
                        if isempty(cands), cands = find(drow > 0 & drow <= 45); end
                        picked = zeros(1, r);
                        picked(1) = c1;
                        for k = 2:r
                            picked(k) = cands(randi(length(cands)));
                        end
                        centers = unique(picked);
                        if length(centers) < r, continue; end
                    else
                        centers = sort(randperm(n_lh, r) + hemi_off);
                    end
                else
                    n_left = floor(r / 2);
                    n_right = r - n_left;
                    centers = sort([randperm(n_lh, n_left), randperm(n_lh, n_right) + n_lh]);
                end
                key = sprintf('%d_', centers);
                if ~isKey(seen_multi, key)
                    seen_multi(key) = true;
                    break;
                end
            end
        end

        % Pick waveform type: 1=AR(5) [50%], 2=Spike-and-Slow-Wave [30%], 3=Evoked Burst [20%]
        if isfield(cfg, 'force_waveform')
            wf_type = cfg.force_waveform;
        else
            u = rand;
            if u < 0.50
                wf_type = 1;
            elseif u < 0.80
                wf_type = 2;
            else
                wf_type = 3;
            end
        end

        waves = zeros(r, Nt);
        if wf_type == 1
            reg_tmp = max(2, r);
            [~, sn_ar, ~] = generate_sources_ar(fs, Nt / fs, [1 40], reg_tmp, true);
            waves = sn_ar(1:r, :);
            for k = 1:r
                waves(k, :) = waves(k, :) / max(std(waves(k, :)), 1e-8);
            end
        elseif wf_type == 2
            for k = 1:r
                bg = 0.22 * sin(2 * pi * (8 + 4 * rand) * t_vec + 2 * pi * rand) ...
                   + 0.12 * sin(2 * pi * (4 + 3 * rand) * t_vec + 2 * pi * rand);
                n_spk = randi([1, 3]);
                spk = zeros(1, Nt);
                for sp = 1:n_spk
                    ts = 0.14 + 0.70 * rand;
                    pol = 1 - 2 * (rand < 0.85);
                    spk = spk + pol * 2.8 * exp(-((t_vec - ts) / 0.018).^2) ...
                              - pol * 1.1 * exp(-((t_vec - (ts + 0.085)) / 0.055).^2);
                end
                w = bg + spk;
                waves(k, :) = w / max(std(w), 1e-8);
            end
        else
            for k = 1:r
                n_b = randi([1, 2]);
                w = 0.15 * sin(2 * pi * (9 + 3 * rand) * t_vec + 2 * pi * rand);
                for bp = 1:n_b
                    tb = 0.18 + 0.62 * rand;
                    f0 = 7 + 17 * rand;
                    w = w + 2.2 * exp(-((t_vec - tb) / 0.075).^2) .* cos(2 * pi * f0 * (t_vec - tb) + 2 * pi * rand);
                end
                waves(k, :) = w / max(std(w), 1e-8);
            end
        end

        % Build spatial patch (80% continuous geodesic Gaussian, 20% discrete ring) + unequal amplitudes + phase lag
        actual_source = zeros(N, Nt, 'single');
        use_gauss = (rand < 0.80);
        if use_gauss
            sigma_mm = 4.0 + 14.0 * rand;
        else
            sigma_mm = 0.0;
        end

        amps = ones(1, r);
        if cfg.force_deep_pair && r == 2
            % Make deep source weaker (0.35 - 0.65) vs superficial source (1.0)
            for k = 1:r
                if deep_mask(centers(k)), amps(k) = 0.35 + 0.30 * rand; end
            end
        elseif r >= 2
            amps(2:r) = 0.30 + 0.65 * rand(1, r - 1);
            amps = amps(randperm(r));
        end

        for k = 1:r
            c = centers(k);
            if use_gauss
                d_col = dist_mat(:, c);
                mask = (d_col <= min(3 * sigma_mm, 45));
                w_sp = zeros(N, 1);
                w_sp(mask) = exp(-(d_col(mask).^2) / (2 * sigma_mm^2));
            else
                nb_k = randi(3);
                if nb_k == 1
                    w_sp = full(double(neighbors_info.src_1_neighbors(:, c)));
                elseif nb_k == 2
                    w_sp = full(double(neighbors_info.src_2_neighbors(:, c)));
                else
                    w_sp = full(double(neighbors_info.src_3_neighbors(:, c)));
                end
                d_col = dist_mat(:, c);
            end

            act_idx = find(w_sp > 1e-4);
            sig_k = waves(k, :) * amps(k);
            max_lag = 1.5 * rand; % up to 15 ms intra-patch lag
            t_grid = 1:Nt;
            for v_i = 1:length(act_idx)
                v = act_idx(v_i);
                dv = d_col(v);
                if isfinite(dv) && dv > 0 && max_lag > 0
                    lag = min(max_lag, (dv / 30.0) * max_lag);
                    idx_q = max(1, t_grid - lag);
                    i0 = floor(idx_q);
                    i1 = min(Nt, i0 + 1);
                    frac = idx_q - i0;
                    sv = sig_k(i0) .* (1 - frac) + sig_k(i1) .* frac;
                else
                    sv = sig_k;
                end
                actual_source(v, :) = actual_source(v, :) + single(w_sp(v) * sv);
            end
        end

        % Source-space 1/f pink + white background noise
        if ss < 10000
            sig_en = norm(double(actual_source), 'fro')^2;
            sn_raw = mkpinknoise(Nt, N).' + 0.5 * randn(N, Nt);
            n_pwr = sig_en / (10^(ss / 10));
            sn_scaled = single(sn_raw / max(norm(sn_raw, 'fro'), 1e-12) * sqrt(n_pwr));
            source_all = actual_source + sn_scaled;
        else
            source_all = actual_source;
        end

        % Forward projection: nominal L vs continuously blended physical perturbation L_pert
        if rand < cfg.prob_pert_L
            lf_id = randi(size(L_pert, 1));
            L_k = squeeze(L_pert(lf_id, :, :));
            if cfg.prob_pert_L >= 0.99
                mix = 0.45; % controlled ~25% benchmark forward mismatch
            else
                mix = 0.25 + 0.75 * rand; % continuous mild-to-strong mismatch
            end
            L_use = (1 - mix) * L_nom + mix * L_k;
            L_use = L_use ./ (ones(M, 1) * sqrt(sum(L_use .* L_use, 1)));
        else
            lf_id = 0;
            L_use = L_nom;
        end

        EEG_clean = L_use * double(source_all);

        % Sensor noise: 1/f pink + Gaussian + optional EOG/EMG artifact
        has_art = 0;
        if sn < 10000
            nw = randn(M, Nt);
            npk = mkpinknoise(Nt, M).';
            npk = npk / max(norm(npk, 'fro'), 1e-12) * norm(nw, 'fro');
            noise_mat = 0.65 * nw + 0.65 * npk;

            if rand < cfg.prob_artifact
                has_art = 1;
                if rand < 0.6
                    tb = 0.2 + 0.6 * rand;
                    art_wave = exp(-((t_vec - tb) / 0.14).^2);
                    art_mat = eog_top * art_wave;
                else
                    burst = randn(1, Nt) .* sin(2 * pi * (28 + 12 * rand) * t_vec);
                    art_mat = emg_top * burst;
                end
                art_mat = art_mat / max(norm(art_mat, 'fro'), 1e-12) * (0.55 * norm(noise_mat, 'fro'));
                noise_mat = noise_mat + art_mat;
            end

            eeg_en = norm(EEG_clean, 'fro')^2;
            n_pwr_s = eeg_en / (10^(sn / 10));
            noise_mat = noise_mat / max(norm(noise_mat, 'fro'), 1e-12) * sqrt(n_pwr_s);
            EEG_final = EEG_clean + noise_mat;
        else
            EEG_final = EEG_clean;
        end

        % Optional channel attenuation (1-3 poor contact channels)
        if rand < cfg.prob_bad_ch
            n_bad = randi(3);
            bad_ch = randperm(M, n_bad);
            EEG_final(bad_ch, :) = EEG_final(bad_ch, :) .* (0.15 + 0.20 * rand(n_bad, 1));
        end

        c0 = (i - 1) * Nt + 1;
        c1_col = i * Nt;
        EEG(:, c0:c1_col)    = single(EEG_final);
        source(:, c0:c1_col) = source_all;

        meta.regions(i)      = r;
        meta.snr_sensor(i)   = sn;
        meta.snr_source(i)   = ss;
        meta.centers(i, 1:r) = centers;
        meta.waveform(i)     = wf_type;
        meta.sigma_mm(i)     = single(sigma_mm);
        meta.is_ipsi(i)      = is_ipsi;
        meta.leadfield_id(i) = lf_id;
        meta.has_artifact(i) = has_art;
    end
end
