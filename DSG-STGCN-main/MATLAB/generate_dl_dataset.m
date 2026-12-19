%% Generate Large-Scale Train / Validation / Test Datasets for Deep Learning EEG Source Localization
% Outputs HDF5 (-v7.3) .mat files into ..\..\data\
%   - data/Lead_Field.mat
%   - data/G_short_dist_mat.mat
%   - data/train/train_part_1.mat ... train_part_6.mat (6,000 trials = 600,000 samples)
%   - data/val/val_dataset.mat                         (  600 trials =  60,000 samples)
%   - data/test/test_dataset_mixed.mat                 (1,000 trials = 100,000 samples)
%   - data/test/dataset_regions_*_SNR_Sensor_*.mat     (6 x 200 trials = 120,000 samples)

clear all
close all
clc

rng(20261211, 'twister');

root_path = 'generate_brain_data';
subject_path = fullfile(root_path, '2052_files');
addpath(root_path);
addpath(subject_path);
if ~exist('pwelch', 'file') || ~exist('butter', 'file') || ~exist('filtfilt', 'file')
    addpath(fullfile(root_path, 'sp_compat'));
end

out_root = fullfile('..', '..', 'data');
train_dir = fullfile(out_root, 'train');
val_dir = fullfile(out_root, 'val');
test_dir = fullfile(out_root, 'test');
for d = {out_root, train_dir, val_dir, test_dir}
    if ~exist(d{1}, 'dir')
        mkdir(d{1});
    end
end

%% Load head model & neighbor graph
shortest_dist_mat = fullfile(subject_path, 'G_short_dist_mat.mat');
leadfield_mat = fullfile(subject_path, 'new_leadfield.mat');

load(shortest_dist_mat, 'src_graph_binary', 'src_graph_weighted', 'G_short_dist_mat');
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

lf_data = load(leadfield_mat, 'leadfield');
leadfield = lf_data.leadfield / 1000;
[M, N] = size(leadfield); % 128 x 2052
N_normalizer = sqrt(sum(leadfield .* leadfield, 1));
leadfield = leadfield ./ (ones(M, 1) * N_normalizer);
L = leadfield;
save(fullfile(out_root, 'Lead_Field.mat'), 'L');

%% Disjoint vertex pools for single-region trials + global seen-key registry for multi-region tuples
n_lh = 1026;
all_perm = randperm(N);
train_r1_pool = all_perm(1:1642);
val_r1_pool   = all_perm(1643:1847);
test_r1_pool  = all_perm(1848:2052);

seen_multi = containers.Map('KeyType', 'char', 'ValueType', 'logical');

%% Simulation settings
fs = 100;
rec_time = 1.0; % 100 samples per trial (1 second @ 100 Hz)
Nt = round(fs * rec_time);

pm_base = struct();
pm_base.use_AR = true;
pm_base.frequency = fs;
pm_base.recording_time = rec_time;
pm_base.noise_type = 'Guassian';
pm_base.spike_number = 3;
pm_base.SpatialSmooth = false;

%% 1. Generate Training Shards (6 shards x 1,000 trials = 6,000 trials = 600,000 samples)
snr_sensor_train = [0, 5, 10, 15, 20, 30, 40];
snr_source_train = [10000, 10000, 20, 15];
t_all = tic;

% Pre-build shuffled single-region coverage for all 1,500 r=1 training trials (covers 1,500 distinct vertices)
r1_train_order = train_r1_pool(randperm(length(train_r1_pool)));
r1_train_cursor = 1;

for shard = 1:6
    num_trials = 1000;
    reg_list = repmat([1, 2, 3, 4], 1, num_trials / 4);
    reg_list = reg_list(randperm(num_trials));

    n_r1_shard = sum(reg_list == 1);
    r1_slice = r1_train_order(r1_train_cursor : r1_train_cursor + n_r1_shard - 1);
    r1_train_cursor = r1_train_cursor + n_r1_shard;

    [EEG, source, meta, seen_multi] = run_batch_trials( ...
        leadfield, neighbors_info, pm_base, num_trials, Nt, reg_list, ...
        [1, 2, 3], snr_sensor_train, snr_source_train, r1_slice, n_lh, seen_multi);

    trial_regions    = meta.regions;
    trial_neighbors  = meta.neighbors;
    trial_snr_sensor = meta.snr_sensor;
    trial_snr_source = meta.snr_source;
    trial_centers    = meta.centers;

    shard_file = fullfile(train_dir, sprintf('train_part_%d.mat', shard));
    save(shard_file, 'EEG', 'source', 'trial_regions', 'trial_neighbors', ...
        'trial_snr_sensor', 'trial_snr_source', 'trial_centers', 'fs', 'Nt', '-v7.3');
    fprintf('Saved %s (%d trials, %d samples) [%.1fs elapsed]\n', shard_file, num_trials, size(EEG, 2), toc(t_all));
    clear EEG source;
end

%% 2. Generate Validation Set (600 trials = 60,000 samples)
num_val = 600;
reg_val = repmat([1, 2, 3, 4], 1, num_val / 4);
reg_val = reg_val(randperm(num_val));
r1_val_slice = val_r1_pool(randperm(length(val_r1_pool), sum(reg_val == 1)));

[EEG, source, meta, seen_multi] = run_batch_trials( ...
    leadfield, neighbors_info, pm_base, num_val, Nt, reg_val, ...
    [1, 2, 3], [0, 10, 20, 30, 40], [10000, 20], r1_val_slice, n_lh, seen_multi);

trial_regions    = meta.regions;
trial_neighbors  = meta.neighbors;
trial_snr_sensor = meta.snr_sensor;
trial_snr_source = meta.snr_source;
trial_centers    = meta.centers;

val_file = fullfile(val_dir, 'val_dataset.mat');
save(val_file, 'EEG', 'source', 'trial_regions', 'trial_neighbors', ...
    'trial_snr_sensor', 'trial_snr_source', 'trial_centers', 'fs', 'Nt', '-v7.3');
fprintf('Saved %s (%d trials, %d samples) [%.1fs elapsed]\n', val_file, num_val, size(EEG, 2), toc(t_all));
clear EEG source;

%% 3. Generate Mixed Test Set (1,000 trials = 100,000 samples)
num_test = 1000;
reg_test = repmat([1, 2, 3, 4], 1, num_test / 4);
reg_test = reg_test(randperm(num_test));
n_r1_test = sum(reg_test == 1); % 250
r1_test_cyc = [test_r1_pool(randperm(length(test_r1_pool))), test_r1_pool(randperm(length(test_r1_pool)))];
r1_test_slice = r1_test_cyc(1:n_r1_test);

[EEG, source, meta, seen_multi] = run_batch_trials( ...
    leadfield, neighbors_info, pm_base, num_test, Nt, reg_test, ...
    [1, 2, 3], [0, 5, 10, 20, 30, 40], [10000, 20], r1_test_slice, n_lh, seen_multi);

trial_regions    = meta.regions;
trial_neighbors  = meta.neighbors;
trial_snr_sensor = meta.snr_sensor;
trial_snr_source = meta.snr_source;
trial_centers    = meta.centers;

test_mixed_file = fullfile(test_dir, 'test_dataset_mixed.mat');
save(test_mixed_file, 'EEG', 'source', 'trial_regions', 'trial_neighbors', ...
    'trial_snr_sensor', 'trial_snr_source', 'trial_centers', 'fs', 'Nt', '-v7.3');
fprintf('Saved %s (%d trials, %d samples) [%.1fs elapsed]\n', test_mixed_file, num_test, size(EEG, 2), toc(t_all));
clear EEG source;

%% 4. Generate Per-Condition Benchmark Test Sets (6 conditions x 200 trials = 120,000 samples)
benchmarks = [
    1, 1, 10000, 20;
    2, 1, 10000, 10;
    2, 2, 10000, 20;
    3, 2, 10000, 20;
    4, 3, 10000, 40;
    2, 1, 10000,  0;
];

for b = 1:size(benchmarks, 1)
    r_b   = benchmarks(b, 1);
    n_b   = benchmarks(b, 2);
    ss_b  = benchmarks(b, 3);
    sn_b  = benchmarks(b, 4);
    num_b = 200;

    if r_b == 1
        r1_bench_slice = test_r1_pool(randperm(length(test_r1_pool), num_b));
    else
        r1_bench_slice = [];
    end

    [EEG, source, meta, seen_multi] = run_batch_trials( ...
        leadfield, neighbors_info, pm_base, num_b, Nt, repmat(r_b, 1, num_b), ...
        n_b, sn_b, ss_b, r1_bench_slice, n_lh, seen_multi);

    trial_regions    = meta.regions;
    trial_neighbors  = meta.neighbors;
    trial_snr_sensor = meta.snr_sensor;
    trial_snr_source = meta.snr_source;
    trial_centers    = meta.centers;

    b_file = fullfile(test_dir, sprintf( ...
        'dataset_regions_%d_neighbors_%d_SNR_Source_%d_SNR_Sensor_%d.mat', r_b, n_b, ss_b, sn_b));
    save(b_file, 'EEG', 'source', 'trial_regions', 'trial_neighbors', ...
        'trial_snr_sensor', 'trial_snr_source', 'trial_centers', 'fs', 'Nt', '-v7.3');
    fprintf('Saved %s (%d trials, %d samples) [%.1fs elapsed]\n', b_file, num_b, size(EEG, 2), toc(t_all));
    clear EEG source;
end

fprintf('ALL DL DATASETS GENERATED SUCCESSFULLY in %.2f seconds!\n', toc(t_all));

%% Local helper: generate batch of unique-location trials
function [EEG, source, meta, seen_multi] = run_batch_trials( ...
    leadfield, neighbors_info, pm_base, num_trials, Nt, reg_list, ...
    nb_choices, snr_sensor_choices, snr_source_choices, r1_slice, n_lh, seen_multi)

    [M, N] = size(leadfield);
    EEG    = zeros(M, num_trials * Nt, 'single');
    source = zeros(N, num_trials * Nt, 'single');

    meta.regions    = zeros(1, num_trials, 'int32');
    meta.neighbors  = zeros(1, num_trials, 'int32');
    meta.snr_sensor = zeros(1, num_trials, 'int32');
    meta.snr_source = zeros(1, num_trials, 'int32');
    meta.centers    = zeros(num_trials, 4, 'int32');

    r1_idx = 1;
    for i = 1:num_trials
        r  = reg_list(i);
        nb = nb_choices(randi(length(nb_choices)));
        ss = snr_source_choices(randi(length(snr_source_choices)));
        sn = snr_sensor_choices(randi(length(snr_sensor_choices)));

        if r == 1
            centers = r1_slice(r1_idx);
            r1_idx = r1_idx + 1;
        else
            while true
                n_left = floor(r / 2);
                n_right = r - n_left;
                lh_c = randperm(n_lh, n_left);
                rh_c = randperm(n_lh, n_right) + n_lh;
                centers = sort([lh_c, rh_c]);
                key = sprintf('%d_', centers);
                if ~isKey(seen_multi, key)
                    seen_multi(key) = true;
                    break;
                end
            end
        end

        pm = pm_base;
        pm.SNR_source = ss;
        pm.addSourceSpaceNoise = (ss < 10000);
        pm.SNR_sensor = sn;
        pm.addSensorNoise = (sn < 10000);

        [X, S] = generate_data_region_all_neighbors_all_AR_all( ...
            leadfield, neighbors_info, centers, pm, r, nb);

        col_start = (i - 1) * Nt + 1;
        col_end   = i * Nt;
        EEG(:, col_start:col_end)    = single(X);
        source(:, col_start:col_end) = single(S);

        meta.regions(i)      = r;
        meta.neighbors(i)    = nb;
        meta.snr_sensor(i)   = sn;
        meta.snr_source(i)   = ss;
        meta.centers(i, 1:r) = centers;
    end
end
