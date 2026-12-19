function [K_eloreta, alpha, w] = compute_eloreta_1d(L, lambda)
% Exact fixed-orientation (1D dipole) eLORETA inverse operator (Pascual-Marqui 2007).
% L: (M x N) leadfield matrix (channels x sources)
% lambda: dimensionless Tikhonov regularization ratio (e.g., 0.005, 0.05, 0.25)
% Returns K_eloreta: (N x M) inverse matrix such that S_est = K_eloreta * EEG.

if nargin < 2
    lambda = 0.05;
end

L = double(L);
[M, N] = size(L);
w = ones(N, 1);
u0 = eye(M);

for iter = 1:35
    winv = 1 ./ max(w, 1e-12);
    K_mat = (L .* (winv.')) * L';
    alpha = lambda * trace(K_mat) / M;
    invM = inv(K_mat + alpha * u0);
    w_new = sqrt(max(sum(L .* (invM * L), 1).', 1e-18));
    reldiff = norm(w_new - w) / max(norm(w), 1e-12);
    w = w_new;
    if reldiff < 1e-6
        break;
    end
end

winv = 1 ./ max(w, 1e-12);
K_mat = (L .* (winv.')) * L';
alpha = lambda * trace(K_mat) / M;
invM = inv(K_mat + alpha * u0);
K_eloreta = (winv .* L') * invM;
end
